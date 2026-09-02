"""FOCAL/UNICORN + CERTAIN on Point-Robot: `python -m certain_jax --stage {pretrain,policy} [--algo_type UNICORN]`.

Mirrors run_point_robot.sh stage for stage on the torch-generated dataset in
./offline_dataset/point-robot. Metrics go to wandb and to a `progress.csv` in
each run directory, the column names the torch pipeline logs, so
`report_results.py` reads either implementation's runs.

--seed takes a comma-separated list. The seeds then train together: the step
functions are vmapped over a seed axis and that axis is sharded over the local
chips, the way datagen shards its task axis. Seeds share no state, so there is
no collective in the step; the seed axis only widens the existing matmuls.
"""
import argparse
import csv
import dataclasses
import functools
import json
import os
import time

import certain_jax  # noqa: F401  puts gentle_jax on the path before jax is imported
import jax
import jax.numpy as jnp
import numpy as np
import wandb

from certain_jax.data import build_dataset, list_checkpoints
from certain_jax.envs import make_point_robot

from certain_jax.certain import (CertainConfig, Nets, create_policy_state,
                                 create_pretrain_state, evaluate, load_params,
                                 policy_iteration, pretrain_iteration,
                                 representation_from_torch, save_params)


def config_from_json(path, stage, args):
    with open(path) as f:
        exp = json.load(f)
    ap = exp['algo_params']
    algo = ap[args.algo_type]
    # per-algo loss flags, as certain.py's `params = kwargs[algo_type]`; the json
    # blocks are external dicts, so .get with the configs/default.py fallbacks
    use_recon = algo.get('use_recon_loss', False)
    return CertainConfig(
        latent_dim=exp['latent_size'],
        num_train_tasks=exp['n_train_tasks'],
        num_eval_tasks=exp['n_eval_tasks'],
        meta_batch=ap['meta_batch'],
        batch_size=256,
        embedding_batch_size=ap['embedding_batch_size'],
        num_iterations=60 if stage == 'pretrain' else ap['num_iterations'],
        num_train_steps_per_itr=ap['num_train_steps_per_itr'],
        max_path_length=ap['max_path_length'],
        first_path_len=ap['first_path_len'],
        z_strategy='mean' if stage == 'pretrain' else args.z_strategy,
        use_hvar=args.use_hvar,
        train_z0_policy=args.train_z0_policy,
        use_brac=bool(ap['use_brac']) if args.use_brac is None else bool(args.use_brac),
        discount=ap['discount'],
        reward_scale=ap['reward_scale'],
        use_focal_loss=algo.get('use_focal_loss', True),
        use_recon_loss=use_recon,
        focal_loss_weight=algo['focal_loss_weight'],
        recon_loss_weight=algo.get('recon_loss_weight', 1.0),
        hete_offset=ap.get('hete_offset', 10.0),
        hvar_punish_w=algo['hvar_punish_w'] if args.hvar_punish_w is None else args.hvar_punish_w,
    ), exp


def load_data(exp, data_dir, cfg):
    n_tasks = exp['env_params']['n_tasks']
    step = n_tasks / cfg.num_train_tasks
    train_tasks = [int(i * step) for i in range(cfg.num_train_tasks)]
    eval_tasks = sorted(set(range(n_tasks)) - set(train_tasks))
    steps = list_checkpoints(data_dir, train_tasks[0])
    train, ev, _ = build_dataset(data_dir, train_tasks, eval_tasks, exp['algo_params']['n_trj'],
                                 steps, obs_dim=cfg.obs_dim, action_dim=cfg.action_dim,
                                 normalize_obs=False)
    return train_tasks, eval_tasks, train, ev


def datagen(args):
    """Stage 1 with gentle_jax's SAC: CERTAIN's mixed-quality dataset (pytorch_sac train_point.yaml)."""
    from gentle_jax.sac import SacConfig

    from certain_jax.datagen import run_datagen_checkpoints
    with open(args.config) as f:
        exp = json.load(f)
    n_tasks = exp['env_params']['n_tasks']
    sac = SacConfig(num_train_steps=5000, num_seed_steps=2000, replay_capacity=5000,
                    max_episode_steps=exp['env_params']['max_episode_steps'])
    env, env_params = make_point_robot(n_tasks, sac.max_episode_steps,
                                       goal_layout='semicircle', origin_start=True)
    # pytorch_sac evaluates every 200 steps once past the seed phase: steps 2000..4800
    checkpoints = list(range(sac.num_seed_steps, sac.num_train_steps, 200))
    print(f'datagen -> {args.data_dir}: {n_tasks} tasks, checkpoints {checkpoints[0]}..{checkpoints[-1]}',
          flush=True)
    run_datagen_checkpoints(sac, args.data_dir, checkpoints, env, env_params, n_tasks=n_tasks,
                            num_episodes=exp['algo_params']['n_trj'],
                            seed=int(str(args.seed).split(',')[0]))


class ProgressCsv(object):
    """`progress.csv` with the torch pipeline's columns, so report_results.py reads it."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file = open(path, 'w', newline='')
        self.writer = None

    def log(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def seed_sharding(n_seeds):
    """Shard a seed axis over as many chips as divide it evenly."""
    n_dev = jax.local_device_count()
    while n_dev > 1 and n_seeds % n_dev:
        n_dev -= 1
    mesh = jax.make_mesh((n_dev,), ('seed',), devices=jax.local_devices()[:n_dev])
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('seed')), n_dev


def unstack(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


def stack(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def log_rows(seeds, progress, it, columns, elapsed):
    """One row per seed; wandb gets the seed mean plus each seed separately."""
    rows = []
    for i, seed in enumerate(seeds):
        row = {'Epoch': it, **{k: float(v[i]) for k, v in columns.items()}, 'time': elapsed}
        progress[i].log(row)
        rows.append(row)
    mean = {k: float(np.mean(v)) for k, v in columns.items()}
    wandb.log({'Epoch': it, **mean, 'time': elapsed,
               **{f'seed{s}/{k}': r[k] for s, r in zip(seeds, rows) for k in columns}}, step=it)
    return mean


def convert(args):
    """Pack a per-trajectory .npy dataset (pytorch_sac collector) into step<ckpt>.npz files."""
    from gentle_jax.data import convert_to_npz
    with open(args.config) as f:
        exp = json.load(f)
    n = convert_to_npz(args.data_dir, range(exp['env_params']['n_tasks']),
                       exp['algo_params']['n_trj'], obs_dim=2, action_dim=2)
    print(f'{args.data_dir}: wrote {n} npz files', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['datagen', 'convert', 'pretrain', 'policy'], required=True)
    ap.add_argument('--algo_type', choices=['FOCAL', 'UNICORN'], default='FOCAL')
    ap.add_argument('--config', default='./configs/point-robot.json')
    ap.add_argument('--data_dir', default='./offline_dataset/point-robot')
    ap.add_argument('--logdir', default='./logs_jax/point-robot')
    ap.add_argument('--exp_name', default=None)
    ap.add_argument('--seed', default='0',
                    help='comma-separated; the seeds train together on one seed axis')
    ap.add_argument('--z_strategy', default='weighted')
    ap.add_argument('--use_hvar', type=int, default=1)
    ap.add_argument('--train_z0_policy', type=int, default=1)
    ap.add_argument('--hvar_punish_w', type=float, default=None)
    ap.add_argument('--use_brac', type=int, default=None,
                    help='override algo_params.use_brac; the BRAC dual critic penalizes '
                         'divergence from the behaviour policy')
    ap.add_argument('--pretrained', default=None,
                    help='policy stage: agent.msgpack from the JAX pretrain stage, or a torch agent.pth')
    ap.add_argument('--num_iterations', type=int, default=None)
    ap.add_argument('--wandb_project', default='certain-jax')
    ap.add_argument('--wandb_entity', default=None)
    ap.add_argument('--wandb_mode', default='online', choices=['online', 'offline', 'disabled'])
    args = ap.parse_args()

    if args.stage == 'datagen':
        return datagen(args)
    if args.stage == 'convert':
        return convert(args)

    cfg, exp = config_from_json(args.config, args.stage, args)
    if args.num_iterations is not None:
        cfg = cfg.replace(num_iterations=args.num_iterations)
    algo = args.algo_type.lower()
    exp_name = args.exp_name or (f'{algo}_mix_z0_hvar_pre' if args.stage == 'pretrain'
                                 else f'{algo}_mix_z0_hvar_{cfg.z_strategy}')
    seeds = [int(x) for x in str(args.seed).split(',')]
    out_dirs = [os.path.join(args.logdir, exp_name, f'seed{s}') for s in seeds]

    train_tasks, eval_tasks, train_data, eval_data = load_data(exp, args.data_dir, cfg)
    train_ctx = jnp.asarray(train_data.context(cfg.use_next_obs_in_context))
    eval_ctx = jnp.asarray(eval_data.context(cfg.use_next_obs_in_context))
    train_data = jax.tree_util.tree_map(jnp.asarray, train_data)

    nets = Nets(cfg)
    shard, n_dev = seed_sharding(len(seeds))
    keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
    split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
    # the single-seed path was `key, k_init = split(key)`, so k_init is the second
    k_run, k_init = split[:, 0], jax.device_put(split[:, 1], shard)

    wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
               name=f'{exp_name}_seed{"-".join(map(str, seeds))}', group=exp_name,
               config={**dataclasses.asdict(cfg), 'stage': args.stage, 'seeds': seeds,
                       'data_dir': args.data_dir, 'train_tasks': train_tasks,
                       'eval_tasks': eval_tasks})
    progress = [ProgressCsv(os.path.join(d, 'progress.csv')) for d in out_dirs]
    print(f'{len(seeds)} seeds {seeds} on {n_dev} of {jax.local_device_count()} chips', flush=True)
    started = time.time()

    if args.stage == 'pretrain':
        state = jax.jit(jax.vmap(lambda k: create_pretrain_state(cfg, nets, k)),
                        out_shardings=shard)(k_init)
        jit_iter = jax.jit(jax.vmap(functools.partial(pretrain_iteration, cfg=cfg, nets=nets,
                                                      context_data=train_ctx)),
                           out_shardings=(shard, shard), donate_argnums=0)
        for it in range(cfg.num_iterations):
            state, metrics = jit_iter(state)
            mean = log_rows(seeds, progress, it, metrics, time.time() - started)
            losses = '  '.join(f'{k.replace("_loss", "")} {mean[k]:.4f}'
                               for k in ('focal_loss', 'recon_loss') if k in mean)
            print(f'itr {it:3d}  {losses}  '
                  f'hvar {mean["heteroscedastic_var"]:.4f}  ({time.time() - started:.0f}s)', flush=True)
        params = state.rep.params
    else:
        if args.pretrained and args.pretrained.endswith('.pth'):
            rep = representation_from_torch(args.pretrained)
            reps = [rep] * len(seeds)
        else:
            template = create_pretrain_state(cfg, nets, jax.random.PRNGKey(0)).rep.params
            reps = [load_params(args.pretrained or os.path.join(
                args.logdir, f'{algo}_mix_z0_hvar_pre', f'seed{s}', 'agent.msgpack'), template)
                for s in seeds]
        enc, unc = stack([r['encoder'] for r in reps]), stack([r['unc'] for r in reps])
        enc, unc = jax.device_put(enc, shard), jax.device_put(unc, shard)
        state = jax.jit(jax.vmap(lambda k, e, u: create_policy_state(cfg, nets, k, e, u)),
                        out_shardings=shard)(k_init, enc, unc)

        # the goal table is train tasks then eval tasks, as evaluate() expects
        env, env_params = make_point_robot(exp['env_params']['n_tasks'], cfg.max_path_length,
                                           goal_layout='semicircle', origin_start=True)
        env_params = env_params.replace(goal=env_params.goal[np.array(train_tasks + eval_tasks)])

        jit_iter = jax.jit(jax.vmap(functools.partial(policy_iteration, cfg=cfg, nets=nets,
                                                      data=train_data, context_data=train_ctx)),
                           out_shardings=(shard, shard), donate_argnums=0)
        jit_eval = jax.jit(jax.vmap(functools.partial(evaluate, cfg=cfg, nets=nets, env=env,
                                                      env_params=env_params, train_context=train_ctx,
                                                      eval_context=eval_ctx)))
        for it in range(cfg.num_iterations):
            state, metrics = jit_iter(state)
            split = jax.vmap(lambda k: jax.random.split(k, 2))(k_run)
            k_run, k_eval = split[:, 0], jax.device_put(split[:, 1], shard)
            stats = jit_eval(state, key=k_eval)
            mean = log_rows(seeds, progress, it, {**stats, **metrics}, time.time() - started)
            print(f'itr {it:3d}  zero-shot {mean["first_OnlineReturn_all_test_tasks"]:7.2f}  '
                  f'one-shot {mean["second_OnlineReturn_all_test_tasks"]:7.2f}  '
                  f'offline {mean["Average_OfflineReturn_all_test_tasks"]:7.2f}  '
                  f'({time.time() - started:.0f}s)', flush=True)
        params = {'qf1': state.qf1.params, 'qf2': state.qf2.params, 'vf': state.vf.params,
                  'target_vf': state.target_vf, 'policy': state.policy.params,
                  'encoder': state.encoder, 'unc': state.unc}

    for i, d in enumerate(out_dirs):
        save_params(os.path.join(d, 'agent.msgpack'), unstack(params, i))
        progress[i].close()
    print(f'saved agent.msgpack under {os.path.dirname(out_dirs[0])}/seed*')
    wandb.finish()


if __name__ == '__main__':
    main()
