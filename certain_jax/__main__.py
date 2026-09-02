"""FOCAL/UNICORN + CERTAIN on Point-Robot: `python -m certain_jax --stage {pretrain,policy} [--algo_type UNICORN]`.

Mirrors run_point_robot.sh stage for stage on the torch-generated dataset in
./offline_dataset/point-robot. Metrics go to wandb only.
"""
import argparse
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

from gentle_jax.data import build_dataset, list_checkpoints
from gentle_jax.envs import make_point_robot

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
        use_brac=bool(ap['use_brac']),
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
    from gentle_jax.sac import SacConfig, run_datagen_checkpoints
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
                            num_episodes=exp['algo_params']['n_trj'], seed=args.seed)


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
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--z_strategy', default='weighted')
    ap.add_argument('--use_hvar', type=int, default=1)
    ap.add_argument('--train_z0_policy', type=int, default=1)
    ap.add_argument('--hvar_punish_w', type=float, default=None)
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
    out_dir = os.path.join(args.logdir, exp_name, f'seed{args.seed}')

    train_tasks, eval_tasks, train_data, eval_data = load_data(exp, args.data_dir, cfg)
    train_ctx = jnp.asarray(train_data.context(cfg.use_next_obs_in_context))
    eval_ctx = jnp.asarray(eval_data.context(cfg.use_next_obs_in_context))
    train_data = jax.tree_util.tree_map(jnp.asarray, train_data)

    nets = Nets(cfg)
    key = jax.random.PRNGKey(args.seed)
    key, k_init = jax.random.split(key)

    wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
               name=f'{exp_name}_seed{args.seed}', group=exp_name,
               config={**dataclasses.asdict(cfg), 'stage': args.stage, 'seed': args.seed,
                       'data_dir': args.data_dir, 'train_tasks': train_tasks,
                       'eval_tasks': eval_tasks})
    started = time.time()

    if args.stage == 'pretrain':
        state = create_pretrain_state(cfg, nets, k_init)
        jit_iter = jax.jit(functools.partial(pretrain_iteration, cfg=cfg, nets=nets,
                                             context_data=train_ctx))
        for it in range(cfg.num_iterations):
            state, metrics = jit_iter(state)
            metrics = {k: float(v) for k, v in metrics.items()}
            wandb.log({'Epoch': it, **metrics, 'time': time.time() - started}, step=it)
            losses = '  '.join(f'{k.replace("_loss", "")} {metrics[k]:.4f}'
                               for k in ('focal_loss', 'recon_loss') if k in metrics)
            print(f'itr {it:3d}  {losses}  '
                  f'hvar {metrics["heteroscedastic_var"]:.4f}  ({time.time() - started:.0f}s)', flush=True)
        save_params(os.path.join(out_dir, 'agent.msgpack'), state.rep.params)
        print(f'saved {out_dir}/agent.msgpack')
    else:
        pretrained = args.pretrained or os.path.join(
            args.logdir, f'{algo}_mix_z0_hvar_pre', f'seed{args.seed}', 'agent.msgpack')
        if pretrained.endswith('.pth'):
            rep = representation_from_torch(pretrained)
        else:
            tmp = create_pretrain_state(cfg, nets, k_init).rep.params
            rep = load_params(pretrained, tmp)
        state = create_policy_state(cfg, nets, k_init, rep['encoder'], rep['unc'])

        # the goal table is train tasks then eval tasks, as evaluate() expects
        env, env_params = make_point_robot(exp['env_params']['n_tasks'], cfg.max_path_length,
                                           goal_layout='semicircle', origin_start=True)
        env_params = env_params.replace(goal=env_params.goal[np.array(train_tasks + eval_tasks)])

        jit_iter = jax.jit(functools.partial(policy_iteration, cfg=cfg, nets=nets,
                                             data=train_data, context_data=train_ctx))
        jit_eval = jax.jit(functools.partial(evaluate, cfg=cfg, nets=nets, env=env,
                                             env_params=env_params, train_context=train_ctx,
                                             eval_context=eval_ctx))
        for it in range(cfg.num_iterations):
            state, metrics = jit_iter(state)
            key, k_eval = jax.random.split(key)
            stats = jit_eval(state, key=k_eval)
            row = {'Epoch': it, **{k: float(v) for k, v in stats.items()},
                   **{k: float(v) for k, v in metrics.items()}, 'time': time.time() - started}
            wandb.log(row, step=it)
            print(f'itr {it:3d}  zero-shot {row["first_OnlineReturn_all_test_tasks"]:7.2f}  '
                  f'one-shot {row["second_OnlineReturn_all_test_tasks"]:7.2f}  '
                  f'offline {row["Average_OfflineReturn_all_test_tasks"]:7.2f}  '
                  f'({time.time() - started:.0f}s)', flush=True)
        save_params(os.path.join(out_dir, 'agent.msgpack'),
                    {'qf1': state.qf1.params, 'qf2': state.qf2.params, 'vf': state.vf.params,
                     'target_vf': state.target_vf, 'policy': state.policy.params,
                     'encoder': state.encoder, 'unc': state.unc})
        print(f'saved {out_dir}/agent.msgpack')
    wandb.finish()


if __name__ == '__main__':
    main()
