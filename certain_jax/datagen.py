"""Stage 1: SAC behaviour policies, snapshotted at every evaluation checkpoint.

gentle_jax's `run_datagen` collects from the final policy only. CERTAIN trains
on a *mixed-quality* dataset: `pytorch_sac/train.py` calls `evaluate_sample()`
every `eval_frequency` steps once past the seed phase and writes 50 episodes
from the policy as it stands, so a task's dataset spans checkpoints 2000, 2200,
... 4800 and covers the whole learning curve.

The SAC itself is gentle_jax's -- `create_sac_state` / `sac_step` /
`collect_trajectories` unchanged -- wrapped in a segmented `lax.scan` that
hands back the actor parameters at each checkpoint. The tasks are independent,
so the vmap axis is sharded over the local devices exactly as `run_datagen`
does (5 of 20 agents per chip on a v4-8).
"""
import functools
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from gentle_jax.sac import (collect_trajectories, create_sac_state, sac_step)


def _train_with_snapshots(cfg, key, env, env_params, first, gap, n_snapshots):
    """`train_sac` with the actor parameters kept at `first`, `first+gap`, ... steps."""
    state, modules = create_sac_state(cfg, key, env, env_params)
    step_fn = functools.partial(sac_step, cfg=cfg, modules=modules, env=env,
                                env_params=env_params)
    key, scan_key = jax.random.split(key)
    keys = jax.random.split(scan_key, cfg.num_train_steps)

    state, head_rewards = jax.lax.scan(step_fn, state, keys[:first])
    head_params = state.actor.params
    n_seg = n_snapshots - 1
    seg_keys = jnp.reshape(keys[first:first + n_seg * gap],
                           (n_seg, gap) + keys.shape[1:])

    def segment(state, ks):
        state, rewards = jax.lax.scan(step_fn, state, ks)
        return state, (state.actor.params, rewards)

    _, (snapshots, seg_rewards) = jax.lax.scan(segment, state, seg_keys)
    params = jax.tree_util.tree_map(
        lambda head, rest: jnp.concatenate([head[None], rest], axis=0),
        head_params, snapshots)
    rewards = jnp.concatenate([head_rewards, seg_rewards.reshape(-1)], axis=0)
    return params, rewards


def save_trajectories(out_dir, goal_idx, obs, actions, rewards, next_obs, step):
    """Write one (task, checkpoint) in the torch collector's per-episode format."""
    task_dir = os.path.join(out_dir, f'goal_idx{goal_idx}')
    os.makedirs(task_dir, exist_ok=True)
    rows = np.concatenate([np.asarray(obs), np.asarray(actions),
                           np.asarray(rewards)[..., None],
                           np.asarray(next_obs)], axis=-1).astype(np.float64)
    for ep in range(rows.shape[0]):
        np.save(os.path.join(task_dir, f'trj_evalsample{ep}_step{step}.npy'), rows[ep])


def run_datagen_checkpoints(cfg, data_dir, checkpoints, env, env_params, n_tasks=20,
                            num_episodes=50, seed=0, matmul_precision='tensorfloat32',
                            verbose=True):
    """Train every task's SAC and collect `num_episodes` per checkpoint."""
    gaps = {b - a for a, b in zip(checkpoints, checkpoints[1:])}
    if len(gaps) > 1:
        raise ValueError(f'checkpoints must be evenly spaced, got {checkpoints}')
    first, gap = checkpoints[0], (gaps.pop() if gaps else 0)
    if checkpoints[-1] > cfg.num_train_steps:
        raise ValueError(f'checkpoint {checkpoints[-1]} past num_train_steps')

    key = jax.random.PRNGKey(seed)
    train_key, collect_key = jax.random.split(key)

    def one_task(k, goal):
        return _train_with_snapshots(cfg, k, env, env_params.replace(goal=goal),
                                     first, gap, len(checkpoints))

    n_dev = jax.local_device_count()
    while n_dev > 1 and n_tasks % n_dev:
        n_dev -= 1
    mesh = jax.make_mesh((n_dev,), ('task',), devices=jax.local_devices()[:n_dev])
    by_task = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('task'))

    t0 = time.time()
    with jax.default_matmul_precision(matmul_precision):
        keys = jax.device_put(jax.random.split(train_key, n_tasks), by_task)
        goals = jax.device_put(env_params.goal, by_task)
        params, rewards = jax.block_until_ready(
            jax.jit(jax.vmap(one_task), out_shardings=by_task)(keys, goals))
    if verbose:
        ep = np.asarray(rewards).reshape(n_tasks, -1, cfg.max_episode_steps).sum(axis=2)
        print(f'  stage 1: {n_tasks} SAC agents x {checkpoints[-1]} steps in '
              f'{time.time() - t0:.0f}s ({n_tasks // n_dev} per device x {n_dev})')
        print(f'    mean episode return  first 20 eps {ep[:, :20].mean():7.2f}   '
              f'last 20 eps {ep[:, -20:].mean():7.2f}')

    # rebuild the modules so collect_trajectories can apply the stored params
    _, modules = create_sac_state(cfg, key, env,
                                  env_params.replace(goal=env_params.goal[0]))

    t0 = time.time()
    @jax.jit
    def collect(task_params, goal, k):
        return jax.vmap(lambda p, kk: collect_trajectories(
            cfg, p, modules, env, env_params.replace(goal=goal), kk, num_episodes)
        )(task_params, jax.random.split(k, len(checkpoints)))

    for task in range(n_tasks):
        task_params = jax.tree_util.tree_map(lambda x: x[task], params)
        obs, actions, rewards_, next_obs = collect(
            task_params, env_params.goal[task], jax.random.fold_in(collect_key, task))
        obs, actions = np.asarray(obs), np.asarray(actions)
        rewards_, next_obs = np.asarray(rewards_), np.asarray(next_obs)
        for i, step in enumerate(checkpoints):
            save_trajectories(data_dir, task, obs[i], actions[i], rewards_[i],
                              next_obs[i], step)
    if verbose:
        print(f'  stage 2: {n_tasks} x {len(checkpoints)} checkpoints x {num_episodes} '
              f'episodes written to {data_dir} ({time.time() - t0:.0f}s)')
