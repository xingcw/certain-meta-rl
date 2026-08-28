"""Offline dataset loading for CERTAIN's mixed-quality datasets.

gentle_jax's loader reads one SAC checkpoint per task; CERTAIN trains on the
`mix` dataset, every checkpoint the behaviour policy wrote, which is what
`OfflineMetaRLAlgorithm.init_buffer` globs off disk. The two on-disk layouts
both appear here:

    trj_evalsample<n>_step<s>.npy   (T, 2*obs + act + 1) float64  -- the torch
        collector's `np.concatenate([obs, action, [reward], next_obs])` rows;
    trj_evalsample<n>_step<s>.npy   (T, 4) object                 -- gentle_jax's
        `save_trajectories`, one cell per field;
    step<s>.npz                     obs / actions / rewards / next_obs, each
        (n_episodes, ep_len, dim) -- one file per checkpoint instead of one per
        episode. 15k tiny .npy files move badly between machines, so a dataset
        is usually shipped in this form. Preferred when present.

Observations are left unnormalised for point-robot: `launch_experiment.py` only
wraps the env in a normaliser when the data directory holds a `normalizer.npz`,
and the point-robot pipeline never writes one.
"""
import glob
import os
import re

import numpy as np

from gentle_jax.data import RunningMeanStd, TaskData

_STEP_RE = re.compile(r'trj_evalsample\d+_step(\d+)\.npy$')
_NPZ_RE = re.compile(r'step(\d+)\.npz$')


def _step_npz(data_dir, task_idx, step):
    return os.path.join(data_dir, f'goal_idx{task_idx}', f'step{step}.npz')


def list_checkpoints(data_dir, task_idx):
    """Ascending SAC checkpoint steps that have trajectories for one task."""
    task_dir = os.path.join(data_dir, f'goal_idx{task_idx}')
    steps = {int(m.group(1)) for m in
             map(_STEP_RE.search, glob.glob(os.path.join(task_dir, 'trj_evalsample*_step*.npy')))
             if m}
    steps |= {int(m.group(1)) for m in
              map(_NPZ_RE.search, glob.glob(os.path.join(task_dir, 'step*.npz'))) if m}
    if not steps:
        raise FileNotFoundError(f'no trajectories under {task_dir}')
    return sorted(steps)


def _episode(path, obs_dim, action_dim):
    """One episode as (obs, action, reward, next_obs), either .npy layout."""
    trj = np.load(path, allow_pickle=True)
    if trj.dtype == object:
        return (np.stack(trj[:, 0]), np.stack(trj[:, 1]),
                np.asarray(list(trj[:, 2]), dtype=np.float64).reshape(-1, 1),
                np.stack(trj[:, 3]))
    obs, action, reward, next_obs = np.array_split(
        trj, [obs_dim, obs_dim + action_dim, -obs_dim], axis=-1)
    return obs, action, reward, next_obs


def _checkpoint(data_dir, task_idx, step, n_trj, obs_dim, action_dim):
    """One (task, checkpoint) as flat (n_trj * ep_len, dim) arrays plus terminals.

    Episodes stay in `evalsample` order and are concatenated end to end, which
    is the order `OfflineMetaRLAlgorithm.init_buffer` reads them in.
    """
    npz = _step_npz(data_dir, task_idx, step)
    if os.path.exists(npz):
        with np.load(npz) as z:
            fields = [z[k][:n_trj] for k in ('obs', 'actions', 'rewards', 'next_obs')]
        n_ep, ep_len = fields[0].shape[:2]
        if n_ep < n_trj:
            raise ValueError(f'{npz}: {n_ep} episodes, n_trj={n_trj}')
        terminal = np.zeros((n_ep, ep_len, 1))
        terminal[:, -1] = 1
        fields.append(terminal)
        return [a.reshape(n_ep * ep_len, -1) for a in fields]

    parts = [[], [], [], [], []]
    for n in range(n_trj):
        path = os.path.join(data_dir, f'goal_idx{task_idx}',
                            f'trj_evalsample{n}_step{step}.npy')
        obs, action, reward, next_obs = _episode(path, obs_dim, action_dim)
        terminal = np.zeros((obs.shape[0], 1))
        terminal[-1] = 1
        for lst, arr in zip(parts, (obs, action, reward, next_obs, terminal)):
            lst.append(arr)
    return [np.concatenate(p) for p in parts]


def load_tasks(data_dir, task_indices, n_trj, steps, obs_dim, action_dim):
    """Stack every (checkpoint, episode) of the given tasks: (n_tasks, T, dim)."""
    out = [[], [], [], [], []]
    for task_idx in task_indices:
        fields = [[], [], [], [], []]
        for step in steps:
            for lst, arr in zip(fields, _checkpoint(data_dir, task_idx, step, n_trj,
                                                    obs_dim, action_dim)):
                lst.append(arr)
        for lst, parts in zip(out, fields):
            lst.append(np.concatenate(parts))
    lengths = {a.shape[0] for a in out[0]}
    if len(lengths) != 1:
        raise ValueError(f'tasks have differing transition counts: {sorted(lengths)}')
    return [np.stack(x) for x in out]


def build_dataset(data_dir, train_tasks, eval_tasks, n_trj, steps, obs_dim=2,
                  action_dim=2, normalize_obs=True, load_eval=True):
    """Train and eval `TaskData`, plus the observation normaliser (None if unused)."""
    tr = load_tasks(data_dir, train_tasks, n_trj, steps, obs_dim, action_dim)

    normalizer = None
    if normalize_obs:
        normalizer = RunningMeanStd(shape=obs_dim)
        normalizer.update(tr[0].reshape(-1, obs_dim))

    def finish(arrays):
        obs, actions, rewards, next_obs, terminals = arrays
        norm = normalizer.forward if normalizer is not None else (lambda x: x)
        return TaskData(obs=norm(obs).astype(np.float32),
                        actions=actions.astype(np.float32),
                        rewards=rewards.astype(np.float32),
                        next_obs=norm(next_obs).astype(np.float32),
                        terminals=terminals.astype(np.float32))

    eval_data = None
    if load_eval:
        eval_data = finish(load_tasks(data_dir, eval_tasks, n_trj, steps,
                                      obs_dim, action_dim))
    return finish(tr), eval_data, normalizer
