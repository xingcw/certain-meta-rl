"""Point-Robot as CERTAIN's `rlkit.envs.point_robot.PointEnv` defines it.

gentle_jax's PointRobot follows GENTLE's variant of the same env: goals drawn
uniformly from the unit square (seeded RandomState(1337)) and episodes that
reset to a uniform random position. CERTAIN's PointEnv differs in exactly two
places -- the goals sit on the unit upper semicircle, `angles =
linspace(0, pi, n_tasks)`, and `reset_model` puts the agent at the origin -- so
the dynamics, the NormalizedBoxEnv action rescaling and the reward come
straight from gentle_jax.
"""
import jax.numpy as jnp
import numpy as np

from gentle_jax.envs import (ObsNorm, PointRobot, PointRobotParams,
                             PointRobotState, point_robot_goals)


class PointRobotOrigin(PointRobot):
    """PointRobot whose episodes all start at (0, 0), as PointEnv.reset_model does."""

    def reset(self, key, params):
        pos = jnp.zeros((self.obs_dim,), dtype=jnp.float32)
        state = PointRobotState(pos=pos, time=jnp.array(0, dtype=jnp.int32))
        return params.obs_norm.forward(pos), state


def semicircle_goals(n_tasks, radius=1.0):
    """PointEnv's goal set: `n_tasks` points on the unit upper half circle."""
    angles = np.linspace(0.0, np.pi, num=n_tasks)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)],
                    axis=1).astype(np.float64)


GOAL_LAYOUTS = {'semicircle': semicircle_goals, 'square': point_robot_goals}


def make_point_robot(n_tasks, max_episode_steps=20, obs_norm=None,
                     goal_layout='square', origin_start=False):
    """Env and params batched over `n_tasks` goals; defaults reproduce gentle_jax."""
    env = PointRobotOrigin() if origin_start else PointRobot()
    goals = jnp.asarray(GOAL_LAYOUTS[goal_layout](n_tasks), dtype=jnp.float32)
    if obs_norm is None:
        obs_norm = ObsNorm.identity(env.obs_dim)
    return env, PointRobotParams(goal=goals, obs_norm=obs_norm,
                                 max_episode_steps=max_episode_steps)
