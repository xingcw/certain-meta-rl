"""FOCAL/UNICORN + CERTAIN meta-training and one-shot evaluation.

Port of rlkit.torch.sac.certain.CERTAINSoftActorCritic (BRAC policy update
path) and the evaluation protocols of rlkit.core.rl_algorithm that the paper
reports. Two stages, as in the torch code with `separate_train=True`:

pretrain  the context encoder and the uncertainty net on the representation
          loss (FOCAL: distance metric; UNICORN: recon NLL + weighted FOCAL,
          plus the decoder) wrapped in the heteroscedastic NLL; the policy is
          untouched.
policy    with the encoder frozen, one SAC-style step per update:
          1. z per task from a fresh context batch (uncertainty-weighted);
          2. the SAC batch is doubled: [z-conditioned ; z0-conditioned], the
             second half being the context-collecting policy pi(a|s, z0=0);
          3. Q target r*reward_scale + gamma(1-d)V' - alpha*sigma^2(s,a,r) with
             the penalty applied to the z0 half only (paper Eq. 13). The torch
             code reshapes the penalty to (n, 2) before concatenating, which
             broadcasts the target to two mis-paired columns; the intended
             (2n, 1) form is used here;
          4. V target min Q(s, pi(s)) - log pi; soft target update;
          5. policy loss log pi - min Q (+ alpha_brac * KL dual when use_brac)
             plus the mean/log-std regularizers.

Randomness is threaded explicitly; the policy sample used in the V target and
in the policy loss is the same draw, as it is one tensor in torch.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.train_state import TrainState

from gentle_jax.networks import Mlp, TanhGaussianPolicy, tanh_normal_sample

from certain_jax.losses import (encode, focal_loss, heteroscedastic_loss,
                                infer_z, recon_loss, uncertainty)


@struct.dataclass
class CertainConfig:
    obs_dim: int = struct.field(pytree_node=False, default=2)
    action_dim: int = struct.field(pytree_node=False, default=2)
    latent_dim: int = struct.field(pytree_node=False, default=20)
    net_size: int = struct.field(pytree_node=False, default=256)
    encoder_hidden: int = struct.field(pytree_node=False, default=200)
    use_next_obs_in_context: bool = struct.field(pytree_node=False, default=False)
    num_train_tasks: int = struct.field(pytree_node=False, default=10)
    num_eval_tasks: int = struct.field(pytree_node=False, default=10)
    meta_batch: int = struct.field(pytree_node=False, default=10)
    batch_size: int = struct.field(pytree_node=False, default=256)
    embedding_batch_size: int = struct.field(pytree_node=False, default=1024)
    num_iterations: int = struct.field(pytree_node=False, default=65)
    num_train_steps_per_itr: int = struct.field(pytree_node=False, default=1000)
    max_path_length: int = struct.field(pytree_node=False, default=20)
    first_path_len: int = struct.field(pytree_node=False, default=20)
    num_evals: int = struct.field(pytree_node=False, default=3)
    eval_deterministic: bool = struct.field(pytree_node=False, default=False)
    z_strategy: str = struct.field(pytree_node=False, default='weighted')
    use_focal_loss: bool = struct.field(pytree_node=False, default=True)
    use_recon_loss: bool = struct.field(pytree_node=False, default=False)
    use_hvar: bool = struct.field(pytree_node=False, default=True)
    train_z0_policy: bool = struct.field(pytree_node=False, default=True)
    max_entropy: bool = struct.field(pytree_node=False, default=True)
    use_brac: bool = struct.field(pytree_node=False, default=False)
    use_value_penalty: bool = struct.field(pytree_node=False, default=False)
    c_iter: int = struct.field(pytree_node=False, default=3)
    discount: float = 0.9
    reward_scale: float = 100.0
    soft_target_tau: float = 0.005
    focal_loss_weight: float = 1.0
    recon_loss_weight: float = 1.0
    hete_offset: float = 10.0
    hvar_punish_w: float = 10.0
    context_lr: float = 3e-4
    policy_lr: float = 3e-4
    qf_lr: float = 3e-4
    vf_lr: float = 3e-4
    c_lr: float = 1e-4
    alpha_lr: float = 1.0
    alpha_init: float = 500.0
    alpha_max: float = 2000.0
    target_divergence: float = 0.05
    gradient_penalty_gamma: float = 5.0
    policy_mean_reg_weight: float = 1e-3
    policy_std_reg_weight: float = 1e-3

    @property
    def context_dim(self):
        d = self.obs_dim + self.action_dim + 1
        return d + self.obs_dim if self.use_next_obs_in_context else d

    @property
    def decoder_out_dim(self):
        # mean and variance of the Gaussian over r (and s' when in context)
        return 2 * (1 + self.obs_dim) if self.use_next_obs_in_context else 2


class Nets(object):
    """The modules of launch_experiment.py, built once and closed over by the jitted functions."""

    def __init__(self, cfg):
        h = (cfg.net_size,) * 3
        self.encoder = Mlp(hidden_sizes=(cfg.encoder_hidden,) * 3,
                           output_size=cfg.latent_dim, output_activation='tanh')
        self.unc = Mlp(hidden_sizes=(cfg.net_size,), output_size=1)
        # torch's context_decoder (MlpDecoder [200]*3, identity output)
        self.decoder = Mlp(hidden_sizes=(cfg.encoder_hidden,) * 3,
                           output_size=cfg.decoder_out_dim)
        self.qf = Mlp(hidden_sizes=h, output_size=1)
        self.vf = Mlp(hidden_sizes=h, output_size=1)
        self.c = Mlp(hidden_sizes=h, output_size=1)
        self.policy = TanhGaussianPolicy(hidden_sizes=h, action_dim=cfg.action_dim)

    def act(self, policy_params, obs, z, key=None, deterministic=False):
        """Squashed action, its log-prob, and the pre-squash mean / log-std."""
        mean, log_std = self.policy.apply({'params': policy_params},
                                          jnp.concatenate([obs, z], axis=-1))
        if deterministic:
            return jnp.tanh(mean), None, mean, log_std
        action, log_prob, _ = tanh_normal_sample(key, mean, log_std)
        return action, log_prob, mean, log_std

    def q(self, params, obs, action, z):
        return self.qf.apply({'params': params}, jnp.concatenate([obs, action, z], axis=-1))

    def v(self, params, obs, z):
        return self.vf.apply({'params': params}, jnp.concatenate([obs, z], axis=-1))

    def c_logits(self, params, obs, action, z):
        return self.c.apply({'params': params}, jnp.concatenate([obs, action, z], axis=-1))


@struct.dataclass
class PretrainState:
    rep: TrainState          # params = {'encoder': ..., 'unc': ...}
    step: jnp.ndarray
    rng: jnp.ndarray


@struct.dataclass
class PolicyState:
    encoder: dict            # frozen
    unc: dict                # frozen
    qf1: TrainState
    qf2: TrainState
    vf: TrainState
    target_vf: dict
    policy: TrainState
    c: TrainState
    alpha: jnp.ndarray       # BRAC divergence weight (raw, clipped on use)
    step: jnp.ndarray
    rng: jnp.ndarray


def init_representation(cfg, nets, key):
    k_enc, k_unc = jax.random.split(key)
    ctx = jnp.zeros((1, 1, cfg.context_dim))
    params = {'encoder': nets.encoder.init(k_enc, ctx)['params'],
              'unc': nets.unc.init(k_unc, jnp.zeros((1, 1, cfg.latent_dim)))['params']}
    if cfg.use_recon_loss:
        s_z_a = jnp.zeros((1, 1, cfg.obs_dim + cfg.latent_dim + cfg.action_dim))
        params['decoder'] = nets.decoder.init(jax.random.fold_in(key, 2), s_z_a)['params']
    return params


def create_pretrain_state(cfg, nets, key):
    k_init, k_rng = jax.random.split(key)
    # torch uses one Adam per module with the same lr; Adam is per-parameter so one suffices
    rep = TrainState.create(apply_fn=None, params=init_representation(cfg, nets, k_init),
                            tx=optax.adam(cfg.context_lr))
    return PretrainState(rep=rep, step=jnp.array(0, jnp.int32), rng=k_rng)


def create_policy_state(cfg, nets, key, encoder_params, unc_params):
    keys = jax.random.split(key, 6)
    obs_z = jnp.zeros((1, cfg.obs_dim + cfg.latent_dim))
    q_in = jnp.zeros((1, cfg.obs_dim + cfg.action_dim + cfg.latent_dim))
    qf1 = nets.qf.init(keys[0], q_in)['params']
    qf2 = nets.qf.init(keys[1], q_in)['params']
    vf = nets.vf.init(keys[2], obs_z)['params']
    c = nets.c.init(keys[3], q_in)['params']
    policy = nets.policy.init(keys[4], obs_z)['params']
    mk = lambda p, lr: TrainState.create(apply_fn=None, params=p, tx=optax.adam(lr))
    return PolicyState(
        encoder=encoder_params, unc=unc_params,
        qf1=mk(qf1, cfg.qf_lr), qf2=mk(qf2, cfg.qf_lr), vf=mk(vf, cfg.vf_lr),
        target_vf=vf, policy=mk(policy, cfg.policy_lr), c=mk(c, cfg.c_lr),
        alpha=jnp.array(cfg.alpha_init, jnp.float32),
        step=jnp.array(0, jnp.int32), rng=keys[5])


# --------------------------------------------------------------------------
# batch sampling (uniform with replacement per task, as rlkit's random_batch)
# --------------------------------------------------------------------------

def sample_indices(cfg, key):
    return jax.random.permutation(key, cfg.num_train_tasks)[:cfg.meta_batch]


def sample_context(cfg, context_data, indices, key):
    n = context_data.shape[1]
    rows = jax.random.randint(key, (indices.shape[0], cfg.embedding_batch_size), 0, n)
    return context_data[indices[:, None], rows]


def sample_sac(cfg, data, indices, key):
    n = data.obs.shape[1]
    rows = jax.random.randint(key, (indices.shape[0], cfg.batch_size), 0, n)
    t = indices[:, None]
    flat = lambda x: x[t, rows].reshape(indices.shape[0] * cfg.batch_size, -1)
    return (flat(data.obs), flat(data.actions), flat(data.rewards),
            flat(data.next_obs), flat(data.terminals))


# --------------------------------------------------------------------------
# stage 1: representation pretraining
# --------------------------------------------------------------------------

def pretrain_step(state, key, cfg, nets, context_data):
    k_perm, k_ctx = jax.random.split(key)
    indices = sample_indices(cfg, k_perm)
    context = sample_context(cfg, context_data, indices, k_ctx)

    def loss_fn(params):
        z = encode(nets.encoder, params['encoder'], context)
        total = 0.0
        metrics = {}
        if cfg.use_focal_loss:
            focal = focal_loss(z.mean(axis=1), indices)
            total += cfg.focal_loss_weight * focal
            metrics['focal_loss'] = focal
        if cfg.use_recon_loss:
            recon = recon_loss(nets.decoder, params['decoder'], z, context,
                               cfg.obs_dim, cfg.action_dim)
            total += cfg.recon_loss_weight * recon
            metrics['recon_loss'] = recon
        var_mean = uncertainty(nets.unc, params['unc'], jax.lax.stop_gradient(z)).mean()
        # torch applies hete_offset only on the UNICORN/RECON path
        offset = cfg.hete_offset if cfg.use_recon_loss else 0.0
        loss = heteroscedastic_loss(total, var_mean, offset) if cfg.use_hvar else total
        return loss, {**metrics, 'total_loss': total,
                      'heteroscedastic_var': var_mean, 'heteroscedastic_loss': loss}

    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.rep.params)
    rep = state.rep.apply_gradients(grads=grads)
    return state.replace(rep=rep, step=state.step + 1), metrics


def pretrain_iteration(state, cfg, nets, context_data):
    rng, k_steps = jax.random.split(state.rng)
    state = state.replace(rng=rng)
    body = functools.partial(pretrain_step, cfg=cfg, nets=nets, context_data=context_data)
    state, traces = jax.lax.scan(lambda s, k: body(s, k), state,
                                 jax.random.split(k_steps, cfg.num_train_steps_per_itr))
    return state, {k: v.mean() for k, v in traces.items()}


# --------------------------------------------------------------------------
# BRAC pieces (rlkit.torch.brac.divergences, KL dual form)
# --------------------------------------------------------------------------

def kl_dual_estimate(nets, c_params, obs, a_policy, a_behavior, z):
    logits_p = nets.c_logits(c_params, obs, a_policy, z)
    logits_b = nets.c_logits(c_params, obs, a_behavior, z)
    return -jax.nn.softplus(logits_b) + jnp.log(jax.nn.softplus(logits_p) + 1e-8) + 1.0


def dual_critic_loss(nets, c_params, obs, a_policy, a_behavior, z, key, gamma):
    est = kl_dual_estimate(nets, c_params, obs, a_policy, a_behavior, z)
    u = jax.random.uniform(key, (obs.shape[0], 1))
    a_intpl = a_policy + u * (a_behavior - a_policy)

    def scalar_c(a, o, zz):
        return nets.c_logits(c_params, o[None], a[None], zz[None])[0, 0]

    grad_a = jax.vmap(jax.grad(scalar_c))(a_intpl, obs, z)
    slope = jnp.sqrt(1e-8 + jnp.sum(grad_a ** 2, axis=-1))
    penalty = gamma * jnp.mean(jax.nn.relu(slope - 1.0) ** 2)
    return -est.mean() + penalty


def clipped_alpha(state, cfg):
    return jnp.clip(state.alpha, 0.0, cfg.alpha_max)


# --------------------------------------------------------------------------
# stage 2: policy training
# --------------------------------------------------------------------------

def _policy_batch(state, cfg, nets, data, context_data, key):
    """One doubled SAC batch: z-conditioned rows followed by z0-conditioned rows."""
    k_perm, k_ctx, k_sac = jax.random.split(key, 3)
    indices = sample_indices(cfg, k_perm)
    context = sample_context(cfg, context_data, indices, k_ctx)
    z_task, _ = infer_z(nets.encoder, nets.unc, state.encoder, state.unc,
                        context, cfg.z_strategy)
    obs, actions, rewards, next_obs, terms = sample_sac(cfg, data, indices, k_sac)
    z = jnp.repeat(z_task, cfg.batch_size, axis=0)
    if cfg.train_z0_policy:
        dup = lambda x: jnp.concatenate([x, x], axis=0)
        obs, actions, rewards, next_obs, terms = map(dup, (obs, actions, rewards, next_obs, terms))
        z = jnp.concatenate([z, jnp.zeros_like(z)], axis=0)
    return obs, actions, rewards, next_obs, terms, z


def policy_step(state, key, cfg, nets, data, context_data):
    k_batch, k_act, k_c, k_extra = jax.random.split(key, 4)
    obs, actions, rewards, next_obs, terms, z = _policy_batch(
        state, cfg, nets, data, context_data, k_batch)
    n = obs.shape[0]

    new_actions, log_pi, _, _ = nets.act(state.policy.params, obs, z, key=k_act)
    metrics = {'log_pi': log_pi.mean()}

    # ---- BRAC dual critic and divergence estimate --------------------------
    if cfg.use_brac:
        def c_update(c_state, o, a_p, a_b, zz, k):
            loss, grads = jax.value_and_grad(dual_critic_loss, argnums=1)(
                nets, c_state.params, o, jax.lax.stop_gradient(a_p), a_b, zz, k,
                cfg.gradient_penalty_gamma)
            return c_state.apply_gradients(grads=grads), loss

        c_state, c_loss = c_update(state.c, obs, new_actions, actions, z, k_c)
        # torch's _optimize_c draws a fresh batch and policy sample for each extra iteration
        for i in range(cfg.c_iter - 1):
            ke = jax.random.fold_in(k_extra, i)
            kb, ka, kc = jax.random.split(ke, 3)
            o2, a2, _, _, _, z2 = _policy_batch(state, cfg, nets, data, context_data, kb)
            na2, _, _, _ = nets.act(state.policy.params, o2, z2, key=ka)
            c_state, c_loss = c_update(c_state, o2, na2, a2, z2, kc)
        state = state.replace(c=c_state)
        div_estimate = kl_dual_estimate(nets, c_state.params, obs, new_actions, actions, z)
        metrics['c_loss'] = c_loss
        metrics['div_estimate'] = div_estimate.mean()
    else:
        div_estimate = jnp.zeros((n, 1))

    # ---- Q target -------------------------------------------------------------
    target_v = nets.v(state.target_vf, next_obs, z)
    if cfg.use_brac and cfg.use_value_penalty:
        target_v = target_v - clipped_alpha(state, cfg) * div_estimate
    rewards_scaled = rewards * cfg.reward_scale
    if cfg.train_z0_policy:
        half = n // 2
        parts = [obs[:half], actions[:half], rewards_scaled[:half]]
        if cfg.use_next_obs_in_context:
            parts.append(next_obs[:half])
        transitions = jnp.concatenate(parts, axis=-1)
        var = uncertainty(nets.unc, state.unc, encode(nets.encoder, state.encoder, transitions))
        penalty = jnp.concatenate([jnp.zeros_like(var), var], axis=0)
        metrics['heteroscedastic_var'] = var.mean()
    else:
        penalty = jnp.zeros((n, 1))
    q_target = jax.lax.stop_gradient(
        rewards_scaled + (1.0 - terms) * cfg.discount * target_v - cfg.hvar_punish_w * penalty)

    def qf_loss_fn(params):
        return jnp.mean((nets.q(params, obs, actions, z) - q_target) ** 2)

    q1_loss, g1 = jax.value_and_grad(qf_loss_fn)(state.qf1.params)
    q2_loss, g2 = jax.value_and_grad(qf_loss_fn)(state.qf2.params)
    qf1 = state.qf1.apply_gradients(grads=g1)
    qf2 = state.qf2.apply_gradients(grads=g2)
    metrics['qf_loss'] = q1_loss + q2_loss
    metrics['q_target'] = q_target.mean()

    # ---- V and its target ------------------------------------------------------
    def min_q(a):
        return jnp.minimum(nets.q(qf1.params, obs, a, z), nets.q(qf2.params, obs, a, z))

    min_q_new = min_q(jax.lax.stop_gradient(new_actions))
    v_target = jax.lax.stop_gradient(min_q_new - log_pi if cfg.max_entropy else min_q_new)

    def vf_loss_fn(params):
        return jnp.mean((nets.v(params, obs, z) - v_target) ** 2)

    v_loss, gv = jax.value_and_grad(vf_loss_fn)(state.vf.params)
    vf = state.vf.apply_gradients(grads=gv)
    target_vf = optax.incremental_update(vf.params, state.target_vf, cfg.soft_target_tau)
    metrics['vf_loss'] = v_loss
    metrics['v_target'] = v_target.mean()

    # ---- policy -------------------------------------------------------------------
    alpha = clipped_alpha(state, cfg)

    def policy_loss_fn(params):
        a, lp, mean, log_std = nets.act(params, obs, z, key=k_act)
        q = min_q(a)
        if cfg.use_brac:
            div = kl_dual_estimate(nets, state.c.params, obs, a, actions, z)
            loss = (lp - q + alpha * div).mean() if cfg.max_entropy else (-q + alpha * div).mean()
        else:
            loss = (lp - q).mean() if cfg.max_entropy else -q.mean()
        reg = (cfg.policy_mean_reg_weight * (mean ** 2).mean()
               + cfg.policy_std_reg_weight * (log_std ** 2).mean())
        return loss + reg, (mean.mean(), log_std.mean())

    (p_loss, (mean_m, log_std_m)), gp = jax.value_and_grad(policy_loss_fn, has_aux=True)(
        state.policy.params)
    policy = state.policy.apply_gradients(grads=gp)
    metrics.update(policy_loss=p_loss, policy_mean=mean_m, policy_log_std=log_std_m)

    # ---- BRAC alpha: plain SGD on -alpha * (div - target) ---------------------------
    if cfg.use_brac:
        new_alpha = state.alpha + cfg.alpha_lr * jnp.mean(div_estimate - cfg.target_divergence)
        state = state.replace(alpha=new_alpha)
        metrics['alpha'] = alpha

    state = state.replace(qf1=qf1, qf2=qf2, vf=vf, target_vf=target_vf, policy=policy,
                          step=state.step + 1)
    return state, metrics


def policy_iteration(state, cfg, nets, data, context_data):
    rng, k_steps = jax.random.split(state.rng)
    state = state.replace(rng=rng)
    body = functools.partial(policy_step, cfg=cfg, nets=nets, data=data,
                             context_data=context_data)
    state, traces = jax.lax.scan(lambda s, k: body(s, k), state,
                                 jax.random.split(k_steps, cfg.num_train_steps_per_itr))
    return state, {k: v.mean() for k, v in traces.items()}


# --------------------------------------------------------------------------
# evaluation (rl_algorithm._do_eval): one-shot, random collector, offline context
# --------------------------------------------------------------------------

def _rollout(env, env_params, nets, policy_params, z, key, length, deterministic,
             random_actions=False):
    reset_key, key = jax.random.split(key)
    obs0, state0 = env.reset(reset_key, env_params)

    def body(carry, k):
        obs, st = carry
        k_act, k_env = jax.random.split(k)
        if random_actions:
            action = jax.random.uniform(k_act, (env.action_dim,), minval=-1.0, maxval=1.0)
        else:
            action = nets.act(policy_params, obs[None], z[None], key=k_act,
                              deterministic=deterministic)[0][0]
        next_obs, next_st, reward, _, _ = env.step_env(k_env, st, action, env_params)
        return (next_obs, next_st), (obs, action, reward, next_obs)

    _, (obs, actions, rewards, next_obs) = jax.lax.scan(
        body, (obs0, state0), jax.random.split(key, length))
    return obs, actions, rewards, next_obs


def _context_of(cfg, obs, actions, rewards, next_obs):
    parts = [obs, actions, rewards[:, None]]
    if cfg.use_next_obs_in_context:
        parts.append(next_obs)
    return jnp.concatenate(parts, axis=-1)


def _infer_single(state, cfg, nets, context):
    z, _ = infer_z(nets.encoder, nets.unc, state.encoder, state.unc, context[None], cfg.z_strategy)
    return z[0]


def eval_two_shots(state, cfg, nets, env, env_params, key, random_first):
    """Episode 1 with z0 (or uniform random actions), infer z, episode 2 with z."""
    k1, k2 = jax.random.split(key)
    zero_z = jnp.zeros((cfg.latent_dim,))
    o, a, r, no = _rollout(env, env_params, nets, state.policy.params, zero_z, k1,
                           cfg.first_path_len, cfg.eval_deterministic, random_actions=random_first)
    z = _infer_single(state, cfg, nets, _context_of(cfg, o, a, r, no))
    _, _, r2, _ = _rollout(env, env_params, nets, state.policy.params, z, k2,
                           cfg.max_path_length, cfg.eval_deterministic)
    return r.sum(), r2.sum()


def eval_offline_context(state, cfg, nets, env, env_params, buffer_context, key):
    """Context = max_path_length random offline transitions of the task, then one episode."""
    k_draw, k_roll = jax.random.split(key)
    rows = jax.random.randint(k_draw, (cfg.max_path_length,), 0, buffer_context.shape[0])
    z = _infer_single(state, cfg, nets, buffer_context[rows])
    _, _, r, _ = _rollout(env, env_params, nets, state.policy.params, z, k_roll,
                          cfg.first_path_len, cfg.eval_deterministic)
    return r.sum()


def evaluate(state, cfg, nets, env, env_params, train_context, eval_context, key):
    """All three protocols on both splits; `num_evals` repeats, vmapped over tasks.

    `env_params.goal` holds the train-task goals followed by the eval-task goals.
    """
    n_train = train_context.shape[0]
    goals = env_params.goal
    splits = {'train': (0, goals[:n_train], train_context),
              'test': (1, goals[n_train:], eval_context)}
    out = {}
    for name, (split_id, split_goals, ctx) in splits.items():
        k_on, k_rand, k_off = jax.random.split(jax.random.fold_in(key, split_id), 3)
        n_tasks = split_goals.shape[0]

        def per_task(fn, k):
            def one(goal, c, kk):
                p = env_params.replace(goal=goal)
                return jax.vmap(lambda kr: fn(p, c, kr))(jax.random.split(kk, cfg.num_evals))
            return jax.vmap(one)(split_goals, ctx, jax.random.split(k, n_tasks))

        first, second = per_task(
            lambda p, c, kr: eval_two_shots(state, cfg, nets, env, p, kr, False), k_on)
        first_r, second_r = per_task(
            lambda p, c, kr: eval_two_shots(state, cfg, nets, env, p, kr, True), k_rand)
        offline = per_task(
            lambda p, c, kr: eval_offline_context(state, cfg, nets, env, p, c, kr), k_off)
        out[f'first_OnlineReturn_all_{name}_tasks'] = first.mean()
        out[f'second_OnlineReturn_all_{name}_tasks'] = second.mean()
        out[f'first_OnlineReturn_all_{name}_tasks_random'] = first_r.mean()
        out[f'second_OnlineReturn_all_{name}_tasks_random'] = second_r.mean()
        out[f'Average_OfflineReturn_all_{name}_tasks'] = offline.mean()
    return out


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------

def save_params(path, tree):
    from flax import serialization
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(serialization.to_bytes(tree))


def load_params(path, template):
    from flax import serialization
    with open(path, 'rb') as f:
        return serialization.from_bytes(template, f.read())


def representation_from_torch(agent_pth):
    """{'encoder', 'unc'[, 'decoder']} params from a torch `agent.pth` of the pretrain stage."""
    import torch
    from gentle_jax.networks import mlp_params_from_torch
    ck = torch.load(agent_pth, map_location='cpu', weights_only=False)
    out = {'encoder': mlp_params_from_torch(ck['context_encoder'], num_hidden=3),
           'unc': mlp_params_from_torch(ck['uncertainty_mlp'], num_hidden=1)}
    if 'context_decoder' in ck:
        out['decoder'] = mlp_params_from_torch(ck['context_decoder'], num_hidden=3)
    return jax.tree_util.tree_map(jnp.asarray, out)


def policy_nets_from_torch(agent_pth):
    """qf1/qf2/vf/target_vf/c/policy params from a torch `agent.pth` of the policy stage."""
    import torch
    from gentle_jax.networks import mlp_params_from_torch, policy_params_from_torch
    ck = torch.load(agent_pth, map_location='cpu', weights_only=False)
    out = {k: mlp_params_from_torch(ck[k], num_hidden=3) for k in ('qf1', 'qf2', 'vf', 'target_vf', 'c')}
    out['policy'] = policy_params_from_torch(ck['policy'], num_hidden=3)
    return jax.tree_util.tree_map(jnp.asarray, out)
