"""Representation losses and task inference of CERTAIN.

Ports of rlkit.torch.sac.certain.CERTAINSoftActorCritic.FOCAL_z_loss /
Recon_loss / HeteroscedasticLoss and rlkit.torch.sac.agent.PEARLAgent.infer_posterior.
Shapes follow torch: a context batch is (num_tasks, num_transitions, dim) and
the encoder emits one latent per transition.
"""
import jax
import jax.numpy as jnp

FOCAL_EPS = 1e-3
RECON_EPS = 1e-8
HVAR_LOSS_FLOOR = 1e-4


def encode(encoder, params, context):
    """Per-transition latents, (..., latent_dim); torch's encode_no_mean."""
    return encoder.apply({'params': params}, context)


def uncertainty(unc, params, z):
    """Heteroscedastic variance sigma^2 = softplus(h(z)), (..., 1)."""
    return jax.nn.softplus(unc.apply({'params': params}, z))


def focal_loss(z_task, indices, eps=FOCAL_EPS):
    """FOCAL distance-metric loss over the task-mean latents (num_tasks, latent_dim).

    Pairs i < j with the same task id attract (sqrt of the mean squared
    distance), different tasks repel (inverse of it). With tasks drawn without
    replacement every pair is negative and the positive term is 0/eps = 0.
    """
    n = z_task.shape[0]
    d2 = jnp.mean((z_task[:, None, :] - z_task[None, :, :]) ** 2, axis=-1)
    upper = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    same = indices[:, None] == indices[None, :]
    pos_mask = upper & same
    neg_mask = upper & ~same
    pos = jnp.where(pos_mask, jnp.sqrt(d2 + eps), 0.0).sum()
    neg = jnp.where(neg_mask, 1.0 / (d2 + eps * 100), 0.0).sum()
    pos_cnt = pos_mask.sum()
    neg_cnt = neg_mask.sum()
    return pos / (pos_cnt + eps) + neg / (neg_cnt + eps)


def recon_loss(decoder, dec_params, z, context, obs_dim, action_dim, eps=RECON_EPS):
    """Gaussian NLL of the context targets (r or (r, s')) given (s, z, a);
    torch's Recon_loss of the UNICORN/RECON path.

    Faithful to torch: each transition is decoded from its OWN per-transition
    latent z_t (the `.expand(mb, b, -1)` there is a no-op on the already
    (mb, b, d) latents), not from a task-level aggregate.
    """
    target = context[..., obs_dim + action_dim:]
    s_z_a = jnp.concatenate([context[..., :obs_dim], z,
                             context[..., obs_dim:obs_dim + action_dim]], axis=-1)
    param = decoder.apply({'params': dec_params}, s_z_a)
    half = param.shape[-1] // 2
    mean = param[..., :half]
    var = jax.nn.softplus(param[..., half:])
    log_prob = -(target - mean) ** 2 / (var + eps) - jnp.log(jnp.sqrt(var) + eps)
    return -jnp.mean(log_prob)


def heteroscedastic_loss(total_loss, var_mean, offset=0.0):
    """Gaussian heteroscedastic NLL wrapping the representation loss.

    L / (2 sigma^2) + log sigma with a scalar sigma^2 (the batch mean of the
    per-transition variances). torch's `max(1e-4, loss)` cuts the encoder
    gradient when the wrapped loss is already below the floor. `offset` is
    torch's hete_offset, applied on the UNICORN/RECON path where the wrapped
    loss is a NLL and can be negative.
    """
    loss = jnp.maximum(total_loss + offset, HVAR_LOSS_FLOOR)
    return loss / (2.0 * var_mean) + jnp.log(jnp.sqrt(var_mean))


def infer_z(encoder, unc, enc_params, unc_params, context, strategy):
    """Task latent from a context batch (num_tasks, n, dim) -> (num_tasks, latent_dim).

    'mean' averages the per-transition latents; 'weighted' is CERTAIN's fusion,
    softmax(-sigma^2) over the context; 'min' keeps the least uncertain one.
    Also returns the per-transition variances (num_tasks, n, 1).
    """
    z = encode(encoder, enc_params, context)
    var = jax.lax.stop_gradient(uncertainty(unc, unc_params, z))
    if strategy == 'mean':
        z_task = z.mean(axis=1)
    elif strategy == 'weighted':
        w = jax.nn.softmax(-var, axis=1)
        z_task = (w * z).sum(axis=1)
    elif strategy == 'min':
        idx = jnp.argmin(var[..., 0], axis=1)
        z_task = jnp.take_along_axis(z, idx[:, None, None], axis=1)[:, 0]
    else:
        raise ValueError(f'unknown z_strategy {strategy}')
    return z_task, var
