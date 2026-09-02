"""Parity of certain_jax against the torch implementation, on torch checkpoints.

Runs the real torch code paths (PEARLAgent.infer_posterior, FOCAL_z_loss,
HeteroscedasticLoss, the rlkit networks and TanhNormal) on fixed inputs and
compares with the JAX functions given the converted parameters.

    uv run python -m certain_jax.tests.test_parity \
        --pre logs/point-robot/pre/focal_mix_z0_hvar_pre/seed0/agent.pth \
        --policy logs/point-robot/focal_mix_z0_hvar_weighted/seed0/agent.pth
"""
import argparse

import certain_jax  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F

from gentle_jax.networks import _normal_log_prob

from certain_jax.data import build_dataset, list_checkpoints

from certain_jax.certain import (CertainConfig, Nets, policy_nets_from_torch,
                                 representation_from_torch)
from certain_jax.losses import (encode, focal_loss, heteroscedastic_loss,
                                infer_z, recon_loss, uncertainty)


def torch_nets(cfg, pre_pth, policy_pth):
    from rlkit.torch.networks import FlattenMlp, MlpDecoder, MlpEncoder
    from rlkit.torch.sac.agent import PEARLAgent
    from rlkit.torch.sac.policies import TanhGaussianPolicy

    o, a, L, n = cfg.obs_dim, cfg.action_dim, cfg.latent_dim, cfg.net_size
    enc = MlpEncoder(hidden_sizes=[200] * 3, input_size=cfg.context_dim, output_size=L,
                     output_activation=torch.tanh)
    unc = MlpDecoder(hidden_sizes=[n], input_size=L, output_size=1)
    policy = TanhGaussianPolicy(hidden_sizes=[n] * 3, obs_dim=o + L, latent_dim=L, action_dim=a)
    pre = torch.load(pre_pth, map_location='cpu', weights_only=False)
    enc.load_state_dict(pre['context_encoder'])
    unc.load_state_dict(pre['uncertainty_mlp'])
    agent = PEARLAgent(L, enc, unc, policy, recurrent=False, sparse_rewards=False,
                       use_next_obs_in_context=False, z_strategy='weighted',
                       separate_train=True, pretrain=False)
    nets = {'agent': agent}
    if policy_pth:
        ck = torch.load(policy_pth, map_location='cpu', weights_only=False)
        for k, dim in (('qf1', o + a + L), ('qf2', o + a + L), ('vf', o + L),
                       ('target_vf', o + L), ('c', o + a + L)):
            m = FlattenMlp(hidden_sizes=[n] * 3, input_size=dim, output_size=1)
            m.load_state_dict(ck[k])
            nets[k] = m
        policy.load_state_dict(ck['policy'])
    return nets


def check(name, a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    # relative to the reference scale (Q values are O(1e3) with reward_scale=100)
    err = np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b)))
    status = 'ok ' if err <= tol else 'FAIL'
    print(f'  [{status}] {name:42s} max rel err {err:.2e} (tol {tol:.0e})')
    return err <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pre', required=True)
    ap.add_argument('--policy', default=None)
    ap.add_argument('--data_dir', default='./offline_dataset/point-robot')
    args = ap.parse_args()

    cfg = CertainConfig()
    jnets = Nets(cfg)
    tn = torch_nets(cfg, args.pre, args.policy)
    agent = tn['agent']
    rep = representation_from_torch(args.pre)
    enc_p, unc_p = rep['encoder'], rep['unc']

    train_tasks = list(range(0, 20, 2))
    steps = list_checkpoints(args.data_dir, 0)
    data, _, _ = build_dataset(args.data_dir, train_tasks, [], 50, steps, load_eval=False,
                               obs_dim=2, action_dim=2, normalize_obs=False)
    rng = np.random.RandomState(0)
    rows = rng.randint(0, data.num_transitions, (cfg.meta_batch, cfg.embedding_batch_size))
    context = data.context(False)[np.arange(cfg.meta_batch)[:, None], rows]  # (10, 1024, 5)
    indices = np.array(train_tasks)
    ctx_t = torch.as_tensor(context)
    ok = True

    print('representation:')
    with torch.no_grad():
        agent.infer_posterior(ctx_t)
        z_w_t, z_m_t = agent.z_weighted.numpy(), agent.z_means.numpy()
    z_w, var = infer_z(jnets.encoder, jnets.unc, enc_p, unc_p, jnp.asarray(context), 'weighted')
    z_m, _ = infer_z(jnets.encoder, jnets.unc, enc_p, unc_p, jnp.asarray(context), 'mean')
    ok &= check('z mean', z_m, z_m_t, 1e-5)
    ok &= check('z weighted (softmax(-var) fusion)', z_w, z_w_t, 1e-5)

    class Shim(object):
        pass
    shim = Shim()
    shim.agent, shim.latent_dim, shim.algo_type = agent, cfg.latent_dim, 'FOCAL'
    from rlkit.torch.sac.certain import CERTAINSoftActorCritic as C
    with torch.no_grad():
        focal_t = C.FOCAL_z_loss(shim, indices, ctx_t)
        hloss_t, hvar_t = C.HeteroscedasticLoss(shim, ctx_t, focal_t)
    z = encode(jnets.encoder, enc_p, jnp.asarray(context))
    focal_j = focal_loss(z.mean(axis=1), jnp.asarray(indices))
    var_mean = uncertainty(jnets.unc, unc_p, z).mean()
    hloss_j = heteroscedastic_loss(focal_j, var_mean)
    ok &= check('FOCAL loss', focal_j, focal_t.item(), 1e-5)
    ok &= check('heteroscedastic var (batch mean)', var_mean, hvar_t.item(), 1e-6)
    ok &= check('heteroscedastic loss', hloss_j, hloss_t.item(), 1e-5)

    # UNICORN path: Gaussian reconstruction NLL and the +hete_offset hvar wrap,
    # on a freshly initialized decoder shared between the two frameworks
    from rlkit.torch.networks import MlpDecoder
    from gentle_jax.networks import mlp_params_from_torch
    dec_t = MlpDecoder(hidden_sizes=[200] * 3,
                       input_size=cfg.obs_dim + cfg.latent_dim + cfg.action_dim,
                       output_size=cfg.decoder_out_dim)
    dec_p = jax.tree_util.tree_map(
        jnp.asarray, mlp_params_from_torch(dec_t.state_dict(), num_hidden=3))
    shim.obs_dim, shim.action_dim, shim.context_decoder = cfg.obs_dim, cfg.action_dim, dec_t
    shim.algo_type, shim.hete_offset = 'UNICORN', 10.0
    with torch.no_grad():
        recon_t = C.Recon_loss(shim, ctx_t)
        uni_t = 0.5 * focal_t + recon_t  # point-robot.json UNICORN weights
        uh_t, _ = C.HeteroscedasticLoss(shim, ctx_t, uni_t)
    recon_j = recon_loss(jnets.decoder, dec_p, z, jnp.asarray(context),
                         cfg.obs_dim, cfg.action_dim)
    uh_j = heteroscedastic_loss(0.5 * focal_j + recon_j, var_mean, offset=10.0)
    ok &= check('UNICORN recon loss', recon_j, recon_t.item(), 1e-5)
    ok &= check('UNICORN heteroscedastic loss (+offset)', uh_j, uh_t.item(), 1e-5)

    if args.policy:
        print('policy stage networks:')
        pp = policy_nets_from_torch(args.policy)
        b = 512
        obs = jnp.asarray(data.obs[0, :b])
        act = jnp.asarray(data.actions[0, :b])
        rew = jnp.asarray(data.rewards[0, :b])
        zz = jnp.repeat(z_w[:1], b, axis=0)
        obs_t, act_t, zz_t = map(torch.as_tensor, (np.asarray(obs), np.asarray(act), np.asarray(zz)))
        with torch.no_grad():
            for k in ('qf1', 'qf2', 'c'):
                ok &= check(k, jnets.q(pp[k], obs, act, zz) if k != 'c' else jnets.c_logits(pp[k], obs, act, zz),
                            tn[k](1, 1, obs_t, act_t, zz_t).numpy(), 1e-4)
            for k in ('vf', 'target_vf'):
                ok &= check(k, jnets.v(pp[k], obs, zz), tn[k](1, 1, obs_t, zz_t).numpy(), 1e-4)
            # policy heads, and the tanh-normal log-prob at torch's own sample
            out = agent.policy(1, 1, torch.cat([obs_t, zz_t], -1), reparameterize=True,
                               return_log_prob=True)
            a_t, mean_t, log_std_t, log_pi_t, pre_tanh_t = out[0], out[1], out[2], out[3], out[-1]
        mean_j, log_std_j = jnets.policy.apply({'params': pp['policy']}, jnp.concatenate([obs, zz], -1))
        ok &= check('policy mean', mean_j, mean_t.numpy(), 1e-4)
        ok &= check('policy log_std', log_std_j, log_std_t.numpy(), 1e-4)
        pre = jnp.asarray(pre_tanh_t.numpy())
        lp_j = (_normal_log_prob(pre, mean_j, jnp.exp(log_std_j))
                - jnp.log(1 - jnp.tanh(pre) ** 2 + 1e-6)).sum(-1, keepdims=True)
        ok &= check('tanh-normal log_prob', lp_j, log_pi_t.numpy(), 1e-3)
        # uncertainty penalty on the (obs, action, scaled reward) transition, as in the Q target
        trans = jnp.concatenate([obs, act, rew * cfg.reward_scale], -1)
        pen_j = uncertainty(jnets.unc, unc_p, encode(jnets.encoder, enc_p, trans))
        with torch.no_grad():
            pen_t = F.softplus(agent.uncertainty_mlp(agent.encode_no_mean(torch.as_tensor(np.asarray(trans))[None])))[0]
        ok &= check('Q-target uncertainty penalty sigma^2(s,a,r)', pen_j, pen_t.numpy(), 1e-5)

    print('ALL OK' if ok else 'FAILURES')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
