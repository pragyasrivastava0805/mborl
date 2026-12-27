"""Unit tests for clean forward/reverse trajectory-weighted Model-Based IQL (`agents/mb_iql.py`)."""

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from agents.iql import IQLAgent, get_config as get_iql_config
from agents.mb_iql import (
    MBIQLAgent,
    compute_sampling_logits,
    compute_trajectory_weight,
    get_config as get_mb_iql_config,
)


def _make_batch(n=16, ob_dim=6, act_dim=2, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, ob_dim)).astype(np.float32)
    act = np.clip(rng.normal(size=(n, act_dim)), -1.0, 1.0).astype(np.float32)
    next_obs = obs + 0.1 * rng.normal(size=(n, ob_dim)).astype(np.float32)
    rew = -np.ones((n,), dtype=np.float32)
    mask = np.ones((n,), dtype=np.float32)
    return dict(
        observations=obs,
        actions=act,
        next_observations=next_obs,
        rewards=rew,
        masks=mask,
    )


def test_compute_trajectory_weight_analytic():
    """Verify exact U^pi(eta) formula for both non-terminal and mid-trajectory terminal cases."""
    gamma = 0.9
    B, K, H, D = 2, 3, 4, 2
    s0 = jnp.zeros((B, K, D))
    sH = jnp.ones((B, K, D)) * 5.0
    # Linear V(s) = s[..., 0] so V(s0) = 0, V(sH) = 5.0.
    v_fn = lambda s: s[..., 0]

    rewards = jnp.array([-1.0, -2.0, -0.5, 0.0])[:, None, None] * jnp.ones((H, B, K))
    # Case 1: all masks = 1.
    masks = jnp.ones((H, B, K))
    u_pi, valid = compute_trajectory_weight(s0, sH, rewards, masks, v_fn, gamma)
    expected = -1.0 + gamma * (-2.0) + (gamma**2) * (-0.5) + (gamma**3) * 0.0 + (gamma**4) * 5.0 - 0.0
    np.testing.assert_allclose(np.asarray(u_pi), expected, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(valid), np.ones((H, B, K)))

    # Case 2: terminate at t=1 (masks[1] = 0) -> steps 2, 3 and V(sH) must be zeroed.
    masks_term = masks.at[1].set(0.0)
    u_term, valid_term = compute_trajectory_weight(s0, sH, rewards, masks_term, v_fn, gamma)
    expected_term = -1.0 + gamma * (-2.0) - 0.0
    np.testing.assert_allclose(np.asarray(u_term), expected_term, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(valid_term[:, 0, 0]), np.array([1.0, 1.0, 0.0, 0.0]))
    print('PASS: test_compute_trajectory_weight_analytic')


def test_iql_exact_parity():
    """With fake_batch=None, MBIQLAgent must match canonical IQLAgent losses and updates exactly."""
    batch = _make_batch(n=16)
    ex = _make_batch(n=1)

    iql_cfg = get_iql_config()
    iql_cfg['actor_hidden_dims'] = (32, 32)
    iql_cfg['value_hidden_dims'] = (32, 32)
    iql_agent = IQLAgent.create(0, ex, iql_cfg)

    mb_cfg = get_mb_iql_config()
    mb_cfg['actor_hidden_dims'] = (32, 32)
    mb_cfg['value_hidden_dims'] = (32, 32)
    mb_cfg['dynamics_hidden_dims'] = (32,)
    mb_cfg['rcfm_hidden_dims'] = (32,)
    mb_cfg['delta_mean'] = tuple(0.0 for _ in range(6))
    mb_cfg['delta_std'] = tuple(1.0 for _ in range(6))
    mb_agent = MBIQLAgent.create(0, ex, mb_cfg)

    loss_iql, info_iql = iql_agent.total_loss(batch, grad_params=None, rng=jax.random.PRNGKey(7))
    loss_mb, info_mb = mb_agent.total_loss(batch, None, grad_params=None, rng=jax.random.PRNGKey(7))
    np.testing.assert_allclose(float(loss_mb), float(loss_iql), atol=1e-5)
    for k in info_iql:
        np.testing.assert_allclose(float(info_mb[k]), float(info_iql[k]), atol=1e-5)
    print('PASS: test_iql_exact_parity')


def test_forward_and_reverse_end_to_end():
    """Test forward & reverse RCFM/Gaussian, flow/Gaussian behavior, H=1 and H=5, and batch_sizes."""
    batch = _make_batch(n=12, ob_dim=6, act_dim=2, seed=1)
    ex = _make_batch(n=1, ob_dim=6, act_dim=2, seed=1)

    combos = [
        ('forward', 'rcfm', 'flow', 5, 0.5),
        ('reverse', 'rcfm', 'flow', 5, 0.25),
        ('forward', 'gaussian', 'gaussian', 1, 0.5),
        ('reverse', 'gaussian', 'gaussian', 3, 1.0),
    ]
    for direction, dyn_type, beh_type, H, f in combos:
        cfg = get_mb_iql_config()
        cfg['direction'] = direction
        cfg['dynamics_type'] = dyn_type
        cfg['behavior_type'] = beh_type
        cfg['rollout_steps'] = H
        cfg['model_data_fraction'] = f
        cfg['num_candidates'] = 4
        cfg['num_dynamics'] = 3
        cfg['num_elites'] = 2
        cfg['actor_hidden_dims'] = (32,)
        cfg['value_hidden_dims'] = (32,)
        cfg['dynamics_hidden_dims'] = (32,)
        cfg['rcfm_hidden_dims'] = (32,)
        cfg['dynamics_flow_steps'] = 2
        cfg['behavior_flow_steps'] = 2
        cfg['rollout_chunk'] = 8
        cfg['batch_size'] = 12
        cfg['model_normalize_obs'] = True
        cfg['obs_mean'] = tuple(0.5 for _ in range(6))
        cfg['obs_std'] = tuple(2.0 for _ in range(6))
        cfg['model_lr_schedule'] = 'cosine'
        cfg['model_ema_decay'] = 0.99
        cfg['model_train_steps'] = 100
        cfg['delta_mean'] = tuple(0.0 for _ in range(6))
        cfg['delta_std'] = tuple(1.0 for _ in range(6))

        n_real, n_model, n_data = MBIQLAgent.batch_sizes(cfg)
        assert n_real + n_model == 12 and n_model == int(round(f * 12)) and n_data > 0

        agent = MBIQLAgent.create(42, ex, cfg)
        agent, m_info = agent.update_model(batch)
        assert np.isfinite(float(m_info['dynamics/loss']))
        assert not hasattr(agent, 'distill_step')
        agent, h_info = agent.select_elites(batch)
        assert agent.elites.shape == (2,)
        # Verify open-loop multi-step validation NRMSE helper runs cleanly.
        obs_seq = np.stack([batch['observations']] * 6, axis=0)
        act_seq = np.stack([batch['actions']] * 5, axis=0)
        ol = agent.eval_open_loop_nrmse(obs_seq, act_seq, np.ones(6, dtype=np.float32), jax.random.PRNGKey(3), horizon=5)
        assert np.isfinite(float(ol['val/nrmse_h1'])) and np.isfinite(float(ol['val/nrmse_h5']))

        fake = agent.rollout(batch, jax.random.PRNGKey(99))
        B = len(batch['observations'])
        assert fake['observations'].shape == (H * B, 6)
        assert fake['actions'].shape == (H * B, 2)
        assert fake['next_observations'].shape == (H * B, 6)
        assert np.all(np.isfinite(fake['observations']))
        assert np.all(np.isfinite(fake['next_observations']))

        # Verify exact uniform anchor placement across chunks (contiguous (B, H) layout)!
        if direction == 'forward':
            np.testing.assert_allclose(fake['observations'][0::H], batch['observations'], atol=1e-6)
        else:
            np.testing.assert_allclose(fake['next_observations'][H - 1 :: H], batch['next_observations'], atol=1e-6)

        # Mixed real + fake IQL update and action sampling.
        real_sub = {k: v[:max(1, n_real)] for k, v in batch.items()}
        fake_sub = {k: v[:max(1, n_model)] for k, v in fake.items() if k in batch}
        agent, u_info = agent.update(real_sub, fake_sub)
        assert np.isfinite(float(u_info['critic/critic_loss']))
        assert np.isfinite(float(u_info['value/value_loss']))
        assert np.isfinite(float(u_info['actor/actor_loss']))
        acts, _ = agent.sample_actions(batch['observations'], seed=jax.random.PRNGKey(1))
        assert acts.shape == (B, 2) and np.all(np.abs(acts) <= 1.0 + 1e-6)
        print(f'PASS: {direction} | {dyn_type} | {beh_type} | H={H} | f={f}')


def test_awr_weight_clipping():
    """Verify AWR-style weight clipping caps extreme outliers exactly as min(exp(U/beta), W_max)."""
    u = jnp.array([[50.0, 5.0, 0.0], [-1.0, -3.0, -10.0]])
    # Row 0: both 50.0 and 5.0 exceed log(100)=4.605 -> weights [100, 100, 1] -> p = [100/201, 100/201, 1/201].
    # Row 1: all < 0 -> no clipping -> exact softmax([-1, -3, -10]).
    p_clip = jax.nn.softmax(compute_sampling_logits(u, beta=1.0, clip_max=100.0), axis=-1)
    expected_0 = np.array([100.0, 100.0, 1.0]) / 201.0
    expected_1 = np.exp(np.array([-1.0, -3.0, -10.0]))
    expected_1 /= expected_1.sum()
    np.testing.assert_allclose(np.asarray(p_clip[0]), expected_0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(p_clip[1]), expected_1, atol=1e-5)
    print('PASS: test_awr_weight_clipping')


if __name__ == '__main__':
    test_compute_trajectory_weight_analytic()
    test_awr_weight_clipping()
    test_iql_exact_parity()
    test_forward_and_reverse_end_to_end()
    print('ALL MB_IQL TESTS PASSED!')
