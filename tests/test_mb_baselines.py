"""Unit tests for standard model-based offline RL baselines (MOPO, MOReL, COMBO, MOBILE)
and cross-agent pretrained Gaussian world-model sharing (`restore_model`)."""
import os
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from agents import agents
from agents.combo import COMBOAgent, get_config as get_combo_config
from agents.mobile import MOBILEAgent, get_config as get_mobile_config
from agents.mopo import MOPOAgent, get_config as get_mopo_config
from agents.morel import MOReLAgent, get_config as get_morel_config
from utils.evaluation import supply_rng
from utils.flax_utils import restore_model, save_agent


def _make_batch(n=16, ob_dim=6, act_dim=3, seed=0):
    rng = np.random.default_rng(seed)
    return {
        'observations': rng.normal(size=(n, ob_dim)).astype(np.float32),
        'actions': rng.uniform(-1.0, 1.0, size=(n, act_dim)).astype(np.float32),
        'next_observations': rng.normal(size=(n, ob_dim)).astype(np.float32),
        'rewards': rng.choice([-1.0, 0.0], size=(n,), p=[0.9, 0.1]).astype(np.float32),
        'masks': rng.choice([1.0, 0.0], size=(n,), p=[0.9, 0.1]).astype(np.float32),
    }


def _small_config(cfg):
    cfg.actor_hidden_dims = (32, 32)
    cfg.value_hidden_dims = (32, 32)
    cfg.dynamics_hidden_dims = (32, 32)
    cfg.num_dynamics = 4
    cfg.num_elites = 3
    cfg.batch_size = 16
    cfg.rollout_steps = 3
    cfg.model_holdout_size = 16
    cfg.model_train_steps = 2
    return cfg


def test_registry_and_single_task_lifecycle():
    ex = _make_batch(2)
    real_b = _make_batch(16, seed=1)
    holdout_b = _make_batch(16, seed=2)
    specs = [
        ('mopo', MOPOAgent, get_mopo_config),
        ('morel', MOReLAgent, get_morel_config),
        ('combo', COMBOAgent, get_combo_config),
        ('mobile', MOBILEAgent, get_mobile_config),
    ]
    for name, cls, cfg_fn in specs:
        assert agents[name] is cls
        cfg = _small_config(cfg_fn())
        agent = cls.create(0, ex, cfg)

        # Model update & elite selection
        agent, m_info = agent.update_model(real_b)
        assert np.isfinite(float(m_info['dynamics/dynamics_loss']))
        agent, h_info = agent.select_elites(holdout_b)
        assert agent.elites.shape == (cfg.num_elites,)
        assert np.isfinite(float(h_info['holdout/elite_mse']))

        # Rollout (both single-chunk and multi-chunk with non-divisible remainder)
        fake_b = agent.rollout(_make_batch(8, seed=3), jax.random.PRNGKey(42))
        assert fake_b['observations'].shape == (8 * cfg.rollout_steps, 6)
        assert fake_b['rewards'].shape == (8 * cfg.rollout_steps,)
        assert fake_b['masks'].shape == (8 * cfg.rollout_steps,)
        agent_chunked = agent.replace(config=agent.config.copy({'rollout_chunk': 5}))
        fake_c = agent_chunked.rollout(_make_batch(13, seed=30), jax.random.PRNGKey(43))
        assert fake_c['observations'].shape == (13 * cfg.rollout_steps, 6)
        assert np.all(np.isfinite(np.asarray(fake_c['observations'])))

        # Policy + critic update using batch_sizes
        real_bs, fake_bs, data_bs = agent.batch_sizes(cfg)
        assert real_bs + fake_bs == cfg.batch_size
        rb = _make_batch(data_bs, seed=4)
        fb = {k: v[:fake_bs] for k, v in fake_b.items() if k != 'rollout_valid'}
        agent, u_info = agent.update(rb, fb)
        assert np.isfinite(float(u_info['critic/critic_loss']))
        assert np.isfinite(float(u_info['actor/actor_loss']))
        # Verify validation total_loss call signature expected by main_mbpo.py (rng=None default)
        v_loss, v_info = agent.total_loss(rb, fb, grad_params=None)
        assert np.isfinite(float(v_loss)) and np.isfinite(float(v_info['critic/critic_loss']))

        # Action sampling (test & train modes, plus evaluate()-style supply_rng unpacking on 1D obs)
        act_test, act_info = agent.sample_actions(ex['observations'], mode='test')
        act_train, logp = agent.sample_actions(ex['observations'], seed=jax.random.PRNGKey(7), mode='train')
        assert act_test.shape == (2, 3) and isinstance(act_info, dict)
        assert act_train.shape == (2, 3) and logp.shape == (2,)
        assert np.all(np.isfinite(np.asarray(act_test)))
        actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(9))
        a1d, info1d = actor_fn(observations=ex['observations'][0], goals=None, temperature=0.0)
        assert a1d.shape == (3,) and isinstance(info1d, dict) and np.all(np.isfinite(np.asarray(a1d)))
    print('PASS: test_registry_and_single_task_lifecycle')


def test_cross_agent_restore_model_only():
    ex = _make_batch(2)
    real_b = _make_batch(16, seed=10)
    holdout_b = _make_batch(16, seed=11)

    # Pretrain a shared Gaussian ensemble once via MOPOAgent and save epoch 0
    src_cfg = _small_config(get_mopo_config())
    src = MOPOAgent.create(0, ex, src_cfg)
    for _ in range(3):
        src, _ = src.update_model(real_b)
    src, _ = src.select_elites(holdout_b)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_agent(src, tmpdir, 0)
        for cls, cfg_fn in [
            (MOPOAgent, get_mopo_config),
            (MOReLAgent, get_morel_config),
            (COMBOAgent, get_combo_config),
            (MOBILEAgent, get_mobile_config),
        ]:
            cfg = _small_config(cfg_fn())
            dst = cls.create(99, ex, cfg)
            orig_actor_leaf = jax.tree_util.tree_leaves(dst.network.params)[0].copy()

            dst = restore_model(dst, tmpdir, 0)
            # Model params and elites must match source exactly
            for a, b in zip(
                jax.tree_util.tree_leaves(src.model.params),
                jax.tree_util.tree_leaves(dst.model.params),
            ):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)
            np.testing.assert_array_equal(np.asarray(src.elites), np.asarray(dst.elites))
            assert int(dst.model.step) == int(src.model.step)

            # Policy/critic network must remain freshly initialized (untouched)
            new_actor_leaf = jax.tree_util.tree_leaves(dst.network.params)[0]
            np.testing.assert_array_equal(np.asarray(orig_actor_leaf), np.asarray(new_actor_leaf))

            # MOReL USAD threshold recalibration works cleanly after model-only restore
            if isinstance(dst, MOReLAgent):
                dst, _ = dst.select_elites(holdout_b)
                assert float(dst.usad_thresh) > 0.0
    print('PASS: test_cross_agent_restore_model_only')


def test_morel_usad_halt_truncation():
    ex = _make_batch(2)
    cfg = _small_config(get_morel_config())
    cfg.auto_calibrate_thresh = False
    cfg.morel_thresh = 0.0  # Force immediate HALT at step 0 for all trajectories
    cfg.halt_penalty_auto = False
    cfg.halt_penalty = -7.5
    cfg.rollout_steps = 3
    agent = MOReLAgent.create(0, ex, cfg)

    # Also verify auto-scaled halt penalty for negative-reward MDPs (<= -1/(1-gamma))
    cfg_auto = _small_config(get_morel_config())
    cfg_auto.discount = 0.99
    cfg_auto.halt_penalty_auto = True
    cfg_auto.halt_penalty_mult = 1.5
    agent_auto = MOReLAgent.create(0, ex, cfg_auto)
    assert abs(agent_auto.effective_halt_penalty() - (-150.0)) < 1e-3

    fb = agent.rollout(_make_batch(5, seed=20), jax.random.PRNGKey(0))
    # Reshape back to (H, B)
    rewards = np.asarray(fb['rewards']).reshape(3, 5)
    masks = np.asarray(fb['masks']).reshape(3, 5)
    valid = np.asarray(fb['rollout_valid']).reshape(3, 5)

    # Step 0 enters absorbing HALT: reward == halt_penalty, mask == 0, valid == 1
    np.testing.assert_allclose(rewards[0], -7.5)
    np.testing.assert_allclose(masks[0], 0.0)
    np.testing.assert_allclose(valid[0], 1.0)
    # Steps 1..H-1 are truncated: rollout_valid == 0
    np.testing.assert_allclose(valid[1:], 0.0)
    print('PASS: test_morel_usad_halt_truncation')


def test_mopo_and_mobile_penalty_scaling():
    ex = _make_batch(2)
    rb = _make_batch(8, seed=30)
    fb = _make_batch(8, seed=31)

    for cls, cfg_fn, needs_rng in [
        (MOPOAgent, get_mopo_config, False),
        (MOBILEAgent, get_mobile_config, True),
    ]:
        cfg0 = _small_config(cfg_fn())
        cfg0.beta = 0.0
        a0 = cls.create(0, ex, cfg0)

        cfg5 = _small_config(cfg_fn())
        cfg5.beta = 5.0
        a5 = a0.replace(config=a0.config.copy({'beta': 5.0}))

        if needs_rng:
            _, info0 = a0.preprocess(rb, fb, jax.random.PRNGKey(1))
            _, info5 = a5.preprocess(rb, fb, jax.random.PRNGKey(1))
        else:
            _, info0 = a0.preprocess(rb, fb)
            _, info5 = a5.preprocess(rb, fb)

        assert float(info0['penalty_mean']) > 0.0
        expected_drop = 5.0 * float(info0['penalty_mean'])
        actual_drop = float(info0['penalized_reward_mean']) - float(info5['penalized_reward_mean'])
        np.testing.assert_allclose(actual_drop, expected_drop, rtol=1e-4, atol=1e-5)
    print('PASS: test_mopo_and_mobile_penalty_scaling')


if __name__ == '__main__':
    test_registry_and_single_task_lifecycle()
    test_cross_agent_restore_model_only()
    test_morel_usad_halt_truncation()
    test_mopo_and_mobile_penalty_scaling()
    print('ALL MB BASELINE TESTS PASSED!')
