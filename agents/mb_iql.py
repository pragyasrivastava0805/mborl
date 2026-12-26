"""Clean Model-Based IQL with Forward and Reverse Trajectory-Weighted Rollouts.

Built directly on top of canonical OGBench `IQLAgent` (`agents/iql.py`) so Base IQL vs.
Model-Based IQL share 100% identical critic, value, and actor architectures and updates.

World model (symmetric forward and reverse, pure flow matching without distillation):
  - Dynamics: Residual conditional flow-matching ensemble (`ResidualFlowEnsemble`) on
    standardized state deltas, integrated with Euler ODE steps (`dynamics_flow_steps=10`).
  - Rollout policy: Conditional flow-matching behavior policy (`ActorVectorField`),
    integrated with Euler ODE steps (`behavior_flow_steps=10`).
  - Reward and terminal mask heads: MLP heads trained in forward transition orientation.

Rollout procedure:
  - Forward (`direction='forward'`):
      1. Sample start states s_0 uniformly from the offline dataset D.
      2. Roll out K candidate H-step trajectories eta^(k) = (s_0, a_0, r_0, ..., s_H)
         using the forward flow dynamics model and forward flow rollout policy.
      3. Score each candidate trajectory with the exact trajectory advantage:
           U^pi(eta) = sum_{t=0}^{H-1} gamma^t (prod_{j<t} m_j) r_t
                       + gamma^H (prod_{j<H} m_j) V^pi(s_H) - V^pi(s_0).
      4. Sample one trajectory per start state with probability softmax(U^pi(eta) / tau)
         and add its valid transitions to the model buffer.
  - Reverse (`direction='reverse'`):
      Identical, except end states s_H are sampled uniformly from D and K candidate
      H-step trajectories are rolled backward from s_H using the reverse flow dynamics
      model and reverse flow rollout policy, ordered chronologically (s_0, ..., s_H),
      scored with the exact same U^pi(eta), and resampled with softmax(U^pi(eta) / tau).

Training batches mix fraction `f = model_data_fraction` synthetic transitions with
fraction `1 - f` real transitions inside canonical IQL updates.
"""

import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax

from agents.iql import IQLAgent
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import (
    ActorVectorField,
    Dynamics,
    GCActor,
    GCValue,
    ResidualFlowEnsemble,
    rcfm_euler_z,
    rcfm_flow_loss,
    sinusoidal_time_emb,
)


def build_model_tx(config, rcfm_keys=()):
    """Optimizer for model pretraining: clipped Adam for RCFM flow dynamics, Adam(model_lr) for heads."""
    if config.get('dynamics_type', 'gaussian') != 'rcfm':
        return optax.adam(learning_rate=config['model_lr'])
    transforms = {
        'rcfm': optax.chain(
            optax.clip_by_global_norm(config['rcfm_grad_clip']),
            optax.adam(learning_rate=config['rcfm_lr']),
        ),
        'head': optax.adam(learning_rate=config['model_lr']),
    }

    def label_fn(params):
        return {
            k: jax.tree_util.tree_map(lambda _: 'rcfm' if k in rcfm_keys else 'head', v)
            for k, v in params.items()
        }

    return optax.multi_transform(transforms, label_fn)


def _sample_behavior_action(model, obs, goals, config, rng):
    """Sample a clipped action from the learned (forward or reverse) rollout policy."""
    if config['behavior_type'] == 'flow':
        n_steps = int(config['behavior_flow_steps'])
        half_dim = int(config['behavior_time_half_dim'])
        a = jax.random.normal(rng, obs.shape[:-1] + (int(config['action_dim']),))
        dt = 1.0 / n_steps

        def euler_step(cur_a, step_idx):
            t = jnp.full(cur_a.shape[:-1] + (1,), step_idx * dt, dtype=jnp.float32)
            t_emb = sinusoidal_time_emb(t, half_dim)
            vel = model.select('behavior_actor')(obs, goals=goals, actions=cur_a, times=t_emb)
            return cur_a + dt * vel, None

        a, _ = jax.lax.scan(euler_step, a, jnp.arange(n_steps, dtype=jnp.float32))
        return jnp.clip(a, -1.0, 1.0)

    dist = model.select('behavior_actor')(obs, goals=goals)
    return jnp.clip(dist.sample(seed=rng), -1.0, 1.0)


def _sample_all_dynamics(model, s_in, actions, config, rng):
    """Sample predicted target states from all ensemble members; shape (E, *batch, D)."""
    if config['dynamics_type'] == 'rcfm':
        sign = 1.0 if config['direction'] == 'forward' else -1.0
        dm = sign * jnp.asarray(config['delta_mean'], dtype=jnp.float32)
        ds = jnp.asarray(config['delta_std'], dtype=jnp.float32)
        x0 = jax.random.normal(rng, (config['num_dynamics'],) + s_in.shape)
        z = rcfm_euler_z(model.select('dynamics'), s_in, actions, x0, int(config['dynamics_flow_steps']))
        return s_in[None] + dm + ds * z
    return model.select('dynamics')(s_in, actions).sample(seed=rng)


def _sample_next_state(model, elites, s_in, actions, config, rng):
    """Sample one predicted state per element from a uniformly chosen elite dynamics member."""
    dyn_rng, elite_rng = jax.random.split(rng)
    all_preds = _sample_all_dynamics(model, s_in, actions, config, dyn_rng)  # (E, *batch, D)
    chosen = elites[jax.random.randint(elite_rng, s_in.shape[:-1], 0, elites.shape[0])]
    return jnp.take_along_axis(all_preds, chosen[None, ..., None], axis=0)[0]


def _predict_reward_and_mask(model, obs, goals, actions, config):
    """Predict scalar reward and binary continuation mask in forward transition orientation."""
    reward = model.select('reward')(obs, goals, actions)
    if config['clip_model_reward']:
        reward = jnp.clip(reward, -1.0, 0.0) if config['gc_negative'] else jnp.clip(reward, 0.0, 1.0)
    succ_logit = model.select('success')(obs, goals, actions)
    mask = (jax.nn.sigmoid(succ_logit) < 0.5).astype(jnp.float32)
    return reward, mask


def compute_sampling_logits(u_pi, beta, clip_max=0.0):
    """Return numerically stable log-probabilities for p_k \propto exp(U^pi / beta) with optional AWR clipping."""
    logits = u_pi / float(beta)
    if clip_max is not None and float(clip_max) > 0.0:
        # AWR-style clipping: p_k \propto min(exp(U^pi / beta), clip_max)
        logits = jnp.minimum(logits, jnp.log(float(clip_max)))
    return logits - jnp.max(logits, axis=-1, keepdims=True)


def compute_trajectory_weight(s0, sH, rewards, masks, v_fn, discount):
    """Compute exact trajectory advantage U^pi(eta) for chronological trajectories.

    Args:
        s0: Initial states of shape (B, K, D).
        sH: Terminal states of shape (B, K, D).
        rewards: Chronological rewards of shape (H, B, K).
        masks: Chronological continuation masks of shape (H, B, K).
        v_fn: Callable mapping states (..., D) -> V^pi(s) of shape (...).
        discount: Scalar discount factor gamma.

    Returns:
        weights: Trajectory weights U^pi(eta) of shape (B, K).
        valid: Per-step validity mask (1 up to first terminal step) of shape (H, B, K).
    """
    H = rewards.shape[0]
    ones = jnp.ones((1,) + masks.shape[1:], dtype=jnp.float32)
    alive_before = jnp.concatenate([ones, jnp.cumprod(masks[:-1], axis=0)], axis=0)  # (H, B, K)
    alive_after_H = alive_before[-1] * masks[-1]  # (B, K)

    gammas = (discount ** jnp.arange(H, dtype=jnp.float32))[:, None, None]  # (H, 1, 1)
    traj_return = jnp.sum(gammas * alive_before * rewards, axis=0) + (discount**H) * alive_after_H * v_fn(sH)
    u_pi = traj_return - v_fn(s0)
    return u_pi, alive_before


class MBIQLAgent(IQLAgent):
    """Canonical IQL paired with symmetric forward or reverse trajectory-weighted flow rollouts."""

    model: Any = None
    elites: Any = None

    @staticmethod
    def batch_sizes(config):
        """Split batch_size into (n_real, n_model) using model_data_fraction f (or 1 - real_ratio)."""
        if config.get('real_ratio', None) is not None:
            f = 1.0 - float(config['real_ratio'])
        else:
            f = float(config['model_data_fraction'])
        if not (0.0 <= f <= 1.0):
            raise ValueError(f'model_data_fraction must be in [0, 1], got {f}')
        n_model = int(round(f * config['batch_size']))
        n_real = config['batch_size'] - n_model
        return n_real, n_model, n_real if n_real > 0 else config['batch_size']

    @staticmethod
    def _merge_batches(real_batch, fake_batch):
        if fake_batch is None:
            return real_batch
        if real_batch is None:
            return fake_batch
        shared_keys = [k for k in fake_batch if k in real_batch]
        return {k: jnp.concatenate([real_batch[k], fake_batch[k]], axis=0) for k in shared_keys}

    # --- World model training (pure flow matching, symmetric forward or reverse) ---

    def _model_io(self, batch):
        """Return (s_in, s_tgt) according to direction ('forward' vs 'reverse')."""
        if self.config['direction'] == 'forward':
            return batch['observations'], batch['next_observations']
        return batch['next_observations'], batch['observations']

    def model_loss(self, batch, grad_params, rng):
        s_in, s_tgt = self._model_io(batch)
        actions = batch['actions']
        goals = batch.get('value_goals', None)
        dyn_rng, act_rng = jax.random.split(rng)

        if self.config['dynamics_type'] == 'rcfm':
            sign = 1.0 if self.config['direction'] == 'forward' else -1.0
            dm = sign * jnp.asarray(self.config['delta_mean'], dtype=jnp.float32)
            ds = jnp.asarray(self.config['delta_std'], dtype=jnp.float32)
            dyn_loss = rcfm_flow_loss(
                self.model.select('dynamics'),
                s_in,
                actions,
                s_tgt,
                dm,
                ds,
                self.config['num_dynamics'],
                dyn_rng,
                params=grad_params,
            )
            dyn_mse = dyn_loss
        else:
            dist = self.model.select('dynamics')(s_in, actions, params=grad_params)
            dyn_loss = -dist.log_prob(s_tgt[None]).mean()
            dyn_mse = jnp.square(dist.mean() - s_tgt[None]).mean()

        if self.config['behavior_type'] == 'flow':
            ax_rng, at_rng = jax.random.split(act_rng)
            a_tgt = jnp.clip(actions, -1.0, 1.0)
            a0 = jax.random.normal(ax_rng, a_tgt.shape)
            t = jax.random.uniform(at_rng, a_tgt.shape[:-1] + (1,))
            a_t = (1.0 - t) * a0 + t * a_tgt
            t_emb = sinusoidal_time_emb(t, int(self.config['behavior_time_half_dim']))
            vel_pred = self.model.select('behavior_actor')(
                s_in, goals=goals, actions=a_t, times=t_emb, params=grad_params
            )
            beh_loss = jnp.mean((vel_pred - (a_tgt - a0)) ** 2)
        else:
            beh_dist = self.model.select('behavior_actor')(s_in, goals=goals, params=grad_params)
            beh_loss = -beh_dist.log_prob(jnp.clip(actions, -1.0 + 1e-5, 1.0 - 1e-5)).mean()

        succ_logit = self.model.select('success')(batch['observations'], goals, actions, params=grad_params)
        succ_tgt = 1.0 - batch['masks']
        succ_loss = -(
            jax.nn.log_sigmoid(succ_logit) * succ_tgt + jax.nn.log_sigmoid(-succ_logit) * (1.0 - succ_tgt)
        ).mean()

        rew_pred = self.model.select('reward')(batch['observations'], goals, actions, params=grad_params)
        rew_loss = jnp.square(rew_pred - batch['rewards']).mean()

        loss = dyn_loss + beh_loss + succ_loss + rew_loss
        return loss, {
            'dynamics/loss': dyn_loss,
            'dynamics/mse': dyn_mse,
            'behavior/loss': beh_loss,
            'success/loss': succ_loss,
            'reward/loss': rew_loss,
        }

    @jax.jit
    def update_model(self, batch):
        new_rng, rng = jax.random.split(self.rng)
        new_model, info = self.model.apply_loss_fn(
            loss_fn=lambda gp: self.model_loss(batch, gp, rng)
        )
        return self.replace(model=new_model, rng=new_rng), info

    @jax.jit
    def select_elites(self, batch):
        s_in, s_tgt = self._model_io(batch)
        new_rng, rng = jax.random.split(self.rng)
        if self.config['dynamics_type'] == 'rcfm':
            keys = jax.random.split(rng, 16)
            samples = jax.vmap(
                lambda k: _sample_all_dynamics(self.model, s_in, batch['actions'], self.config, k)
            )(keys)
            mean_pred = samples.mean(axis=0)
            mse = jnp.square(mean_pred - s_tgt[None]).mean(axis=(1, 2))
        else:
            dist = self.model.select('dynamics')(s_in, batch['actions'])
            mse = jnp.square(dist.mean() - s_tgt[None]).mean(axis=(1, 2))
        elites = jnp.argsort(mse)[: self.config['num_elites']]
        info = {
            'holdout/mse_all': mse.mean(),
            'holdout/elite_mse': mse[elites].mean(),
        }
        return self.replace(elites=elites, rng=new_rng), info

    # --- Trajectory-weighted forward & reverse rollouts ---

    @partial(jax.jit, static_argnames=())
    def _rollout_chunk(self, anchor_ob, value_goals, actor_goals, rng):
        """Generate K candidate H-step trajectories per uniform anchor and resample via U^pi(eta)."""
        B, D = anchor_ob.shape
        K = int(self.config['num_candidates'])
        H = int(self.config['rollout_steps'])
        is_forward = self.config['direction'] == 'forward'

        anchor = jnp.broadcast_to(anchor_ob[:, None, :], (B, K, D))
        v_goals = None if value_goals is None else jnp.broadcast_to(value_goals[:, None, :], (B, K, value_goals.shape[-1]))
        a_goals = None if actor_goals is None else jnp.broadcast_to(actor_goals[:, None, :], (B, K, actor_goals.shape[-1]))

        def step_fn(s_cur, step_rng):
            act_rng, dyn_rng = jax.random.split(step_rng)
            if is_forward and self.config['proposal_policy'] == 'policy':
                a, _ = self.sample_actions(s_cur, goals=a_goals, seed=act_rng, temperature=1.0)
            else:
                a = _sample_behavior_action(self.model, s_cur, v_goals, self.config, act_rng)
            s_other = _sample_next_state(self.model, self.elites, s_cur, a, self.config, dyn_rng)
            if is_forward:
                s_t, s_tp1 = s_cur, s_other
            else:
                s_t, s_tp1 = s_other, s_cur
            r_t, m_t = _predict_reward_and_mask(self.model, s_t, v_goals, a, self.config)
            return s_other, (s_t, a, r_t, m_t, s_tp1)

        rng, scan_rng, sample_rng = jax.random.split(rng, 3)
        step_rngs = jax.random.split(scan_rng, H)
        _, (obs_seq, act_seq, rew_seq, mask_seq, next_obs_seq) = jax.lax.scan(step_fn, anchor, step_rngs)

        if not is_forward:
            obs_seq = obs_seq[::-1]
            act_seq = act_seq[::-1]
            rew_seq = rew_seq[::-1]
            mask_seq = mask_seq[::-1]
            next_obs_seq = next_obs_seq[::-1]

        s0 = obs_seq[0]        # (B, K, D)
        sH = next_obs_seq[-1]  # (B, K, D)
        v_fn = lambda s: self.network.select('value')(s, v_goals)
        u_pi, valid_seq = compute_trajectory_weight(
            s0, sH, rew_seq, mask_seq, v_fn, float(self.config['discount'])
        )

        # Sample one trajectory k* per anchor with probability proportional to exp(U^pi(eta) / beta),
        # optionally with AWR-style clipping: p_k \propto min(exp(U^pi(eta) / beta), weight_clip_max).
        tau = float(self.config['weight_temperature'])
        if self.config['weight_mode'] == 'argmax' or tau <= 0.0:
            k_star = jnp.argmax(u_pi, axis=-1)
        elif self.config['weight_mode'] == 'uniform':
            k_star = jax.random.randint(sample_rng, (B,), 0, K)
        else:
            logits = compute_sampling_logits(u_pi, tau, self.config.get('weight_clip_max', None))
            k_star = jax.random.categorical(sample_rng, logits, axis=-1)

        b_idx = jnp.arange(B)
        # Store each anchor's H chronological steps contiguously: (B, H, ...) -> (B * H, ...).
        sel_obs = jnp.swapaxes(obs_seq[:, b_idx, k_star, :], 0, 1).reshape(B * H, D)
        sel_act = jnp.swapaxes(act_seq[:, b_idx, k_star, :], 0, 1).reshape(B * H, -1)
        sel_rew = jnp.swapaxes(rew_seq[:, b_idx, k_star], 0, 1).reshape(B * H)
        sel_mask = jnp.swapaxes(mask_seq[:, b_idx, k_star], 0, 1).reshape(B * H)
        sel_next = jnp.swapaxes(next_obs_seq[:, b_idx, k_star, :], 0, 1).reshape(B * H, D)
        sel_valid = jnp.swapaxes(valid_seq[:, b_idx, k_star], 0, 1).reshape(B * H)

        out = dict(
            observations=sel_obs,
            actions=sel_act,
            rewards=sel_rew,
            masks=sel_mask,
            next_observations=sel_next,
            rollout_valid=sel_valid,
        )
        if value_goals is not None:
            out['value_goals'] = jnp.repeat(value_goals, H, axis=0)
        if actor_goals is not None:
            out['actor_goals'] = jnp.repeat(actor_goals, H, axis=0)
        return out

    def rollout(self, batch, rng):
        """Chunked uniform-anchor rollout interface expected by main_mbpo.py."""
        anchor_key = 'observations' if self.config['direction'] == 'forward' else 'next_observations'
        anchors = np.asarray(batch[anchor_key])
        v_goals = np.asarray(batch['value_goals']) if 'value_goals' in batch else None
        a_goals = np.asarray(batch['actor_goals']) if 'actor_goals' in batch else None
        chunk = int(self.config['rollout_chunk'])
        parts = []
        for start in range(0, len(anchors), chunk):
            end = min(start + chunk, len(anchors))
            rng, chunk_rng = jax.random.split(rng)
            vg = None if v_goals is None else v_goals[start:end]
            ag = None if a_goals is None else a_goals[start:end]
            parts.append(self._rollout_chunk(anchors[start:end], vg, ag, chunk_rng))
        return {k: np.concatenate([np.asarray(p[k]) for p in parts], axis=0) for k in parts[0]}

    # --- Canonical IQL update on mixed (real + model) batch ---

    @jax.jit
    def total_loss(self, real_batch, fake_batch=None, grad_params=None, rng=None):
        batch = self._merge_batches(real_batch, fake_batch)
        return IQLAgent.total_loss(self, batch, grad_params, rng=rng)

    @jax.jit
    def update(self, real_batch, fake_batch=None):
        batch = self._merge_batches(real_batch, fake_batch)
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return IQLAgent.total_loss(self, batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        return self.replace(network=new_network, rng=new_rng), info

    @classmethod
    def create(cls, seed, example_batch, config):
        base = IQLAgent.create(seed, example_batch, config)
        rng, model_rng = jax.random.split(base.rng)

        ex_obs = example_batch['observations']
        ex_act = example_batch['actions']
        ex_goals = example_batch.get('value_goals', None)
        ob_dim = ex_obs.shape[-1]
        action_dim = ex_act.shape[-1]

        config = copy.deepcopy(dict(config))
        config['ob_dim'] = int(ob_dim)
        config['action_dim'] = int(action_dim)

        model_ln = config['model_layer_norm']
        if config['behavior_type'] == 'flow':
            beh_def = ActorVectorField(
                hidden_dims=config['dynamics_hidden_dims'],
                action_dim=action_dim,
                layer_norm=model_ln,
            )
            half_dim = int(config['behavior_time_half_dim'])
            ex_t_emb = jnp.zeros(ex_obs.shape[:-1] + (2 * half_dim,), dtype=jnp.float32)
            beh_args = (ex_obs, ex_goals, ex_act, ex_t_emb)
        elif config['behavior_type'] == 'gaussian':
            beh_def = GCActor(
                hidden_dims=config['dynamics_hidden_dims'],
                action_dim=action_dim,
                layer_norm=model_ln,
                tanh_squash=False,
                state_dependent_std=True,
                const_std=False,
                final_fc_init_scale=0.01,
            )
            beh_args = (ex_obs, ex_goals)
        else:
            raise ValueError(f"Unsupported behavior_type: {config['behavior_type']!r}")

        model_info = dict(
            behavior_actor=(beh_def, beh_args),
            success=(GCValue(hidden_dims=config['dynamics_hidden_dims'], layer_norm=model_ln, num_ensembles=1), (ex_obs, ex_goals, ex_act)),
            reward=(GCValue(hidden_dims=config['dynamics_hidden_dims'], layer_norm=model_ln, num_ensembles=1), (ex_obs, ex_goals, ex_act)),
        )
        if config['dynamics_type'] == 'rcfm':
            dyn_def = ResidualFlowEnsemble(
                hidden_dims=config['rcfm_hidden_dims'],
                output_dim=ob_dim,
                num_ensembles=config['num_dynamics'],
                layer_norm=config['rcfm_layer_norm'],
                time_half_dim=config['rcfm_time_half_dim'],
            )
            ex_x = jnp.zeros((config['num_dynamics'],) + ex_obs.shape, dtype=jnp.float32)
            ex_t = jnp.zeros((config['num_dynamics'],) + ex_obs.shape[:-1] + (1,), dtype=jnp.float32)
            model_info['dynamics'] = (dyn_def, (ex_obs, ex_act, ex_x, ex_t))
            model_tx = build_model_tx(config, rcfm_keys=('modules_dynamics',))
        elif config['dynamics_type'] == 'gaussian':
            dyn_def = Dynamics(
                hidden_dims=config['dynamics_hidden_dims'],
                output_dim=ob_dim,
                layer_norm=model_ln,
                num_ensembles=config['num_dynamics'],
                stochastic=True,
            )
            model_info['dynamics'] = (dyn_def, (ex_obs, ex_act))
            model_tx = optax.adam(learning_rate=config['model_lr'])
        else:
            raise ValueError(f"Unsupported dynamics_type: {config['dynamics_type']!r}")

        model_def = ModuleDict({k: v[0] for k, v in model_info.items()})
        model_params = model_def.init(model_rng, **{k: v[1] for k, v in model_info.items()})['params']
        model = TrainState.create(model_def, model_params, tx=model_tx)
        elites = jnp.arange(config['num_elites'], dtype=jnp.int32)

        return cls(
            rng=rng,
            network=base.network,
            config=flax.core.FrozenDict(**config),
            model=model,
            elites=elites,
        )


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='mb_iql',
            # --- Canonical OGBench IQL defaults (100% identical to agents/iql.py) ---
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            layer_norm=True,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,
            expectile=0.9,
            actor_loss='awr',
            alpha=10.0,
            const_std=True,
            dataset_class='CDataset',
            # --- Trajectory-weighted model-based rollout config ---
            direction='forward',           # 'forward' (uniform s_0) or 'reverse' (uniform s_H)
            rollout_steps=5,               # Horizon H
            model_data_fraction=0.5,       # Fraction f of each IQL batch from model rollouts (0 = pure IQL)
            real_ratio=None,               # Optional override (1 - f) for main_mbpo compatibility
            num_candidates=16,             # K candidate H-step trajectories per uniform anchor
            weight_temperature=1.0,        # Temperature beta in exp(U^pi(eta) / beta)
            weight_clip_max=0.0,           # Optional AWR-style max weight clip (<=0 disables; e.g. 100.0 -> min(exp(U/beta), 100))
            weight_mode='softmax',         # 'softmax' | 'argmax' | 'uniform'
            proposal_policy='behavior',    # 'behavior' (symmetric fwd/rev) or 'policy' (forward only)
            rollout_chunk=1024,
            clip_model_reward=True,
            gc_negative=True,
            # --- Flow world model (pure ODE flow dynamics + flow rollout policy, no distillation) ---
            dynamics_type='rcfm',          # 'rcfm' (flow matching) or 'gaussian'
            dynamics_flow_steps=10,        # Euler ODE steps per transition
            behavior_type='flow',          # 'flow' or 'gaussian'
            behavior_flow_steps=10,        # Euler ODE steps per rollout action
            behavior_time_half_dim=16,
            dynamics_hidden_dims=(512, 512, 512),
            model_layer_norm=True,
            model_lr=3e-4,
            num_dynamics=7,
            num_elites=5,
            model_train_steps=100000,
            model_holdout_size=1000,
            rcfm_hidden_dims=(512, 512, 512, 512),
            rcfm_layer_norm=True,
            rcfm_lr=3e-4,
            rcfm_grad_clip=10.0,
            rcfm_time_half_dim=16,
            delta_mean=(),
            delta_std=(),
            ob_dim=ml_collections.config_dict.placeholder(int),
            action_dim=ml_collections.config_dict.placeholder(int),
        )
    )
