"""Clean Model-Based IQL with Forward and Reverse Trajectory-Weighted Rollouts.

Built directly on top of canonical OGBench `IQLAgent` (`agents/iql.py`) so Base IQL vs.
Model-Based IQL share 100% identical critic, value, and actor architectures and updates.

World model (symmetric forward and reverse, pure flow matching without distillation):
  - Input state standardization inside the world model (`model_normalize_obs=True`) while
    keeping RL observations and rollout outputs in the original unnormalized state space.
  - Dynamics: Residual conditional flow-matching ensemble (`ResidualFlowEnsemble`) on
    standardized state deltas, integrated with Euler ODE steps (`dynamics_flow_steps=10`).
  - Rollout policy: Conditional flow-matching behavior policy (`ActorVectorField`),
    integrated with Euler ODE steps (`behavior_flow_steps=10`).
  - Reward and terminal mask heads: MLP heads trained in forward transition orientation.
  - Optimization: warmup + cosine LR decay (`model_lr_schedule='cosine'`), larger batch
    size (`model_batch_size=1024`), and EMA weights (`model_ema_decay=0.999`) for rollouts.

Rollout procedure:
  - Forward (`direction='forward'`):
      1. Sample start states s_0 uniformly from the offline dataset D.
      2. Roll out K candidate H-step trajectories eta^(k) = (s_0, a_0, r_0, ..., s_H)
         using the forward flow dynamics model and forward flow rollout policy.
      3. Score each candidate trajectory with the exact trajectory advantage:
           U^pi(eta) = sum_{t=0}^{H-1} gamma^t (prod_{j<t} m_j) r_t
                       + gamma^H (prod_{j<H} m_j) V^pi(s_H) - V^pi(s_0).
      4. Sample one trajectory per start state with probability proportional to
         min(exp(U^pi(eta) / beta), weight_clip_max) (AWR-style clipped soft sampling)
         and add its valid transitions to the model buffer.
  - Reverse (`direction='reverse'`):
      Identical, except end states s_H are sampled uniformly from D and K candidate
      H-step trajectories are rolled backward from s_H using the reverse flow dynamics
      model and reverse flow rollout policy, ordered chronologically (s_0, ..., s_H),
      scored with the exact same U^pi(eta), and resampled identically.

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


def _norm_obs(obs, config):
    """Standardize state inputs inside the world model only (RL state space stays unnormalized)."""
    if config.get('model_normalize_obs', False) and len(config.get('obs_mean', ())) > 0:
        om = jnp.asarray(config['obs_mean'], dtype=jnp.float32)
        os_ = jnp.asarray(config['obs_std'], dtype=jnp.float32)
        return (obs - om) / os_
    return obs


def _make_lr_schedule(peak_lr, config):
    """Constant or warmup-cosine learning rate schedule for world model pretraining."""
    if config.get('model_lr_schedule', 'constant') == 'cosine':
        total_steps = max(2, int(config.get('model_train_steps', 300000)))
        warmup = min(int(config.get('model_warmup_steps', 5000)), max(1, total_steps // 10))
        return optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=float(peak_lr),
            warmup_steps=warmup,
            decay_steps=total_steps,
            end_value=float(peak_lr) * 0.01,
        )
    return float(peak_lr)


def build_model_tx(config, rcfm_keys=()):
    """Optimizer for model pretraining: clipped Adam for RCFM flow dynamics, Adam(model_lr) for heads."""
    head_lr = _make_lr_schedule(config['model_lr'], config)
    if config.get('dynamics_type', 'gaussian') != 'rcfm':
        return optax.adam(learning_rate=head_lr)
    rcfm_lr = _make_lr_schedule(config['rcfm_lr'], config)
    transforms = {
        'rcfm': optax.chain(
            optax.clip_by_global_norm(config['rcfm_grad_clip']),
            optax.adam(learning_rate=rcfm_lr),
        ),
        'head': optax.adam(learning_rate=head_lr),
    }

    def label_fn(params):
        return {
            k: jax.tree_util.tree_map(lambda _: 'rcfm' if k in rcfm_keys else 'head', v)
            for k, v in params.items()
        }

    return optax.multi_transform(transforms, label_fn)


def _sample_behavior_action(model, obs, goals, config, rng):
    """Sample a clipped action from the learned (forward or reverse) rollout policy."""
    obs_in = _norm_obs(obs, config)
    if config['behavior_type'] == 'flow':
        n_steps = int(config['behavior_flow_steps'])
        half_dim = int(config['behavior_time_half_dim'])
        a = jax.random.normal(rng, obs.shape[:-1] + (int(config['action_dim']),))
        dt = 1.0 / n_steps

        def euler_step(cur_a, step_idx):
            t = jnp.full(cur_a.shape[:-1] + (1,), step_idx * dt, dtype=jnp.float32)
            t_emb = sinusoidal_time_emb(t, half_dim)
            vel = model.select('behavior_actor')(obs_in, goals=goals, actions=cur_a, times=t_emb)
            return cur_a + dt * vel, None

        a, _ = jax.lax.scan(euler_step, a, jnp.arange(n_steps, dtype=jnp.float32))
        return jnp.clip(a, -1.0, 1.0)

    dist = model.select('behavior_actor')(obs_in, goals=goals)
    return jnp.clip(dist.sample(seed=rng), -1.0, 1.0)


def _sample_all_dynamics(model, s_in, actions, config, rng, direction=None):
    """Sample predicted target states (in unnormalized RL space) from all ensemble members; shape (E, *batch, D)."""
    s_in_norm = _norm_obs(s_in, config)
    if config['dynamics_type'] == 'rcfm':
        dir_ = config['direction'] if direction is None else direction
        sign = 1.0 if dir_ == 'forward' else -1.0
        dm = sign * jnp.asarray(config['delta_mean'], dtype=jnp.float32)
        ds = jnp.asarray(config['delta_std'], dtype=jnp.float32)
        x0 = jax.random.normal(rng, (config['num_dynamics'],) + s_in.shape)
        vel_fn = lambda _s, a, x, t: model.select('dynamics')(s_in_norm, a, x, t)
        z = rcfm_euler_z(vel_fn, s_in, actions, x0, int(config['dynamics_flow_steps']))
        return s_in[None] + dm + ds * z
    return model.select('dynamics')(s_in_norm, actions).sample(seed=rng)


def _sample_next_state(model, elites, s_in, actions, config, rng):
    """Sample one predicted state per element from a uniformly chosen elite dynamics member."""
    dyn_rng, elite_rng = jax.random.split(rng)
    all_preds = _sample_all_dynamics(model, s_in, actions, config, dyn_rng)  # (E, *batch, D)
    chosen = elites[jax.random.randint(elite_rng, s_in.shape[:-1], 0, elites.shape[0])]
    return jnp.take_along_axis(all_preds, chosen[None, ..., None], axis=0)[0]


def _predict_reward_and_mask(model, obs, goals, actions, config):
    """Predict scalar reward and binary continuation mask in forward transition orientation."""
    obs_in = _norm_obs(obs, config)
    reward = model.select('reward')(obs_in, goals, actions)
    if config['clip_model_reward']:
        reward = jnp.clip(reward, -1.0, 0.0) if config['gc_negative'] else jnp.clip(reward, 0.0, 1.0)
    succ_logit = model.select('success')(obs_in, goals, actions)
    mask = (jax.nn.sigmoid(succ_logit) < 0.5).astype(jnp.float32)
    return reward, mask


def compute_sampling_logits(u_pi, beta, clip_max=0.0, keep_mask=None):
    """Return numerically stable log-probabilities for p_k proportional to exp(U^pi / beta) with optional AWR clipping."""
    logits = u_pi / float(beta)
    if clip_max is not None and float(clip_max) > 0.0:
        # AWR-style clipping: p_k proportional to min(exp(U^pi / beta), clip_max)
        logits = jnp.minimum(logits, jnp.log(float(clip_max)))
    if keep_mask is not None:
        masked_max = jnp.max(jnp.where(keep_mask, logits, -1e9), axis=-1, keepdims=True)
        return jnp.where(keep_mask, logits - masked_max, -1e9)
    return logits - jnp.max(logits, axis=-1, keepdims=True)


def compute_forward_consistency_error(
    fwd_model, fwd_elites, obs_seq, act_seq, next_obs_seq, valid_seq, config, rng, mode='step'
):
    """Measure forward-model consistency (standardized NRMSE) of chronological reverse rollouts.

    Args:
        fwd_model: Forward world model TrainState (EMA weights).
        fwd_elites: Elite ensemble indices for the forward model, shape (num_elites,).
        obs_seq: Chronological states (s_0..s_{H-1}), shape (H, B, K, D).
        act_seq: Chronological actions (a_0..a_{H-1}), shape (H, B, K, A).
        next_obs_seq: Chronological next states (s_1..s_H), shape (H, B, K, D).
        valid_seq: Per-step validity mask (1 up to first terminal step), shape (H, B, K).
        config: Agent config dict (provides obs_std, delta_mean, delta_std, flow steps).
        rng: PRNG key.
        mode: 'step' (max 1-step NRMSE), 'step_mean' (mean 1-step NRMSE),
              'cycle' (max open-loop forward NRMSE from s_0), or 'cycle_end' (terminal open-loop NRMSE).

    Returns:
        err: Per-candidate consistency error of shape (B, K) (lower is more consistent).
    """
    H, B, K, D = obs_seq.shape
    if len(config.get('obs_std', ())) > 0:
        obs_std = jnp.asarray(config['obs_std'], dtype=jnp.float32)
    else:
        obs_std = jnp.ones((D,), dtype=jnp.float32)

    step_rngs = jax.random.split(rng, H)
    open_loop = mode in ('cycle', 'cycle_end')

    def step_check(s_cur, inputs):
        s_t, a_t, s_tp1, step_rng = inputs
        s_in = s_cur if open_loop else s_t
        all_preds = _sample_all_dynamics(fwd_model, s_in, a_t, config, step_rng, direction='forward')
        pred_next = jnp.mean(all_preds[fwd_elites], axis=0)
        step_nrmse = jnp.sqrt(jnp.mean(jnp.square((pred_next - s_tp1) / obs_std), axis=-1))
        return pred_next, step_nrmse

    _, step_errs = jax.lax.scan(step_check, obs_seq[0], (obs_seq, act_seq, next_obs_seq, step_rngs))
    valid_mask = valid_seq > 0
    masked_errs = jnp.where(valid_mask, step_errs, 0.0)
    if mode == 'step_mean':
        return jnp.sum(masked_errs, axis=0) / jnp.maximum(jnp.sum(valid_mask, axis=0), 1.0)
    if mode == 'cycle_end':
        last_idx = jnp.maximum(jnp.sum(valid_mask, axis=0).astype(jnp.int32) - 1, 0)
        return jnp.take_along_axis(step_errs, last_idx[None, :, :], axis=0)[0]
    if mode in ('step', 'cycle'):
        return jnp.max(masked_errs, axis=0)
    raise ValueError(f'Unsupported consistency_mode: {mode!r}')


def compute_consistency_threshold(cal_errs, val_pct: float, eps_tol: float = 0.0) -> float:
    """Compute tau = max(Q_{val_pct}(cal_errs), eps_tol) so near-exact world models retain accurate rollouts."""
    cal_q = float(np.percentile(np.asarray(cal_errs, dtype=np.float64), float(val_pct)))
    return float(max(cal_q, float(eps_tol)))


def filter_candidates_by_consistency(u_pi, err, keep_frac=0.5, threshold=0.0, penalty=0.0, allow_empty_anchor=False):
    """Filter or penalize K candidate trajectories using forward-model consistency error (lower is better)."""
    u_adj = u_pi - float(penalty) * err if (penalty is not None and float(penalty) > 0.0) else u_pi
    K = err.shape[-1]
    ranks = jnp.argsort(jnp.argsort(err, axis=-1), axis=-1)
    keep = jnp.ones_like(err, dtype=jnp.bool_)
    if keep_frac is not None and 0.0 < float(keep_frac) < 1.0:
        m = max(1, int(round(float(keep_frac) * K)))
        keep = keep & (ranks < m)
    if threshold is not None and float(threshold) > 0.0:
        t_keep = err <= float(threshold)
        combined = keep & t_keep
        if allow_empty_anchor:
            keep = combined
        else:
            keep = jnp.where(jnp.any(combined, axis=-1, keepdims=True), combined, ranks == 0)
    return u_adj, keep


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
    model_ema_params: Any = None
    elites: Any = None

    def _eval_model(self):
        """Return EMA-weighted model for elite selection, validation, and rollouts when enabled."""
        if self.model_ema_params is not None and float(self.config.get('model_ema_decay', 0.0)) > 0.0:
            return self.model.replace(params=self.model_ema_params)
        return self.model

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
        s_in_norm = _norm_obs(s_in, self.config)
        obs_fwd_norm = _norm_obs(batch['observations'], self.config)
        actions = batch['actions']
        goals = batch.get('value_goals', None)
        dyn_rng, act_rng = jax.random.split(rng)

        if self.config['dynamics_type'] == 'rcfm':
            sign = 1.0 if self.config['direction'] == 'forward' else -1.0
            dm = sign * jnp.asarray(self.config['delta_mean'], dtype=jnp.float32)
            ds = jnp.asarray(self.config['delta_std'], dtype=jnp.float32)
            vel_fn = lambda _s, a, xt, t, params=None: self.model.select('dynamics')(
                s_in_norm, a, xt, t, params=params
            )
            dyn_loss = rcfm_flow_loss(
                vel_fn,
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
            dist = self.model.select('dynamics')(s_in_norm, actions, params=grad_params)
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
                s_in_norm, goals=goals, actions=a_t, times=t_emb, params=grad_params
            )
            beh_loss = jnp.mean((vel_pred - (a_tgt - a0)) ** 2)
        else:
            beh_dist = self.model.select('behavior_actor')(s_in_norm, goals=goals, params=grad_params)
            beh_loss = -beh_dist.log_prob(jnp.clip(actions, -1.0 + 1e-5, 1.0 - 1e-5)).mean()

        succ_logit = self.model.select('success')(obs_fwd_norm, goals, actions, params=grad_params)
        succ_tgt = 1.0 - batch['masks']
        succ_loss = -(
            jax.nn.log_sigmoid(succ_logit) * succ_tgt + jax.nn.log_sigmoid(-succ_logit) * (1.0 - succ_tgt)
        ).mean()

        rew_pred = self.model.select('reward')(obs_fwd_norm, goals, actions, params=grad_params)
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
        decay_cfg = float(self.config.get('model_ema_decay', 0.0))
        if self.model_ema_params is not None and decay_cfg > 0.0:
            step = jnp.asarray(new_model.step, dtype=jnp.float32)
            decay = jnp.minimum(decay_cfg, (1.0 + step) / (10.0 + step))
            new_ema = jax.tree_util.tree_map(
                lambda e, p: decay * e + (1.0 - decay) * p,
                self.model_ema_params,
                new_model.params,
            )
        else:
            new_ema = new_model.params
        return self.replace(model=new_model, model_ema_params=new_ema, rng=new_rng), info

    @jax.jit
    def select_elites(self, batch):
        s_in, s_tgt = self._model_io(batch)
        eval_model = self._eval_model()
        new_rng, rng = jax.random.split(self.rng)
        if self.config['dynamics_type'] == 'rcfm':
            keys = jax.random.split(rng, 16)
            samples = jax.vmap(
                lambda k: _sample_all_dynamics(eval_model, s_in, batch['actions'], self.config, k)
            )(keys)
            mean_pred = samples.mean(axis=0)
            mse = jnp.square(mean_pred - s_tgt[None]).mean(axis=(1, 2))
        else:
            dist = eval_model.select('dynamics')(_norm_obs(s_in, self.config), batch['actions'])
            mse = jnp.square(dist.mean() - s_tgt[None]).mean(axis=(1, 2))
        elites = jnp.argsort(mse)[: self.config['num_elites']]
        info = {
            'holdout/mse_all': mse.mean(),
            'holdout/elite_mse': mse[elites].mean(),
        }
        return self.replace(elites=elites, rng=new_rng), info

    @partial(jax.jit, static_argnames=('horizon',))
    def eval_open_loop_nrmse(self, obs_seq, act_seq, obs_std, rng, horizon=5):
        """Measure open-loop H=1..horizon standardized state NRMSE and xy L2 error on real val slices.

        Args:
            obs_seq: Chronological validation states of shape (horizon + 1, B, D).
            act_seq: Chronological validation actions of shape (horizon, B, A).
            obs_std: Per-dimension observation std of shape (D,).
            rng: PRNG key.
            horizon: Number of open-loop steps (default 5).
        """
        eval_model = self._eval_model()
        is_forward = self.config['direction'] == 'forward'
        s_cur = obs_seq[0] if is_forward else obs_seq[horizon]
        step_rngs = jax.random.split(rng, horizon)
        nrmses = []
        xy_l2s = []
        for h in range(horizon):
            a_h = act_seq[h] if is_forward else act_seq[horizon - 1 - h]
            gt = obs_seq[h + 1] if is_forward else obs_seq[horizon - 1 - h]
            s_cur = _sample_next_state(eval_model, self.elites, s_cur, a_h, self.config, step_rngs[h])
            diff = s_cur - gt
            nrmses.append(jnp.sqrt(jnp.mean(jnp.square(diff / obs_std))))
            xy_l2s.append(jnp.mean(jnp.linalg.norm(diff[..., :2], axis=-1)))
        metrics = {'val/nrmse_h1': nrmses[0], 'val/xy_l2_h1': xy_l2s[0]}
        if horizon >= 3:
            metrics['val/nrmse_h3'] = nrmses[2]
        if horizon >= 5:
            metrics['val/nrmse_h5'] = nrmses[4]
            metrics['val/xy_l2_h5'] = xy_l2s[4]
        return metrics

    # --- Trajectory-weighted forward & reverse rollouts ---

    @partial(jax.jit, static_argnames=())
    def _rollout_chunk_candidates(self, anchor_ob, value_goals, actor_goals, rng, fwd_params=None, fwd_elites=None):
        """Generate K candidate H-step trajectories per anchor and compute U^pi(eta) and optional consistency."""
        B, D = anchor_ob.shape
        K = int(self.config['num_candidates'])
        H = int(self.config['rollout_steps'])
        is_forward = self.config['direction'] == 'forward'
        eval_model = self._eval_model()

        anchor = jnp.broadcast_to(anchor_ob[:, None, :], (B, K, D))
        v_goals = None if value_goals is None else jnp.broadcast_to(value_goals[:, None, :], (B, K, value_goals.shape[-1]))
        a_goals = None if actor_goals is None else jnp.broadcast_to(actor_goals[:, None, :], (B, K, actor_goals.shape[-1]))

        def step_fn(s_cur, step_rng):
            act_rng, dyn_rng = jax.random.split(step_rng)
            if is_forward and self.config['proposal_policy'] == 'policy':
                a, _ = self.sample_actions(s_cur, goals=a_goals, seed=act_rng, temperature=1.0)
            else:
                a = _sample_behavior_action(eval_model, s_cur, v_goals, self.config, act_rng)
            s_other = _sample_next_state(eval_model, self.elites, s_cur, a, self.config, dyn_rng)
            if is_forward:
                s_t, s_tp1 = s_cur, s_other
            else:
                s_t, s_tp1 = s_other, s_cur
            r_t, m_t = _predict_reward_and_mask(eval_model, s_t, v_goals, a, self.config)
            return s_other, (s_t, a, r_t, m_t, s_tp1)

        rng, scan_rng, cons_rng = jax.random.split(rng, 3)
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
        v_anchor = v_fn(s0 if is_forward else sH)[:, 0]  # (B,)

        cons_mode = self.config.get('consistency_mode', 'none')
        use_consistency = (not is_forward) and (fwd_params is not None) and (cons_mode not in ('none', '', None))
        keep_mask = None
        c_err = None
        if use_consistency:
            fwd_model = self.model.replace(params=fwd_params)
            c_err = compute_forward_consistency_error(
                fwd_model,
                fwd_elites,
                obs_seq,
                act_seq,
                next_obs_seq,
                valid_seq,
                self.config,
                cons_rng,
                mode=cons_mode,
            )
            u_pi, keep_mask = filter_candidates_by_consistency(
                u_pi,
                c_err,
                keep_frac=self.config.get('consistency_keep_frac', 0.5),
                threshold=self.config.get('consistency_threshold', 0.0),
                penalty=self.config.get('consistency_penalty', 0.0),
                allow_empty_anchor=(self.config.get('resample_scope', 'per_anchor') == 'global'),
            )
        # Compact state tensor (H+1, B, K, D) avoids storing obs_seq and next_obs_seq separately.
        states_seq = jnp.concatenate([obs_seq, next_obs_seq[-1:]], axis=0)
        return states_seq, act_seq, rew_seq, mask_seq, valid_seq, u_pi, v_anchor, keep_mask, c_err

    @partial(jax.jit, static_argnames=())
    def _rollout_chunk(self, anchor_ob, value_goals, actor_goals, rng, fwd_params=None, fwd_elites=None):
        """Generate K candidate H-step trajectories per uniform anchor and resample per-anchor via U^pi(eta)."""
        B, D = anchor_ob.shape
        K = int(self.config['num_candidates'])
        H = int(self.config['rollout_steps'])
        rng, cand_rng, sample_rng = jax.random.split(rng, 3)
        states_seq, act_seq, rew_seq, mask_seq, valid_seq, u_pi, _, keep_mask, c_err = (
            self._rollout_chunk_candidates(anchor_ob, value_goals, actor_goals, cand_rng, fwd_params, fwd_elites)
        )
        obs_seq = states_seq[:-1]
        next_obs_seq = states_seq[1:]

        # Sample one trajectory k* per anchor with probability proportional to exp(U^pi(eta) / beta),
        # optionally with AWR-style clipping: p_k proportional to min(exp(U^pi(eta) / beta), weight_clip_max).
        tau = float(self.config['weight_temperature'])
        if self.config['weight_mode'] == 'argmax' or tau <= 0.0:
            scores = jnp.where(keep_mask, u_pi, -1e9) if keep_mask is not None else u_pi
            k_star = jnp.argmax(scores, axis=-1)
        elif self.config['weight_mode'] == 'uniform':
            if keep_mask is not None:
                logits = jnp.where(keep_mask, 0.0, -1e9)
                k_star = jax.random.categorical(sample_rng, logits, axis=-1)
            else:
                k_star = jax.random.randint(sample_rng, (B,), 0, K)
        else:
            logits = compute_sampling_logits(
                u_pi, tau, self.config.get('weight_clip_max', 0.0), keep_mask=keep_mask
            )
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
        if c_err is not None:
            out['consistency_err_all'] = c_err
            out['consistency_err_sel'] = c_err[b_idx, k_star]
            out['consistency_keep_rate'] = jnp.mean(keep_mask.astype(jnp.float32), axis=-1)
        if value_goals is not None:
            out['value_goals'] = jnp.repeat(value_goals, H, axis=0)
        if actor_goals is not None:
            out['actor_goals'] = jnp.repeat(actor_goals, H, axis=0)
        return out

    def _rollout_global(self, anchors, v_goals, a_goals, rng, consistency_model=None):
        """Exact global trajectory selection across all N x K candidates (implicit anchor selection).

        Computes unnormalized clipped log-weights log min(exp(U^pi(eta_{i,k}) / beta), Wmax)
        across all N anchors x K candidates, normalizes GLOBALLY across all N * K trajectories,
        and resamples N trajectories with replacement. Because normalization is global, V(s_H)
        does not cancel in reverse rollouts and high-advantage anchors are implicitly upweighted.
        """
        N, D = anchors.shape
        K = int(self.config['num_candidates'])
        H = int(self.config['rollout_steps'])
        chunk = int(self.config['rollout_chunk'])
        fwd_params, fwd_elites = consistency_model if consistency_model is not None else (None, None)

        states_parts, act_parts, rew_parts, mask_parts, valid_parts = [], [], [], [], []
        u_parts, v_anc_parts, keep_parts, cerr_parts = [], [], [], []
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            rng, chunk_rng = jax.random.split(rng)
            vg = None if v_goals is None else v_goals[start:end]
            ag = None if a_goals is None else a_goals[start:end]
            st_s, ac_s, rw_s, mk_s, vd_s, u_c, va_c, km_c, ce_c = self._rollout_chunk_candidates(
                anchors[start:end], vg, ag, chunk_rng, fwd_params=fwd_params, fwd_elites=fwd_elites
            )
            # Transpose (H[+1], B, K, ...) -> (B, K, H[+1], ...) for contiguous global indexing
            states_parts.append(np.asarray(jnp.transpose(st_s, (1, 2, 0, 3))))
            act_parts.append(np.asarray(jnp.transpose(ac_s, (1, 2, 0, 3))))
            rew_parts.append(np.asarray(jnp.transpose(rw_s, (1, 2, 0))))
            mask_parts.append(np.asarray(jnp.transpose(mk_s, (1, 2, 0))))
            valid_parts.append(np.asarray(jnp.transpose(vd_s, (1, 2, 0))))
            u_parts.append(np.asarray(u_c))
            v_anc_parts.append(np.asarray(va_c))
            if km_c is not None:
                keep_parts.append(np.asarray(km_c))
                cerr_parts.append(np.asarray(ce_c))

        u_all = np.concatenate(u_parts, axis=0).astype(np.float64)        # (N, K)
        v_anc_all = np.concatenate(v_anc_parts, axis=0).astype(np.float64)  # (N,)
        keep_all = np.concatenate(keep_parts, axis=0) if keep_parts else None
        cerr_all = np.concatenate(cerr_parts, axis=0) if cerr_parts else None

        tau = float(self.config['weight_temperature'])
        clip_max = float(self.config.get('weight_clip_max', 0.0))
        weight_mode = self.config['weight_mode']

        rng_seed = int(jax.random.randint(rng, (), 0, 2**31 - 1))
        np_rng = np.random.default_rng(rng_seed)
        flat_u = u_all.reshape(-1)
        flat_keep = keep_all.reshape(-1) if keep_all is not None else None
        if flat_keep is not None and not np.any(flat_keep):
            # Global safety fallback if every single candidate across all N*K failed the strict threshold
            flat_keep = np.zeros_like(flat_keep, dtype=bool)
            best_global = np.argpartition(cerr_all.reshape(-1), min(N, N * K - 1))[:N]
            flat_keep[best_global] = True
        frac_clipped = 0.0

        if weight_mode == 'argmax' or tau <= 0.0:
            scores = np.where(flat_keep, flat_u, -1e18) if flat_keep is not None else flat_u
            # Deterministic top-N trajectories globally across N * K
            sel_flat = np.argpartition(scores, -N)[-N:]
            probs = np.zeros_like(flat_u)
            probs[sel_flat] = 1.0 / N
        elif weight_mode == 'uniform':
            if flat_keep is not None:
                valid_w = flat_keep.astype(np.float64)
                probs = valid_w / np.maximum(valid_w.sum(), 1.0)
            else:
                probs = np.full(N * K, 1.0 / (N * K), dtype=np.float64)
            sel_flat = np_rng.choice(N * K, size=N, replace=True, p=probs)
        else:
            logits = flat_u / tau
            if clip_max > 0.0:
                log_c = np.log(clip_max)
                frac_clipped = float(np.mean(logits > log_c))
                logits = np.minimum(logits, log_c)
            if flat_keep is not None:
                valid_logits = np.where(flat_keep, logits, -1e18)
                lmax = float(np.max(valid_logits))
                w = np.where(flat_keep, np.exp(np.clip(logits - lmax, -700.0, 0.0)), 0.0)
            else:
                lmax = float(np.max(logits))
                w = np.exp(np.clip(logits - lmax, -700.0, 0.0))
            probs = w / np.maximum(w.sum(), 1e-30)
            sel_flat = np_rng.choice(N * K, size=N, replace=True, p=probs)

        sel_i = sel_flat // K
        sel_k = sel_flat % K

        # Diagnostics: effective sample sizes & implicit anchor value shift
        ess_traj = float(1.0 / np.maximum(np.sum(probs * probs), 1e-30))
        anchor_probs = probs.reshape(N, K).sum(axis=-1)
        ess_anchor = float(1.0 / np.maximum(np.sum(anchor_probs * anchor_probs), 1e-30))
        unique_anchors = int(len(np.unique(sel_i)))
        v_anc_uniform = float(np.mean(v_anc_all))
        v_anc_selected = float(np.mean(v_anc_all[sel_i]))

        # Gather selected N trajectories across chunks without concatenating full 800k state arrays
        states_all = np.concatenate(states_parts, axis=0)  # (N, K, H+1, D)
        del states_parts
        sel_states = states_all[sel_i, sel_k]              # (N, H+1, D)
        del states_all
        sel_obs = sel_states[:, :-1, :].reshape(N * H, D)
        sel_next = sel_states[:, 1:, :].reshape(N * H, D)
        del sel_states

        act_all = np.concatenate(act_parts, axis=0)
        del act_parts
        sel_act = act_all[sel_i, sel_k].reshape(N * H, -1)
        del act_all

        rew_all = np.concatenate(rew_parts, axis=0)
        del rew_parts
        sel_rew = rew_all[sel_i, sel_k].reshape(N * H)
        del rew_all

        mask_all = np.concatenate(mask_parts, axis=0)
        del mask_parts
        sel_mask = mask_all[sel_i, sel_k].reshape(N * H)
        del mask_all

        valid_all = np.concatenate(valid_parts, axis=0)
        del valid_parts
        sel_valid = valid_all[sel_i, sel_k].reshape(N * H)
        del valid_all

        out = dict(
            observations=sel_obs,
            actions=sel_act,
            rewards=sel_rew,
            masks=sel_mask,
            next_observations=sel_next,
            rollout_valid=sel_valid,
            global_stats=dict(
                ess_traj=ess_traj,
                ess_traj_frac=ess_traj / N,
                ess_anchor=ess_anchor,
                ess_anchor_frac=ess_anchor / N,
                unique_anchor_frac=unique_anchors / N,
                frac_clipped=frac_clipped,
                v_anchor_uniform=v_anc_uniform,
                v_anchor_selected=v_anc_selected,
                v_anchor_shift=v_anc_selected - v_anc_uniform,
                u_pi_mean=float(np.mean(flat_u)),
                u_pi_p95=float(np.percentile(flat_u, 95)),
                u_pi_sel_mean=float(np.mean(flat_u[sel_flat])),
            ),
        )
        if cerr_all is not None:
            out['consistency_err_all'] = cerr_all
            out['consistency_err_sel'] = cerr_all[sel_i, sel_k]
            out['consistency_keep_rate'] = np.mean(keep_all.astype(np.float32), axis=-1)
        if v_goals is not None:
            out['value_goals'] = np.repeat(v_goals[sel_i], H, axis=0)
        if a_goals is not None:
            out['actor_goals'] = np.repeat(a_goals[sel_i], H, axis=0)
        return out

    def rollout(self, batch, rng, consistency_model=None):
        """Chunked uniform-anchor rollout interface expected by main_mbpo.py."""
        anchor_key = 'observations' if self.config['direction'] == 'forward' else 'next_observations'
        anchors = np.asarray(batch[anchor_key])
        v_goals = np.asarray(batch['value_goals']) if 'value_goals' in batch else None
        a_goals = np.asarray(batch['actor_goals']) if 'actor_goals' in batch else None
        if self.config.get('resample_scope', 'per_anchor') == 'global':
            return self._rollout_global(anchors, v_goals, a_goals, rng, consistency_model=consistency_model)
        chunk = int(self.config['rollout_chunk'])
        fwd_params, fwd_elites = consistency_model if consistency_model is not None else (None, None)
        parts = []
        for start in range(0, len(anchors), chunk):
            end = min(start + chunk, len(anchors))
            rng, chunk_rng = jax.random.split(rng)
            vg = None if v_goals is None else v_goals[start:end]
            ag = None if a_goals is None else a_goals[start:end]
            parts.append(
                self._rollout_chunk(
                    anchors[start:end], vg, ag, chunk_rng, fwd_params=fwd_params, fwd_elites=fwd_elites
                )
            )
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
            model_tx = build_model_tx(config)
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
            model_ema_params=copy.deepcopy(model_params),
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
            weight_clip_max=0.0,           # Optional AWR-style max weight clip (<=0 disables; e.g. 100.0)
            weight_mode='softmax',         # 'softmax' | 'argmax' | 'uniform'
            resample_scope='per_anchor',   # 'per_anchor' (1 per anchor) or 'global' (pooled across N x K -> implicit anchor selection)
            consistency_mode='none',       # 'none' | 'step' | 'step_mean' | 'cycle' | 'cycle_end'
            consistency_keep_frac=0.5,     # Keep top fraction of most forward-consistent candidates per anchor
            consistency_threshold=0.0,     # Optional absolute standardized NRMSE cutoff (<=0 disables)
            consistency_val_percentile=0.0,  # If >0 (e.g. 95.0), auto-calibrate threshold from real val trajectories
            consistency_cal_mode='real',   # 'real' (Method A holdout) or 'roundtrip' (Method B rev->fwd)
            consistency_eps_tol=0.0,       # Absolute noise floor eps_tol: tau = max(Q_p(cal_errs), eps_tol)
            consistency_penalty=0.0,       # Optional soft consistency penalty subtracted from U^pi (<=0 disables)
            proposal_policy='behavior',    # 'behavior' (symmetric fwd/rev) or 'policy' (forward only)
            rollout_chunk=1024,
            clip_model_reward=True,
            gc_negative=True,
            # --- Flow world model (pure ODE flow dynamics + flow rollout policy, converged recipe) ---
            dynamics_type='rcfm',          # 'rcfm' (flow matching) or 'gaussian'
            dynamics_flow_steps=10,        # Euler ODE steps per transition
            behavior_type='flow',          # 'flow' or 'gaussian'
            behavior_flow_steps=10,        # Euler ODE steps per rollout action
            behavior_time_half_dim=16,
            dynamics_hidden_dims=(512, 512, 512),
            model_layer_norm=True,
            model_normalize_obs=True,      # Standardize state inputs inside world model only
            model_lr=3e-4,
            model_lr_schedule='cosine',    # 'cosine' (warmup + cosine decay to 1%) or 'constant'
            model_warmup_steps=5000,
            model_ema_decay=0.999,         # EMA weight decay for flow world model (<=0 disables)
            model_batch_size=1024,         # Batch size during world-model pretraining
            model_train_steps=300000,      # Longer training for full convergence
            model_eval_interval=50000,     # Log val H=1..5 open-loop NRMSE every N pretrain steps
            model_holdout_size=1000,
            num_dynamics=7,
            num_elites=5,
            rcfm_hidden_dims=(512, 512, 512, 512),
            rcfm_layer_norm=True,
            rcfm_lr=3e-4,
            rcfm_grad_clip=10.0,
            rcfm_time_half_dim=16,
            obs_mean=(),
            obs_std=(),
            delta_mean=(),
            delta_std=(),
            ob_dim=ml_collections.config_dict.placeholder(int),
            action_dim=ml_collections.config_dict.placeholder(int),
        )
    )
