"""Shared 7-member Gaussian ensemble world model for standard MB offline RL baselines
(MOPO, MOReL, COMBO, MOBILE).

Keeping one canonical `model` ModuleDict (`dynamics`, `success`, `reward`) + `elites`
guarantees that a single pretrained Gaussian ensemble per environment can be restored
cleanly into MOPO, MOReL, COMBO, and MOBILE via `--restore_model_only=True`.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from utils.flax_utils import ModuleDict, TrainState
from utils.networks import Dynamics, GCValue


def bce_loss(pred_logit, target):
    log_pred = jax.nn.log_sigmoid(pred_logit)
    log_not_pred = jax.nn.log_sigmoid(-pred_logit)
    return -(log_pred * target + log_not_pred * (1.0 - target))


def create_gaussian_model(model_rng, ex_observations, ex_goals, ex_actions, config):
    """Initialize a probabilistic Gaussian dynamics ensemble + reward & termination heads."""
    ob_dim = ex_observations.shape[-1]
    dynamics_def = Dynamics(
        hidden_dims=config['dynamics_hidden_dims'],
        output_dim=ob_dim,
        layer_norm=config['model_layer_norm'],
        num_ensembles=config['num_dynamics'],
        stochastic=True,
    )
    success_def = GCValue(
        hidden_dims=config['dynamics_hidden_dims'],
        layer_norm=config['model_layer_norm'],
        num_ensembles=1,
    )
    reward_def = GCValue(
        hidden_dims=config['dynamics_hidden_dims'],
        layer_norm=config['model_layer_norm'],
        num_ensembles=1,
    )
    model_info = dict(
        dynamics=(dynamics_def, (ex_observations, ex_actions)),
        success=(success_def, (ex_observations, ex_goals, ex_actions)),
        reward=(reward_def, (ex_observations, ex_goals, ex_actions)),
    )
    model_def = ModuleDict({k: v[0] for k, v in model_info.items()})
    model_params = model_def.init(model_rng, **{k: v[1] for k, v in model_info.items()})['params']
    model_tx = optax.adam(learning_rate=config['model_lr'])
    model = TrainState.create(model_def, model_params, tx=model_tx)
    elites = jnp.arange(config['num_elites'], dtype=jnp.int32)
    return model, elites


def gaussian_model_loss(model, batch, grad_params):
    """Negative log-likelihood for Gaussian dynamics + BCE termination + MSE reward."""
    goals = batch['value_goals'] if 'value_goals' in batch else None
    dist = model.select('dynamics')(batch['observations'], batch['actions'], params=grad_params)
    dynamics_loss = -dist.log_prob(batch['next_observations'][None]).mean()
    dynamics_mse = jnp.square(dist.mean() - batch['next_observations'][None]).mean()

    succ_logit = model.select('success')(batch['observations'], goals, batch['actions'], params=grad_params)
    success = jax.nn.sigmoid(succ_logit)
    success_loss = bce_loss(succ_logit, 1.0 - batch['masks']).mean()

    rewards = model.select('reward')(batch['observations'], goals, batch['actions'], params=grad_params)
    reward_loss = jnp.square(rewards - batch['rewards']).mean()

    loss = dynamics_loss + success_loss + reward_loss
    return loss, {
        'dynamics/dynamics_loss': dynamics_loss,
        'dynamics/dynamics_mse': dynamics_mse,
        'success/success_loss': success_loss,
        'success/success_mean': success.mean(),
        'reward/reward_loss': reward_loss,
        'reward/reward_mean': rewards.mean(),
    }


def select_gaussian_elites(model, holdout_batch, num_elites):
    """Select top `num_elites` dynamics members by held-out mean squared error."""
    dist = model.select('dynamics')(holdout_batch['observations'], holdout_batch['actions'])
    member_mse = jnp.square(dist.mean() - holdout_batch['next_observations'][None]).mean(axis=(1, 2))
    elites = jnp.argsort(member_mse)[:num_elites]
    _, model_info = gaussian_model_loss(model, holdout_batch, None)
    info = {f'holdout/{k}': v for k, v in model_info.items()}
    info['holdout/elite_mse'] = member_mse[elites].mean()
    return elites, member_mse, info


def sample_gaussian_elites(model, elites, observations, actions, seed):
    """Sample next observations from a uniformly chosen elite ensemble member per state."""
    dyn_rng, member_rng = jax.random.split(seed)
    next_obs = model.select('dynamics')(observations, actions).sample(seed=dyn_rng)
    member = elites[jax.random.randint(member_rng, (next_obs.shape[1],), 0, elites.shape[0])]
    return next_obs[member, jnp.arange(next_obs.shape[1])]


def predict_reward_and_mask(model, observations, goals, actions, gc_negative):
    """Predict step reward and continuation mask (1 - done) for rollout transitions."""
    succ_logit = model.select('success')(observations, goals, actions)
    success = (jax.nn.sigmoid(succ_logit) > 0.5).astype(jnp.float32)
    if goals is not None:
        rewards = success - (1.0 if gc_negative else 0.0)
    else:
        rewards = model.select('reward')(observations, None, actions)
    return rewards, 1.0 - success


def run_chunked_rollout(rollout_chunk_fn, batch, rng, chunk_size=5000):
    """Execute a jitted rollout in fixed-size anchor chunks to bound peak GPU VRAM."""
    n = batch['observations'].shape[0]
    if chunk_size <= 0 or n <= chunk_size:
        return rollout_chunk_fn(batch, rng)
    chunks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        rng, sub_rng = jax.random.split(rng)
        sub_batch = {k: v[start:end] for k, v in batch.items()}
        chunks.append(jax.device_get(rollout_chunk_fn(sub_batch, sub_rng)))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
