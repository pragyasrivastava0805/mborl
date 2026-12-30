"""MOReL (Kidambi et al., NeurIPS 2020) — Model-Based Offline Reinforcement Learning."""
import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.mb_world_model import (
    create_gaussian_model,
    gaussian_model_loss,
    predict_reward_and_mask,
    run_chunked_rollout,
    sample_gaussian_elites,
    select_gaussian_elites,
)
from agents.mopo import get_config as get_mopo_config
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCValue, LogParam

sg = lambda x: jax.lax.stop_gradient(x)


class MOReLAgent(flax.struct.PyTreeNode):
    """MOReL P-MDP agent: offline Gaussian ensemble + elite USAD HALT truncation + SAC."""

    rng: Any
    network: Any
    model: Any
    elites: Any
    usad_thresh: Any
    config: Any = nonpytree_field()

    def effective_halt_penalty(self):
        """Absorbing HALT penalty scaled below worst-case return in negative-reward MDPs."""
        if self.config.get('halt_penalty_auto', False) and self.config['gc_negative']:
            return -float(self.config.get('halt_penalty_mult', 1.0)) / (1.0 - float(self.config['discount']))
        return float(self.config['halt_penalty'])

    @staticmethod
    def batch_sizes(config):
        bs = int(config['batch_size'])
        real_bs = int(round(bs * float(config['real_ratio'])))
        fake_bs = bs - real_bs
        return real_bs, fake_bs, real_bs

    # ------------------------------------------------------------------ #
    # Phase 1: Offline World Model Pretraining & USAD Calibration
    # ------------------------------------------------------------------ #

    @jax.jit
    def update_model(self, batch):
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return gaussian_model_loss(self.model, batch, grad_params)

        new_model, info = self.model.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(model=new_model, rng=new_rng), info

    def compute_discrepancy(self, observations, actions, elites=None):
        """Max pairwise L2 ensemble mean discrepancy across elite dynamics members."""
        elites = self.elites if elites is None else elites
        means = self.model.select('dynamics')(observations, actions).mean()[elites]  # (E, B, D)
        diffs = means[:, None, :, :] - means[None, :, :, :]  # (E, E, B, D)
        return jnp.linalg.norm(diffs, axis=-1).max(axis=(0, 1))  # (B,)

    @jax.jit
    def select_elites(self, holdout_batch):
        elites, _, info = select_gaussian_elites(self.model, holdout_batch, self.config['num_elites'])
        if self.config['auto_calibrate_thresh']:
            disc_real = self.compute_discrepancy(
                holdout_batch['observations'], holdout_batch['actions'], elites=elites
            )
            usad_thresh = disc_real.mean() + self.config['morel_thresh_std_mult'] * disc_real.std()
        else:
            usad_thresh = jnp.asarray(self.config['morel_thresh'], dtype=jnp.float32)
        info['holdout/usad_thresh'] = usad_thresh
        return self.replace(elites=elites, usad_thresh=usad_thresh), info

    # ------------------------------------------------------------------ #
    # Phase 2: USAD-Truncated P-MDP Rollouts
    # ------------------------------------------------------------------ #

    @jax.jit
    def _rollout_chunk(self, batch, rng):
        H = self.config['rollout_steps']
        init_ob = batch['observations']
        batch_size = init_ob.shape[0]
        value_goals = batch['value_goals'] if 'value_goals' in batch else None

        def rollout_step(carry, _):
            ob, alive, halted, step_rng = carry
            step_rng, act_rng, dyn_rng = jax.random.split(step_rng, 3)

            action, _ = self.sample_actions(ob, value_goals, act_rng, mode='train')
            raw_next_ob = sample_gaussian_elites(self.model, self.elites, ob, action, dyn_rng)
            disc = self.compute_discrepancy(ob, action)
            unknown = (disc > self.usad_thresh).astype(jnp.float32)
            new_halted = jnp.maximum(halted, unknown)

            step_rewards, step_masks = predict_reward_and_mask(
                self.model, ob, value_goals, action, self.config['gc_negative']
            )
            next_ob = jnp.where(halted[:, None] > 0.5, ob, raw_next_ob)
            eff_halt = self.effective_halt_penalty()
            rewards = jnp.where(new_halted > 0.5, eff_halt, step_rewards)
            masks = jnp.where(new_halted > 0.5, 0.0, step_masks)
            rollout_valid = alive
            next_alive = alive * (1.0 - new_halted) * step_masks

            return (next_ob, next_alive, new_halted, step_rng), {
                'observations': ob,
                'actions': action,
                'next_observations': next_ob,
                'rewards': rewards,
                'masks': masks,
                'rollout_valid': rollout_valid,
            }

        init_carry = (
            init_ob,
            jnp.ones((batch_size,), dtype=jnp.float32),
            jnp.zeros((batch_size,), dtype=jnp.float32),
            rng,
        )
        _, rollout_data = jax.lax.scan(rollout_step, init_carry, None, length=H)
        if value_goals is not None:
            rollout_data['value_goals'] = jnp.repeat(batch['value_goals'][None], H, axis=0)
            rollout_data['actor_goals'] = jnp.repeat(batch['actor_goals'][None], H, axis=0)
        return {k: v.reshape((H * batch_size,) + v.shape[2:]) for k, v in rollout_data.items()}

    def rollout(self, batch, rng):
        return run_chunked_rollout(self._rollout_chunk, batch, rng, int(self.config.get('rollout_chunk', 5000)))

    # ------------------------------------------------------------------ #
    # Phase 3: P-MDP SAC Policy Optimization
    # ------------------------------------------------------------------ #

    def preprocess(self, real_batch, fake_batch):
        batch = {
            'observations': jnp.concatenate([real_batch['observations'], fake_batch['observations']], axis=0),
            'actions': jnp.concatenate([real_batch['actions'], fake_batch['actions']], axis=0),
            'next_observations': jnp.concatenate(
                [real_batch['next_observations'], fake_batch['next_observations']], axis=0
            ),
            'rewards': jnp.concatenate([real_batch['rewards'], fake_batch['rewards']], axis=0),
            'masks': jnp.concatenate([real_batch['masks'], fake_batch['masks']], axis=0),
        }
        if 'value_goals' in real_batch:
            batch['value_goals'] = jnp.concatenate([real_batch['value_goals'], fake_batch['value_goals']], axis=0)
            batch['actor_goals'] = jnp.concatenate([real_batch['actor_goals'], fake_batch['actor_goals']], axis=0)
        else:
            batch['value_goals'] = None
            batch['actor_goals'] = None
        return batch

    def actor_loss(self, batch, grad_params, rng):
        dist = self.network.select('actor')(batch['observations'], goals=batch['actor_goals'], params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        qs = self.network.select('critic')(batch['observations'], batch['actor_goals'], actions)
        q = qs.min(axis=0) if self.config['q_agg'] == 'min' else qs.mean(axis=0)
        lam = self.network.select('lam')()
        actor_loss = (sg(lam) * log_probs - q).mean()

        lam_val = self.network.select('lam')(params=grad_params)
        entropy = -sg(log_probs).mean()
        lam_loss = (lam_val * (entropy - self.config['target_entropy'])).mean()
        return actor_loss + lam_loss, {
            'actor_loss': actor_loss,
            'lam_loss': lam_loss,
            'lam': lam_val,
            'entropy': entropy,
            'q_mean': q.mean(),
        }

    def critic_loss(self, batch, grad_params, rng):
        next_dist = self.network.select('actor')(batch['next_observations'], goals=batch['value_goals'])
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=rng)
        next_qs = self.network.select('target_critic')(
            batch['next_observations'], goals=batch['value_goals'], actions=next_actions
        )
        next_q = next_qs.min(axis=0) if self.config['q_agg'] == 'min' else next_qs.mean(axis=0)
        if self.config['backup_entropy']:
            next_q = next_q - self.network.select('lam')() * next_log_probs
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        if self.config['gc_negative']:
            v_min = -1.0 / (1.0 - self.config['discount'])
            q_lo = jnp.minimum(v_min, self.effective_halt_penalty())
            target_q = jnp.clip(target_q, q_lo, 0.0)
        elif batch['value_goals'] is not None:
            target_q = jnp.clip(target_q, 0.0, 1.0)
        target_q = sg(target_q)

        qs = self.network.select('critic')(
            batch['observations'], goals=batch['value_goals'], actions=batch['actions'], params=grad_params
        )
        critic_loss = jnp.square(qs - target_q).mean()
        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': qs.mean(),
            'q_max': qs.max(),
            'q_min': qs.min(),
        }

    @jax.jit
    def total_loss(self, real_batch, fake_batch, grad_params=None, rng=None):
        rng = self.rng if rng is None else rng
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        batch = self.preprocess(real_batch, fake_batch)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        info = {'usad/thresh': self.usad_thresh}
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        info.update({f'critic/{k}': v for k, v in critic_info.items()})
        return actor_loss + critic_loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1.0 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, real_batch, fake_batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(real_batch, fake_batch, grad_params, rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        return self.replace(network=new_network, rng=new_rng), info

    @partial(jax.jit, static_argnames=['mode'])
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0, mode='test'):
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        if mode == 'train':
            return dist.sample_and_log_prob(seed=seed)
        return jnp.clip(dist.mode(), -1.0, 1.0), {}

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng, model_rng = jax.random.split(rng, 3)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        ex_goals = example_batch['value_goals'] if 'value_goals' in example_batch else None
        ob_dim = ex_observations.shape[-1]
        action_dim = ex_actions.shape[-1]
        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * action_dim

        critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=config['state_dependent_std'],
            const_std=False,
            final_fc_init_scale=config['actor_fc_scale'],
        )
        network_info = dict(
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
            lam=(LogParam(), ()),
        )
        network_def = ModuleDict({k: v[0] for k, v in network_info.items()})
        network_params = network_def.init(init_rng, **{k: v[1] for k, v in network_info.items()})['params']
        network_params['modules_target_critic'] = network_params['modules_critic']
        network = TrainState.create(network_def, network_params, tx=optax.adam(learning_rate=config['lr']))

        model, elites = create_gaussian_model(model_rng, ex_observations, ex_goals, ex_actions, config)
        usad_thresh = jnp.asarray(config['morel_thresh'], dtype=jnp.float32)

        config['ob_dim'] = ob_dim
        config['action_dim'] = action_dim
        return cls(
            rng=rng,
            network=network,
            model=model,
            elites=elites,
            usad_thresh=usad_thresh,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = get_mopo_config()
    config.agent_name = 'morel'
    config.beta = 0.0
    config.morel_thresh = 0.5
    config.morel_thresh_std_mult = 1.5
    config.auto_calibrate_thresh = True
    config.halt_penalty = -1.0
    config.halt_penalty_auto = True
    config.halt_penalty_mult = 1.0
    return config
