"""COMBO (Yu et al., NeurIPS 2021) — Conservative Offline Model-Based Policy Optimization."""
import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax

from agents.mb_world_model import (
    create_gaussian_model,
    gaussian_model_loss,
    predict_reward_and_mask,
    run_chunked_rollout,
    sample_gaussian_elites,
    select_gaussian_elites,
)
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCValue, LogParam

sg = lambda x: jax.lax.stop_gradient(x)


def _concat(*arrays):
    present = [a for a in arrays if a is not None]
    return present[0] if len(present) == 1 else jnp.concatenate(present, axis=0)


def log_partition(rand_qs, pi_qs, pi_log_probs, action_dim):
    """Importance-sampled log-partition estimate log E_{a ~ Unif[-1,1]^d}[exp(Q(s, a))]."""
    rand_log_density = -action_dim * np.log(2.0)
    combined = jnp.concatenate([rand_qs - rand_log_density, pi_qs - pi_log_probs[None]], axis=-1)
    return jax.scipy.special.logsumexp(combined, axis=-1) - jnp.log(combined.shape[-1])


class COMBOAgent(flax.struct.PyTreeNode):
    """Standard Gaussian COMBO: offline ensemble + CQL conservative critic on real/model states + SAC."""

    rng: Any
    network: Any
    model: Any
    elites: Any
    config: Any = nonpytree_field()

    @staticmethod
    def batch_sizes(config):
        bs = int(config['batch_size'])
        real_bs = int(round(bs * float(config['real_ratio'])))
        fake_bs = bs - real_bs
        data_bs = max(real_bs, int(round(bs * float(config['data_batch_ratio']))))
        return real_bs, fake_bs, data_bs

    def split_batches(self, real_batch, fake_batch):
        real_bs, fake_bs, _ = self.batch_sizes(self.config)
        df_real = jax.tree_util.tree_map(lambda x: x[:real_bs], real_batch) if real_bs > 0 else None
        df_fake = fake_batch if (fake_bs > 0 and fake_batch is not None) else None
        return df_real, df_fake

    # ------------------------------------------------------------------ #
    # Phase 1: Offline World Model Pretraining
    # ------------------------------------------------------------------ #

    @jax.jit
    def update_model(self, batch):
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return gaussian_model_loss(self.model, batch, grad_params)

        new_model, info = self.model.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(model=new_model, rng=new_rng), info

    @jax.jit
    def select_elites(self, holdout_batch):
        elites, _, info = select_gaussian_elites(self.model, holdout_batch, self.config['num_elites'])
        return self.replace(elites=elites), info

    # ------------------------------------------------------------------ #
    # Phase 2: Forward Model Rollouts
    # ------------------------------------------------------------------ #

    @jax.jit
    def _rollout_chunk(self, batch, rng):
        H = self.config['rollout_steps']
        init_ob = batch['observations']
        value_goals = batch['value_goals'] if 'value_goals' in batch else None

        def rollout_step(carry, _):
            ob, step_rng = carry
            step_rng, act_rng, dyn_rng = jax.random.split(step_rng, 3)
            action, _ = self.sample_actions(ob, value_goals, act_rng, mode='train')
            next_ob = sample_gaussian_elites(self.model, self.elites, ob, action, dyn_rng)
            rewards, masks = predict_reward_and_mask(
                self.model, ob, value_goals, action, self.config['gc_negative']
            )
            return (next_ob, step_rng), {
                'observations': ob,
                'actions': action,
                'next_observations': next_ob,
                'rewards': rewards,
                'masks': masks,
            }

        _, rollout_data = jax.lax.scan(rollout_step, (init_ob, rng), None, length=H)
        if value_goals is not None:
            rollout_data['value_goals'] = jnp.repeat(batch['value_goals'][None], H, axis=0)
            rollout_data['actor_goals'] = jnp.repeat(batch['actor_goals'][None], H, axis=0)
        return {k: v.reshape((H * init_ob.shape[0],) + v.shape[2:]) for k, v in rollout_data.items()}

    def rollout(self, batch, rng):
        return run_chunked_rollout(self._rollout_chunk, batch, rng, int(self.config.get('rollout_chunk', 5000)))

    # ------------------------------------------------------------------ #
    # Phase 3: Conservative Policy Evaluation & SAC Improvement
    # ------------------------------------------------------------------ #

    @staticmethod
    def aggregate(qs, mode):
        return qs.min(axis=0) if mode == 'min' else qs.mean(axis=0)

    def critic_loss(self, real_batch, fake_batch, grad_params, rng):
        gc = 'value_goals' in real_batch
        df_real, df_fake = self.split_batches(real_batch, fake_batch)
        n_df_real = 0 if df_real is None else df_real['observations'].shape[0]
        get = lambda k: _concat(*(None if b is None else b[k] for b in (df_real, df_fake)))
        obs, actions, next_obs = get('observations'), get('actions'), get('next_observations')
        rewards, masks = get('rewards'), get('masks')
        value_goals = get('value_goals') if gc else None

        next_rng, rand_rng, pi_rng = jax.random.split(rng, 3)
        next_dist = self.network.select('actor')(next_obs, goals=value_goals)
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=next_rng)
        next_qs = self.network.select('target_critic')(next_obs, goals=value_goals, actions=next_actions)
        next_q = self.aggregate(next_qs, self.config['q_agg'])
        if self.config['backup_entropy']:
            next_q = next_q - self.network.select('lam')() * next_log_probs
        target_q = rewards + self.config['discount'] * masks * next_q
        if self.config['gc_negative']:
            target_q = jnp.clip(target_q, -1.0 / (1.0 - self.config['discount']), 0.0)
        elif gc:
            target_q = jnp.clip(target_q, 0.0, 1.0)
        target_q = sg(target_q)

        qs = self.network.select('critic')(obs, goals=value_goals, actions=actions, params=grad_params)
        td_loss = 0.5 * jnp.square(qs - target_q).mean(axis=1)

        # Conservative regularizer: push down on rho(s) x soft-max actions, push up on real dataset pairs.
        if self.config['conservative_states'] == 'model' and df_fake is not None:
            cons_obs = df_fake['observations']
            cons_goals = df_fake['value_goals'] if gc else None
        elif self.config['conservative_states'] == 'real':
            cons_obs = real_batch['observations']
            cons_goals = real_batch['value_goals'] if gc else None
        else:
            cons_obs = obs
            cons_goals = value_goals

        num_states = cons_obs.shape[0]
        n = self.config['num_samples']
        action_dim = self.config['action_dim']
        rep_obs = jnp.repeat(cons_obs, n, axis=0)
        rep_goals = jnp.repeat(cons_goals, n, axis=0) if gc else None

        rand_actions = jax.random.uniform(rand_rng, (num_states * n, action_dim), minval=-1.0, maxval=1.0)
        pi_dist = self.network.select('actor')(rep_obs, goals=rep_goals)
        pi_actions, pi_log_probs = pi_dist.sample_and_log_prob(seed=pi_rng)
        pi_actions, pi_log_probs = sg(pi_actions), sg(pi_log_probs)

        rand_qs = self.network.select('critic')(rep_obs, goals=rep_goals, actions=rand_actions, params=grad_params)
        pi_qs = self.network.select('critic')(rep_obs, goals=rep_goals, actions=pi_actions, params=grad_params)
        num_qs = rand_qs.shape[0]
        log_z = log_partition(
            rand_qs.reshape(num_qs, num_states, n),
            pi_qs.reshape(num_qs, num_states, n),
            pi_log_probs.reshape(num_states, n),
            action_dim,
        )
        cons_pos = log_z.mean(axis=1)
        if n_df_real > 0 and n_df_real == real_batch['observations'].shape[0]:
            q_data = qs[:, :n_df_real]
        else:
            q_data = self.network.select('critic')(
                real_batch['observations'],
                goals=real_batch['value_goals'] if gc else None,
                actions=real_batch['actions'],
                params=grad_params,
            )
        cons_neg = q_data.mean(axis=1)
        regularizer = cons_pos - cons_neg
        critic_loss = (td_loss + self.config['beta'] * regularizer).sum()

        return critic_loss, {
            'critic_loss': critic_loss,
            'td_loss': td_loss.mean(),
            'conservative_loss': self.config['beta'] * regularizer.mean(),
            'q_data_mean': q_data.mean(),
            'q_max': qs.max(),
            'q_min': qs.min(),
        }

    def actor_loss(self, real_batch, fake_batch, grad_params, rng):
        gc = 'actor_goals' in real_batch
        df_real, df_fake = self.split_batches(real_batch, fake_batch)
        get = lambda k: _concat(*(None if b is None else b[k] for b in (df_real, df_fake)))
        obs = get('observations')
        actor_goals = get('actor_goals') if gc else None

        dist = self.network.select('actor')(obs, goals=actor_goals, params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        qs = self.network.select('critic')(obs, goals=actor_goals, actions=actions)
        q = self.aggregate(qs, self.config['actor_q_agg'])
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

    @jax.jit
    def total_loss(self, real_batch, fake_batch, grad_params=None, rng=None):
        rng = self.rng if rng is None else rng
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        critic_loss, critic_info = self.critic_loss(real_batch, fake_batch, grad_params, critic_rng)
        actor_loss, actor_info = self.actor_loss(real_batch, fake_batch, grad_params, actor_rng)
        info = {}
        info.update({f'critic/{k}': v for k, v in critic_info.items()})
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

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
        lr_labels = {
            'modules_actor': 'actor',
            'modules_critic': 'critic',
            'modules_lam': 'lam',
            'modules_target_critic': 'frozen',
        }
        actor_lr = float(config.get('actor_lr', config['lr']))
        critic_lr = float(config.get('critic_lr', config['lr']))
        alpha_lr = float(config.get('alpha_lr', config['lr']))
        network_tx = optax.multi_transform(
            {
                'actor': optax.adam(learning_rate=actor_lr),
                'critic': optax.adam(learning_rate=critic_lr),
                'lam': optax.adam(learning_rate=alpha_lr),
                'frozen': optax.set_to_zero(),
            },
            lambda params: {k: jax.tree_util.tree_map(lambda _: lr_labels[k], v) for k, v in params.items()},
        )
        network = TrainState.create(network_def, network_params, tx=network_tx)

        model, elites = create_gaussian_model(model_rng, ex_observations, ex_goals, ex_actions, config)

        config['ob_dim'] = ob_dim
        config['action_dim'] = action_dim
        return cls(rng=rng, network=network, model=model, elites=elites, config=flax.core.FrozenDict(**config))


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='combo',
            lr=3e-4,
            actor_lr=1e-4,
            critic_lr=3e-4,
            alpha_lr=3e-4,
            model_lr=3e-4,
            batch_size=1024,
            real_ratio=0.9,
            data_batch_ratio=0.5,
            conservative_states='mixed',
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            dynamics_hidden_dims=(512, 512, 512, 512),
            layer_norm=True,
            model_layer_norm=True,
            discount=0.99,
            tau=0.005,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            backup_entropy=False,
            tanh_squash=True,
            state_dependent_std=True,
            actor_fc_scale=0.01,
            num_qs=2,
            num_dynamics=7,
            num_elites=5,
            model_train_steps=200000,
            model_holdout_size=1000,
            q_agg='min',
            actor_q_agg='mean',
            num_samples=10,
            ob_dim=ml_collections.config_dict.placeholder(int),
            action_dim=ml_collections.config_dict.placeholder(int),
            rollout_steps=1,
            rollout_chunk=5000,
            beta=1.0,
            dataset_class='CDataset',
            gc_negative=True,
        )
    )
