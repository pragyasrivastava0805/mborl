from functools import partial
from typing import Any, Callable, Optional, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import TrainState, nonpytree_field

xavier_init = nn.initializers.xavier_uniform


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


def vp_beta_schedule(timesteps: int) -> jnp.ndarray:
    t = jnp.arange(1, timesteps + 1)
    b_max = 10.0
    b_min = 0.1
    alpha = jnp.exp(-b_min / timesteps - 0.5 * (b_max - b_min) * (2 * t - 1) / (timesteps**2))
    return 1.0 - alpha


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> jnp.ndarray:
    steps = timesteps + 1
    t = jnp.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = jnp.cos((t + s) / (1 + s) * jnp.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return jnp.clip(betas, 0.0, 0.999)


def expectile_loss(diff, expectile=0.7):
    weight = jnp.where(diff > 0, expectile, 1.0 - expectile)
    return weight * (diff**2)


class FourierFeatures(nn.Module):
    output_size: int
    learnable: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        if self.learnable:
            w = self.param(
                'kernel',
                nn.initializers.normal(0.2),
                (self.output_size // 2, x.shape[-1]),
                jnp.float32,
            )
            f = 2.0 * jnp.pi * x @ w.T
        else:
            half_dim = self.output_size // 2
            f = jnp.log(10000.0) / (half_dim - 1)
            f = jnp.exp(jnp.arange(half_dim) * -f)
            f = x * f
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)


class IDQLMLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable = nn.relu
    activate_final: bool = False
    use_layer_norm: bool = False
    dropout_rate: Optional[float] = None

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        if self.use_layer_norm:
            x = nn.LayerNorm()(x)
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=xavier_init())(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                if self.dropout_rate is not None and self.dropout_rate > 0.0:
                    x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not training)
                x = self.activations(x)
        return x


class MLPResNetBlock(nn.Module):
    """Official IDQL MLPResNet block ([256, 1024, 256] when features=256)."""

    features: int
    act: Callable = mish
    dropout_rate: Optional[float] = 0.1
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        residual = x
        if self.dropout_rate is not None and self.dropout_rate > 0.0:
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not training)
        if self.use_layer_norm:
            x = nn.LayerNorm()(x)
        x = nn.Dense(self.features * 4)(x)
        x = self.act(x)
        x = nn.Dense(self.features)(x)
        if residual.shape != x.shape:
            residual = nn.Dense(self.features)(residual)
        return residual + x


class MLPResNet(nn.Module):
    num_blocks: int
    out_dim: int
    dropout_rate: Optional[float] = 0.1
    use_layer_norm: bool = True
    hidden_dim: int = 256
    activations: Callable = mish

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        x = nn.Dense(self.hidden_dim, kernel_init=xavier_init())(x)
        for _ in range(self.num_blocks):
            x = MLPResNetBlock(
                self.hidden_dim,
                act=self.activations,
                use_layer_norm=self.use_layer_norm,
                dropout_rate=self.dropout_rate,
            )(x, training=training)
        x = self.activations(x)
        x = nn.Dense(self.out_dim, kernel_init=xavier_init())(x)
        return x


class DDPMScoreNet(nn.Module):
    action_dim: int
    time_dim: int = 64
    num_blocks: int = 3
    hidden_dim: int = 256
    dropout_rate: Optional[float] = 0.1
    use_layer_norm: bool = True

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        time: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        t_ff = FourierFeatures(output_size=self.time_dim, learnable=True)(time)
        cond = IDQLMLP(hidden_dims=(128, 128), activations=mish, activate_final=False)(t_ff, training=training)
        reverse_input = jnp.concatenate([actions, observations, cond], axis=-1)
        return MLPResNet(
            num_blocks=self.num_blocks,
            out_dim=self.action_dim,
            dropout_rate=self.dropout_rate,
            use_layer_norm=self.use_layer_norm,
            hidden_dim=self.hidden_dim,
            activations=mish,
        )(reverse_input, training=training)


class IDQLValueNet(nn.Module):
    hidden_dims: Sequence[int]
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        x = IDQLMLP(hidden_dims=self.hidden_dims, activations=nn.relu, activate_final=True, use_layer_norm=self.use_layer_norm)(observations)
        return nn.Dense(1, kernel_init=xavier_init())(x).squeeze(-1)


class IDQLCriticNet(nn.Module):
    hidden_dims: Sequence[int]
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([observations, actions], axis=-1)
        x = IDQLMLP(hidden_dims=self.hidden_dims, activations=nn.relu, activate_final=True, use_layer_norm=self.use_layer_norm)(x)
        return nn.Dense(1, kernel_init=xavier_init())(x).squeeze(-1)


class IDQLCriticEnsemble(nn.Module):
    hidden_dims: Sequence[int]
    num_qs: int = 2
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        vmap_critic = nn.vmap(
            IDQLCriticNet,
            variable_axes={'params': 0},
            split_rngs={'params': True},
            in_axes=None,
            out_axes=0,
            axis_size=self.num_qs,
        )
        return vmap_critic(hidden_dims=self.hidden_dims, use_layer_norm=self.use_layer_norm)(observations, actions)


class IDQLAgent(flax.struct.PyTreeNode):
    """Implicit Diffusion Q-Learning (IDQL; Hansen-Estruch et al., 2023).

    Matches official philippe-eecs/IDQL and FQL paper Appendix E.2 / Table 6:
    - Behavioral DDPM policy: 3-block LN-ResNet [256, 1024, 256], Mish, dropout 0.1,
      VP beta schedule, T=5 steps, AdamW + cosine decay over 3M actor steps, EMA tau=0.001.
    - Value & Critic: [512, 512] ReLU MLPs (2 Qs), expectile=0.7 for OGBench locomotion,
      Adam 3e-4, target critic EMA tau=0.005.
    - 2:1 actor-to-critic update ratio (batch_size=512 split into two 256-sample actor steps
      and one 256-sample value/critic step per main.py iteration, so 1.5M main.py steps =
      3M actor steps and 1.5M value/critic steps).
    - Test-time rejection sampling: N=32 DDPM samples from EMA actor, argmax over target Q min.
    """

    rng: Any
    score_model: TrainState
    target_score_model: TrainState
    critic: TrainState
    target_critic: TrainState
    value: TrainState
    betas: jnp.ndarray
    alphas: jnp.ndarray
    alpha_hats: jnp.ndarray
    config: Any = nonpytree_field()

    def _slice_batch(self, batch, start: int, end: int):
        return {k: v[start:end] for k, v in batch.items()}

    def _update_v(self, batch):
        qs = self.target_critic(batch['observations'], batch['actions'])
        q = qs.min(axis=0)

        def value_loss_fn(value_params):
            v = self.value(batch['observations'], params=value_params)
            v_loss = expectile_loss(q - v, self.config['expectile']).mean()
            return v_loss, {'value/value_loss': v_loss, 'value/v_mean': v.mean()}

        new_value, info = self.value.apply_loss_fn(loss_fn=value_loss_fn)
        return self.replace(value=new_value), info

    def _update_q(self, batch):
        next_v = self.value(batch['next_observations'])
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v

        def critic_loss_fn(critic_params):
            qs = self.critic(batch['observations'], batch['actions'], params=critic_params)
            c_loss = ((qs - target_q) ** 2).mean()
            return c_loss, {'critic/critic_loss': c_loss, 'critic/q_mean': qs.mean()}

        new_critic, info = self.critic.apply_loss_fn(loss_fn=critic_loss_fn)
        new_target_params = optax.incremental_update(new_critic.params, self.target_critic.params, self.config['tau'])
        new_target_critic = self.target_critic.replace(params=new_target_params)
        return self.replace(critic=new_critic, target_critic=new_target_critic), info

    def _update_actor(self, batch, rng):
        bs = batch['actions'].shape[0]
        act_dim = self.config['action_dim']
        T = self.config['T']

        t_key, noise_key, drop_key = jax.random.split(rng, 3)
        time = jax.random.randint(t_key, (bs,), 0, T)
        noise = jax.random.normal(noise_key, (bs, act_dim))

        alpha_hats = self.alpha_hats[time]
        time_in = jnp.expand_dims(time, axis=1)
        alpha_1 = jnp.expand_dims(jnp.sqrt(alpha_hats), axis=1)
        alpha_2 = jnp.expand_dims(jnp.sqrt(1.0 - alpha_hats), axis=1)
        noisy_actions = alpha_1 * batch['actions'] + alpha_2 * noise

        def actor_loss_fn(score_params):
            eps_pred = self.score_model(
                batch['observations'],
                noisy_actions,
                time_in,
                params=score_params,
                rngs={'dropout': drop_key},
                training=True,
            )
            a_loss = (((eps_pred - noise) ** 2).sum(axis=-1)).mean()
            return a_loss, {'actor/actor_loss': a_loss}

        new_score, info = self.score_model.apply_loss_fn(loss_fn=actor_loss_fn)
        new_target_params = optax.incremental_update(
            new_score.params, self.target_score_model.params, self.config['actor_tau']
        )
        new_target_score = self.target_score_model.replace(params=new_target_params)
        return self.replace(score_model=new_score, target_score_model=new_target_score), info

    @jax.jit
    def total_loss(self, batch, grad_params=None, rng=None):
        """Compute validation losses without updating parameters."""
        rng = rng if rng is not None else self.rng
        bs = batch['actions'].shape[0]
        act_dim = self.config['action_dim']
        T = self.config['T']

        t_key, noise_key = jax.random.split(rng, 2)
        time = jax.random.randint(t_key, (bs,), 0, T)
        noise = jax.random.normal(noise_key, (bs, act_dim))
        alpha_hats = self.alpha_hats[time]
        noisy_actions = (
            jnp.expand_dims(jnp.sqrt(alpha_hats), axis=1) * batch['actions']
            + jnp.expand_dims(jnp.sqrt(1.0 - alpha_hats), axis=1) * noise
        )
        eps_pred = self.target_score_model(
            batch['observations'], noisy_actions, jnp.expand_dims(time, axis=1), training=False
        )
        actor_loss = (((eps_pred - noise) ** 2).sum(axis=-1)).mean()

        qs = self.target_critic(batch['observations'], batch['actions'])
        q = qs.min(axis=0)
        v = self.value(batch['observations'])
        value_loss = expectile_loss(q - v, self.config['expectile']).mean()

        next_v = self.value(batch['next_observations'])
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v
        critic_loss = ((self.critic(batch['observations'], batch['actions']) - target_q) ** 2).mean()

        total = actor_loss + value_loss + critic_loss
        return total, {
            'actor/actor_loss': actor_loss,
            'value/value_loss': value_loss,
            'critic/critic_loss': critic_loss,
        }

    @jax.jit
    def update(self, batch):
        """Perform 2 actor updates + 1 value/critic update (matching official IDQL 3M:1.5M ratio)."""
        new_rng, a_rng1, a_rng2 = jax.random.split(self.rng, 3)
        bs = batch['actions'].shape[0]
        half = bs // 2

        if self.config['actor_steps_per_critic'] == 2 and half > 0:
            batch1 = self._slice_batch(batch, 0, half)
            batch2 = self._slice_batch(batch, half, 2 * half)
            agent, a_info1 = self._update_actor(batch1, a_rng1)
            agent, a_info2 = agent._update_actor(batch2, a_rng2)
            agent, v_info = agent._update_v(batch1)
            agent, c_info = agent._update_q(batch1)
            a_info = {k: 0.5 * (a_info1[k] + a_info2[k]) for k in a_info1}
        else:
            agent, a_info = self._update_actor(batch, a_rng1)
            agent, v_info = agent._update_v(batch)
            agent, c_info = agent._update_q(batch)

        info = {**a_info, **v_info, **c_info}
        return agent.replace(rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample N actions with DDPM from target_score_model and pick argmax target_critic Q."""
        N = self.config['N']
        T = self.config['T']
        act_dim = self.config['action_dim']
        ddpm_temp = self.config['ddpm_temperature']
        clip_sampler = self.config['clip_sampler']

        obs_rep = jnp.repeat(jnp.expand_dims(observations, axis=0), N, axis=0)

        def step_fn(carry, time):
            current_x, rng = carry
            input_time = jnp.full((N, 1), time, dtype=jnp.int32)
            eps_pred = self.target_score_model(obs_rep, current_x, input_time, training=False)

            alpha_1 = 1.0 / jnp.sqrt(self.alphas[time])
            alpha_2 = (1.0 - self.alphas[time]) / jnp.sqrt(1.0 - self.alpha_hats[time])
            current_x = alpha_1 * (current_x - alpha_2 * eps_pred)

            rng, z_key = jax.random.split(rng)
            z = jax.random.normal(z_key, shape=(N, act_dim))
            current_x = current_x + (time > 0) * (jnp.sqrt(self.betas[time]) * ddpm_temp * z)
            if clip_sampler:
                current_x = jnp.clip(current_x, -1.0, 1.0)
            return (current_x, rng), ()

        init_key, rng = jax.random.split(seed)
        x_init = jax.random.normal(init_key, (N, act_dim))
        (actions, _), () = jax.lax.scan(step_fn, (x_init, rng), jnp.arange(T - 1, -1, -1))
        actions = jnp.clip(actions, -1.0, 1.0)

        qs = self.target_critic(obs_rep, actions).min(axis=0)
        best_action = actions[jnp.argmax(qs)]
        return best_action, {}

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key, value_key = jax.random.split(rng, 4)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        action_dim = ex_actions.shape[-1]
        ex_time = jnp.zeros((ex_observations.shape[0], 1), dtype=jnp.int32)

        score_def = DDPMScoreNet(
            action_dim=action_dim,
            time_dim=config['time_dim'],
            num_blocks=config['actor_num_blocks'],
            hidden_dim=config['actor_hidden_dim'],
            dropout_rate=config['actor_dropout_rate'],
            use_layer_norm=config['actor_layer_norm'],
        )
        score_params = score_def.init(actor_key, ex_observations, ex_actions, ex_time, training=False)['params']
        actor_lr = (
            optax.cosine_decay_schedule(config['actor_lr'], config['decay_steps'])
            if config['decay_steps'] is not None
            else config['actor_lr']
        )
        score_model = TrainState.create(score_def, score_params, tx=optax.adamw(learning_rate=actor_lr))
        target_score_model = TrainState.create(score_def, score_params, tx=None)

        critic_def = IDQLCriticEnsemble(
            hidden_dims=config['critic_hidden_dims'],
            num_qs=config['num_qs'],
            use_layer_norm=config['value_layer_norm'],
        )
        critic_params = critic_def.init(critic_key, ex_observations, ex_actions)['params']
        critic = TrainState.create(critic_def, critic_params, tx=optax.adam(learning_rate=config['critic_lr']))
        target_critic = TrainState.create(critic_def, critic_params, tx=None)

        value_def = IDQLValueNet(
            hidden_dims=config['value_hidden_dims'],
            use_layer_norm=config['value_layer_norm'],
        )
        value_params = value_def.init(value_key, ex_observations)['params']
        value = TrainState.create(value_def, value_params, tx=optax.adam(learning_rate=config['value_lr']))

        T = config['T']
        if config['beta_schedule'] == 'vp':
            betas = vp_beta_schedule(T)
        elif config['beta_schedule'] == 'cosine':
            betas = cosine_beta_schedule(T)
        elif config['beta_schedule'] == 'linear':
            betas = jnp.linspace(1e-4, 2e-2, T)
        else:
            raise ValueError(f"Invalid beta_schedule: {config['beta_schedule']}")
        alphas = 1.0 - betas
        alpha_hats = jnp.cumprod(alphas)

        config['action_dim'] = action_dim
        return cls(
            rng=rng,
            score_model=score_model,
            target_score_model=target_score_model,
            critic=critic,
            target_critic=target_critic,
            value=value,
            betas=betas,
            alphas=alphas,
            alpha_hats=alpha_hats,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='idql',
            action_dim=ml_collections.config_dict.placeholder(int),
            batch_size=512,  # Split into 2x256 actor updates + 1x256 critic/value update per step
            actor_steps_per_critic=2,
            actor_lr=3e-4,
            critic_lr=3e-4,
            value_lr=3e-4,
            decay_steps=3000000,
            actor_hidden_dim=256,
            actor_num_blocks=3,
            actor_dropout_rate=0.1,
            actor_layer_norm=True,
            critic_hidden_dims=(512, 512),
            value_hidden_dims=(512, 512),
            value_layer_norm=False,
            num_qs=2,
            discount=0.99,
            tau=0.005,
            actor_tau=0.001,
            expectile=0.7,
            T=5,
            time_dim=64,
            N=32,
            beta_schedule='vp',
            ddpm_temperature=1.0,
            clip_sampler=True,
            dataset_class='CDataset',
        )
    )
    return config
