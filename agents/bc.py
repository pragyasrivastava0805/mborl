from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor


class BCAgent(flax.struct.PyTreeNode):
    """Behavioral Cloning (BC) baseline agent matching IQL actor architecture."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute maximum-likelihood / MSE behavioral cloning loss."""
        actor_goals = batch.get("actor_goals", None)
        dist = self.network.select("actor")(batch["observations"], actor_goals, params=grad_params)
        log_prob = dist.log_prob(batch["actions"])
        actor_loss = -log_prob.mean()
        mse = jnp.mean((dist.mode() - batch["actions"]) ** 2)
        return actor_loss, {
            "actor_loss": actor_loss,
            "bc_log_prob": log_prob.mean(),
            "mse": mse,
            "std": jnp.mean(dist.scale_diag),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute total loss (actor BC loss only)."""
        info = {}
        rng = rng if rng is not None else self.rng
        actor_loss, actor_info = self.actor_loss(batch, grad_params, rng)
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v
        return actor_loss, info

    @jax.jit
    def update(self, batch):
        """Update the actor parameters."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the BC policy."""
        dist = self.network.select("actor")(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions, {}

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch["observations"]
        ex_actions = example_batch["actions"]
        ex_goals = example_batch.get("actor_goals", None)
        action_dim = ex_actions.shape[-1]

        actor_def = GCActor(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=action_dim,
            layer_norm=config["layer_norm"],
            state_dependent_std=False,
            const_std=config["const_std"],
        )

        network_def = ModuleDict(dict(actor=actor_def))
        network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, actor=(ex_observations, ex_goals))["params"]
        network = TrainState.create(network_def, network_params, tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name="bc",
            lr=3e-4,
            batch_size=1024,
            actor_hidden_dims=(512, 512, 512),
            layer_norm=True,
            const_std=True,
            discount=0.99,
            dataset_class="CDataset",
        )
    )
    return config
