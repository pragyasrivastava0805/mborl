import ml_collections


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='bc',
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            layer_norm=False,
            discount=0.99,
            const_std=True,
            dataset_class='CDataset',
        )
    )
