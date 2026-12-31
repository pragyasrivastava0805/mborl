import glob
import json
import os
import pickle
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer, CDataset, NStepCDataset, GCDataset, HGCDataset, ACGCDataset, normalize, unnormalize
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, restore_model, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('job_id', '', 'Job id')
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_bool('keep_last_checkpoint_only', False, 'Delete older params_*.pkl after each save (resume needs only the latest).')
flags.DEFINE_bool('delete_checkpoints_on_finish', False, 'Delete all params_*.pkl when training finishes (logs are kept).')
flags.DEFINE_string('wandb_mode', 'online', "wandb mode ('online', 'offline' or 'disabled').")
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'puzzle-4x5-play-oraclerep-v0', 'Environment (dataset) name.')
flags.DEFINE_string('dataset_dir', None, 'Dataset directory.')
flags.DEFINE_integer('dataset_replace_interval', 1000, 'Dataset replace interval.')
flags.DEFINE_integer('num_datasets', None, 'Number of datasets to use.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_boolean('restore_model_only', False, 'If True, restore only world model+elites from restore_path (fresh policy/critic).')
flags.DEFINE_string('consistency_restore_path', None, 'Optional forward world model restore path for reverse rollout consistency filtering.')
flags.DEFINE_integer('consistency_restore_epoch', 0, 'Epoch to load from consistency_restore_path.')

flags.DEFINE_integer('offline_steps', 5000000, 'Number of offline steps.')
flags.DEFINE_integer('log_interval', 10000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 15, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Action Gaussian noise for evaluation.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_boolean('normalize_obs', True, 'Normalize observations')

flags.DEFINE_integer('mb_batch_size', 50000, 'batch size for model rollouts')
flags.DEFINE_integer('mb_retain_epoch', 5, 'retaining for model rollouts')
flags.DEFINE_integer('mb_rollout_freq', 1000, 'freq for model rollouts')
flags.DEFINE_float('mb_batch_ratio', 0.5, 'fraction f of each training batch drawn from the real dataset (agents with a real_ratio config use that instead)')
flags.DEFINE_integer('staged_warmup_steps', 0, 'if > 0, train on pure real data for this many steps (Stage 0) before generating the first static rollout batch, then add one batch every mb_rollout_freq steps')

config_flags.DEFINE_config_file('agent', 'agents/mb_iql.py', lock_config=False)

def main(_):
    # Set up logger.
    if FLAGS.job_id and os.path.exists(f'wandb_id/{FLAGS.job_id}'):
        with open(f'wandb_id/{FLAGS.job_id}', 'r') as F:
            wandb_id, exp_name = F.read().split(' ')
        setup_wandb(project='scalembrl', group=FLAGS.run_group, wandb_id=wandb_id, mode=FLAGS.wandb_mode)
    else:
        exp_name = get_exp_name(FLAGS.seed)
        if FLAGS.job_id:
            # Runs launched together in one Slurm job share SLURM_JOB_ID and start second; the job id keeps them apart.
            exp_name += f'_{FLAGS.job_id}'
        run = setup_wandb(project='scalembrl', group=FLAGS.run_group, name=exp_name, mode=FLAGS.wandb_mode)
        wandb_id = run.id
   
    if FLAGS.job_id:
        os.makedirs('wandb_id', exist_ok=True)
        with open(f'wandb_id/{FLAGS.job_id}', 'w') as F:
            F.write(f"{wandb_id} {exp_name}")

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Set up environment and datasets.
    config = FLAGS.agent
    if FLAGS.dataset_dir is None:
        datasets = [None]
    else:
        # Dataset directory.
        datasets = [file for file in sorted(glob.glob(f'{FLAGS.dataset_dir}/*.npz')) if '-val.npz' not in file]
    if FLAGS.num_datasets is not None:
        datasets = datasets[: FLAGS.num_datasets]
    dataset_idx = 0
    env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_path=datasets[dataset_idx])
    goal_conditioned = 'singletask' not in FLAGS.env_name

    if FLAGS.normalize_obs:
        #print(val_dataset.keys())
        scale = {
          k: {
            'mean': val_dataset[k].mean(axis=0),
            'std': val_dataset[k].std(axis=0),
            'min': val_dataset[k].min(axis=0),
            'max': val_dataset[k].max(axis=0),
          } for k in ['observations', 'oracle_reps'] if k in val_dataset
        }
    else:
        scale = {
          k: None for k in ['observations', 'oracle_reps'] if k in val_dataset
        }

    with open(os.path.join(FLAGS.save_dir, 'scale.pkl'), 'wb') as f:
        pickle.dump(scale, f)

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    dataset_class_dict = {
        'CDataset': CDataset,
        'NStepCDataset': NStepCDataset,
        'GCDataset': GCDataset,
        'HGCDataset': HGCDataset,
        'ACGCDataset': ACGCDataset,
    }
    dataset_class = dataset_class_dict[config['dataset_class']]
    train_dataset = dataset_class(Dataset.create(scale=scale, **train_dataset), config)
    val_dataset = dataset_class(Dataset.create(scale=scale, **val_dataset), config)

    # Populate standardized state and forward state-delta stats for the world model before agent creation.
    if (
        (config.get('dynamics_type', 'gaussian') == 'rcfm' and len(config.get('delta_mean', ())) == 0)
        or (config.get('model_normalize_obs', False) and len(config.get('obs_mean', ())) == 0)
    ):
        ds_dict = train_dataset.dataset._dict
        v_idxs = getattr(
            train_dataset,
            'valid_idxs',
            getattr(train_dataset.dataset, 'valid_idxs', np.arange(train_dataset.size - 1)),
        )
        s_t = ds_dict['observations'][v_idxs].astype(np.float32)
        if config.get('model_normalize_obs', False) and len(config.get('obs_mean', ())) == 0:
            config['obs_mean'] = tuple(float(x) for x in s_t.mean(axis=0))
            config['obs_std'] = tuple(float(x) for x in np.maximum(s_t.std(axis=0), 1e-3))
        if config.get('dynamics_type', 'gaussian') == 'rcfm' and len(config.get('delta_mean', ())) == 0:
            s_tp1 = (
                ds_dict['next_observations'][v_idxs]
                if 'next_observations' in ds_dict
                else ds_dict['observations'][v_idxs + 1]
            ).astype(np.float32)
            fwd_delta = s_tp1 - s_t
            config['delta_mean'] = tuple(float(x) for x in fwd_delta.mean(axis=0))
            config['delta_std'] = tuple(float(x) for x in np.maximum(fwd_delta.std(axis=0), 1e-3))

    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch,
        config,
    )

    # Restore agent.
    epoch = 0
    if os.path.exists(f'wandb_id/step_{FLAGS.job_id}'):
        with open(f'wandb_id/step_{FLAGS.job_id}', 'r') as F: 
            epoch = int(F.read())
        agent = restore_agent(agent, FLAGS.save_dir, epoch)
    elif FLAGS.restore_path is not None:
        if FLAGS.restore_model_only:
            agent = restore_model(agent, FLAGS.restore_path, FLAGS.restore_epoch)
            if hasattr(agent, 'usad_thresh') and hasattr(agent, 'select_elites'):
                holdout_batch = val_dataset.sample(config['model_holdout_size'])
                agent, h_info = agent.select_elites(holdout_batch)
                print(
                    f"[model_only restore] calibrated usad_thresh={float(agent.usad_thresh):.5f} "
                    f"elite_mse={float(h_info['holdout/elite_mse']):.6f}",
                    flush=True,
                )
        else:
            agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Optional forward world model for consistency-based filtering of reverse rollouts.
    consistency_model = None
    consistency_logger = None
    if FLAGS.consistency_restore_path is not None:
        fwd_agent = restore_agent(agent, FLAGS.consistency_restore_path, FLAGS.consistency_restore_epoch)
        consistency_model = (fwd_agent._eval_model().params, fwd_agent.elites)
        val_pct = float(agent.config.get('consistency_val_percentile', 0.0))
        cons_mode = agent.config.get('consistency_mode', 'none')
        if val_pct > 0.0 and cons_mode not in ('none', '', None):
            import jax.numpy as jnp
            from agents.mb_iql import (
                _sample_next_state,
                compute_consistency_threshold,
                compute_forward_consistency_error,
            )
            H_cal = int(agent.config['rollout_steps'])
            cal_mode = str(agent.config.get('consistency_cal_mode', 'real'))
            vd = val_dataset.dataset._dict
            if 'terminals' in vd:
                terms = np.nonzero(vd['terminals'] > 0)[0]
                inits = np.concatenate([[0], terms[:-1] + 1])
                starts = []
                for a_i, b_i in zip(inits, terms):
                    if b_i - a_i >= H_cal + 1:
                        starts.extend(range(a_i, b_i - H_cal))
                starts = np.random.default_rng(FLAGS.seed).choice(
                    np.asarray(starts), size=min(512, len(starts)), replace=False
                )
                cal_obs = np.stack([vd['observations'][starts + h] for h in range(H_cal)], axis=0)[:, :, None, :].astype(np.float32)
                cal_act = np.stack([vd['actions'][starts + h] for h in range(H_cal)], axis=0)[:, :, None, :].astype(np.float32)
                cal_nxt = np.stack([vd['observations'][starts + h + 1] for h in range(H_cal)], axis=0)[:, :, None, :].astype(np.float32)
            else:
                cal_b = val_dataset.sample(512)
                cal_obs = cal_b['observations'][None, :, None, :].astype(np.float32)
                cal_act = cal_b['actions'][None, :, None, :].astype(np.float32)
                cal_nxt = cal_b['next_observations'][None, :, None, :].astype(np.float32)
            cal_valid = np.ones((cal_obs.shape[0], cal_obs.shape[1], 1), dtype=np.float32)
            fwd_eval_model = agent.model.replace(params=consistency_model[0])
            cal_obs_in = jnp.asarray(cal_obs)
            if cal_mode == 'roundtrip':
                # Method B: generate in-distribution reverse predecessors s_hat_t = f_rev(s_{t+1}, a_t) on real holdout
                rev_eval_model = agent._eval_model()
                cal_obs_in = _sample_next_state(
                    rev_eval_model,
                    agent.elites,
                    jnp.asarray(cal_nxt),
                    jnp.asarray(cal_act),
                    agent.config,
                    jax.random.PRNGKey(FLAGS.seed + 2718),
                )
            real_errs = np.asarray(
                compute_forward_consistency_error(
                    fwd_eval_model,
                    consistency_model[1],
                    cal_obs_in,
                    jnp.asarray(cal_act),
                    jnp.asarray(cal_nxt),
                    jnp.asarray(cal_valid),
                    agent.config,
                    jax.random.PRNGKey(FLAGS.seed + 1337),
                    mode=cons_mode,
                )
            ).ravel()
            eps_tol = float(agent.config.get('consistency_eps_tol', 0.0))
            cal_q = float(np.percentile(real_errs, val_pct))
            auto_thresh = compute_consistency_threshold(real_errs, val_pct, eps_tol=eps_tol)
            agent = agent.replace(config=agent.config.copy({'consistency_threshold': auto_thresh}))
            print(
                f"[consistency calibration] mode={cons_mode} cal={cal_mode} H={H_cal} n_val={len(real_errs)} "
                f"cal_p50={float(np.median(real_errs)):.5f} cal_p{val_pct:g}={cal_q:.5f} "
                f"eps_tol={eps_tol:.5f} tau={auto_thresh:.5f}",
                flush=True,
            )
        del fwd_agent
        consistency_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'consistency.csv'), append=(epoch > 0))
        print(
            f"Loaded forward consistency model from {FLAGS.consistency_restore_path} "
            f"(mode={agent.config.get('consistency_mode', 'none')}, keep_frac={agent.config.get('consistency_keep_frac', 0.5)}, "
            f"threshold={agent.config.get('consistency_threshold', 0.0):.5f}, val_pct={val_pct:g}, "
            f"penalty={agent.config.get('consistency_penalty', 0.0)})",
            flush=True,
        )

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'), append=(epoch > 0))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'), append=(epoch > 0))
    first_time = time.time()
    last_time = time.time()

    rng = jax.random.PRNGKey(FLAGS.seed)

    # Agents with a real_ratio (f) config define their own batch split; f = 1 uses no model data at all.
    if 'real_ratio' in config:
        real_batch_size, fake_batch_size, data_batch_size = agent.batch_sizes(config)
    else:
        real_batch_size = int(config['batch_size'] * FLAGS.mb_batch_ratio)
        fake_batch_size = config['batch_size'] - real_batch_size
        data_batch_size = real_batch_size
    use_model = fake_batch_size > 0 or 'real_ratio' not in config

    # Pretrain the model for agents with a separate model phase (e.g. MB-IQL). A restored agent resumes or skips it.
    if use_model and hasattr(agent, 'update_model') and int(agent.model.step) <= config['model_train_steps']:
        model_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'model.csv'))
        model_val_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'model_val.csv'))
        holdout_batch = val_dataset.sample(config['model_holdout_size'])
        model_bs = int(config.get('model_batch_size', config['batch_size']))
        model_eval_int = int(config.get('model_eval_interval', 0))

        # Pre-extract 512 contiguous 5-step validation slices for multi-step open-loop NRMSE tracking.
        val_obs_seq, val_act_seq, val_obs_std = None, None, None
        if model_eval_int > 0 and hasattr(agent, 'eval_open_loop_nrmse') and 'terminals' in val_dataset.dataset._dict:
            vd = val_dataset.dataset._dict
            terms = np.nonzero(vd['terminals'] > 0)[0]
            inits = np.concatenate([[0], terms[:-1] + 1])
            starts = []
            for a_i, b_i in zip(inits, terms):
                if b_i - a_i >= 6:
                    starts.extend(range(a_i, b_i - 5))
            if starts:
                starts = np.random.default_rng(FLAGS.seed).choice(
                    np.asarray(starts), size=min(512, len(starts)), replace=False
                )
                val_obs_seq = np.stack([vd['observations'][starts + h] for h in range(6)], axis=0).astype(np.float32)
                val_act_seq = np.stack([vd['actions'][starts + h] for h in range(5)], axis=0).astype(np.float32)
                tr_obs = train_dataset.dataset._dict['observations']
                val_obs_std = np.maximum(tr_obs.std(axis=0), 1e-3).astype(np.float32)

        for j in tqdm.tqdm(range(int(agent.model.step), config['model_train_steps'] + 1), desc='model', dynamic_ncols=True):
            agent, model_info = agent.update_model(train_dataset.sample(model_bs))
            if j == 1 or j % FLAGS.log_interval == 0:
                log_row = {f'model/{k}': v for k, v in model_info.items()}
                model_logger.log(log_row, step=j)
                if val_obs_seq is not None and j > 0 and (j % model_eval_int == 0 or j == config['model_train_steps']):
                    agent, h_info = agent.select_elites(holdout_batch)
                    rng, val_rng = jax.random.split(rng)
                    ol_info = agent.eval_open_loop_nrmse(val_obs_seq, val_act_seq, val_obs_std, val_rng, horizon=5)
                    val_row = {k: float(v) for k, v in h_info.items()}
                    val_row.update({k: float(v) for k, v in ol_info.items()})
                    val_row['model/dynamics/loss'] = float(model_info['dynamics/loss'])
                    val_row['model/behavior/loss'] = float(model_info['behavior/loss'])
                    model_val_logger.log(val_row, step=j)
                    print(
                        f"[model step={j}] dyn={float(model_info['dynamics/loss']):.4f} "
                        f"beh={float(model_info['behavior/loss']):.4f} "
                        f"val_nrmse H1={float(ol_info['val/nrmse_h1']):.4f} "
                        f"H3={float(ol_info['val/nrmse_h3']):.4f} "
                        f"H5={float(ol_info['val/nrmse_h5']):.4f}",
                        flush=True,
                    )
        if (
            config.get('dynamics_type', 'gaussian') == 'rcfm'
            and config.get('rcfm_distill_steps', 0) > 0
            and hasattr(agent, 'distill_step')
        ):
            distill_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'distill.csv'))
            d_opt_state = agent.init_distill_opt()
            d_steps = int(config['rcfm_distill_steps'])
            for d in tqdm.tqdm(range(1, d_steps + 1), desc='distill', dynamic_ncols=True):
                agent, d_opt_state, d_info = agent.distill_step(d_opt_state, train_dataset.sample(config['batch_size']))
                if d == 1 or d % FLAGS.log_interval == 0 or d == d_steps:
                    distill_logger.log({f'distill/{k}': v for k, v in d_info.items()}, step=d)
            distill_logger.close()
            print(f"RCFM 1-step distillation done ({d_steps} steps); final_loss={float(d_info['dynamics/distill_loss']):.5f}")
        agent, holdout_info = agent.select_elites(holdout_batch)
        holdout_info['holdout/elites'] = ' '.join(str(e) for e in np.array(agent.elites))
        model_logger.log(holdout_info, step=config['model_train_steps'])
        model_logger.close()
        model_val_logger.close()
        wandb.log({k: v for k, v in holdout_info.items() if k != 'holdout/elites'}, step=0)
        wandb.run.summary['holdout/elites'] = holdout_info['holdout/elites']
        print(f"Model pretraining done; elites {holdout_info['holdout/elites']} elite_mse={float(holdout_info['holdout/elite_mse']):.6f}")

        # Checkpoint the pretrained model as epoch 0 so restarts skip pretraining.
        save_agent(agent, FLAGS.save_dir, 0)
        if FLAGS.job_id:
            with open(f'wandb_id/step_{FLAGS.job_id}', 'w') as F: F.write('0')

    rollout_stats_logger = None
    if config.get('resample_scope', 'per_anchor') == 'global':
        rollout_stats_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'rollout_stats.csv'), append=(epoch > 0))

    def add_rollouts(buffer, fake_batch, step=0):
        # Rollouts are already in normalized model coordinates; add them without rescaling.
        g_stats = fake_batch.pop('global_stats', None)
        if g_stats is not None:
            if rollout_stats_logger is not None:
                rollout_stats_logger.log(g_stats, step=step)
            print(
                f"[global resample step={step}] ess_anc={100.0*g_stats['ess_anchor_frac']:.1f}% "
                f"uniq_anc={100.0*g_stats['unique_anchor_frac']:.1f}% clip={100.0*g_stats['frac_clipped']:.1f}% "
                f"V_anc: unif={g_stats['v_anchor_uniform']:.2f} -> sel={g_stats['v_anchor_selected']:.2f} "
                f"(+{g_stats['v_anchor_shift']:.2f}) U_sel={g_stats['u_pi_sel_mean']:.3f}",
                flush=True,
            )
        fake_batch = {k: np.asarray(v) for k, v in fake_batch.items()}
        fake_batch.pop('step_next_observations', None)
        fake_batch.pop('anchor_log_w', None)
        c_all = fake_batch.pop('consistency_err_all', None)
        c_sel = fake_batch.pop('consistency_err_sel', None)
        c_keep = fake_batch.pop('consistency_keep_rate', None)
        if c_all is not None and c_sel is not None:
            c_stats = {
                'consistency/all_mean': float(np.mean(c_all)),
                'consistency/all_p50': float(np.median(c_all)),
                'consistency/all_p95': float(np.percentile(c_all, 95)),
                'consistency/sel_mean': float(np.mean(c_sel)),
                'consistency/sel_p50': float(np.median(c_sel)),
                'consistency/sel_p95': float(np.percentile(c_sel, 95)),
                'consistency/keep_rate': float(np.mean(c_keep)) if c_keep is not None else 1.0,
            }
            if consistency_logger is not None:
                consistency_logger.log(c_stats, step=step)
            print(
                f"[consistency step={step}] keep={100.0*c_stats['consistency/keep_rate']:.1f}% "
                f"all_mean={c_stats['consistency/all_mean']:.4f} sel_mean={c_stats['consistency/sel_mean']:.4f} "
                f"all_p95={c_stats['consistency/all_p95']:.4f} sel_p95={c_stats['consistency/sel_p95']:.4f}",
                flush=True,
            )
        if 'rollout_valid' in fake_batch:
            keep = fake_batch.pop('rollout_valid') > 0
            if np.any(keep):
                fake_batch = {k: v[keep] for k, v in fake_batch.items()}
        if buffer is None:
            rollout_steps = int(config.get('rollout_steps', 5))
            capacity = max(
                FLAGS.mb_retain_epoch * FLAGS.mb_batch_size * rollout_steps,
                FLAGS.mb_retain_epoch * len(fake_batch['observations']),
            )
            buffer = ReplayBuffer.create({k: v[0] for k, v in fake_batch.items()}, size=capacity)
        buffer.add_batch(fake_batch)
        return buffer

    def run_agent_rollout(batch, rollout_rng):
        if consistency_model is not None:
            return agent.rollout(batch, rollout_rng, consistency_model=consistency_model)
        return agent.rollout(batch, rollout_rng)

    def sample_rollout_batch():
        if hasattr(agent, 'sample_full_buffer_batch') and (
            config.get('full_buffer_argmax', False)
            or config.get('full_buffer_exp', False)
            or config.get('full_buffer_qbeta', False)
            or config.get('sampling_mode', 'uniform') != 'uniform'
        ):
            return agent.sample_full_buffer_batch(train_dataset, FLAGS.mb_batch_size)
        return train_dataset.sample(FLAGS.mb_batch_size)

    fake_buffer = None
    if use_model:
        if FLAGS.staged_warmup_steps > 0:
            # Staged mode: keep fake_buffer=None through Stage 0; on resume past warmup, rebuild completed stage batches.
            if epoch > FLAGS.staged_warmup_steps:
                n_init = min(
                    FLAGS.mb_retain_epoch,
                    1 + (epoch - 1 - FLAGS.staged_warmup_steps) // max(1, FLAGS.mb_rollout_freq),
                )
                for _ in range(n_init):
                    rng, rollout_rng = jax.random.split(rng)
                    batch = sample_rollout_batch()
                    fake_buffer = add_rollouts(fake_buffer, run_agent_rollout(batch, rollout_rng), step=epoch)
        else:
            for _ in range(FLAGS.mb_retain_epoch):
                rng, rollout_rng = jax.random.split(rng)
                batch = sample_rollout_batch()
                fake_buffer = add_rollouts(fake_buffer, run_agent_rollout(batch, rollout_rng), step=epoch)

    for i in tqdm.tqdm(range(epoch+1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if use_model:
            if FLAGS.staged_warmup_steps > 0:
                should_rollout = (
                    i > FLAGS.staged_warmup_steps
                    and (i - 1 - FLAGS.staged_warmup_steps) % FLAGS.mb_rollout_freq == 0
                )
            else:
                should_rollout = i % FLAGS.mb_rollout_freq == 0
            if should_rollout:
                rng, rollout_rng = jax.random.split(rng)
                batch = sample_rollout_batch()
                fake_buffer = add_rollouts(fake_buffer, run_agent_rollout(batch, rollout_rng), step=i)

        in_real_stage = (not use_model) or (fake_buffer is None)
        real_batch = train_dataset.sample(config['batch_size'] if (use_model and in_real_stage) else data_batch_size)
        fake_batch = None if in_real_stage else fake_buffer.sample(fake_batch_size)
        agent, update_info = agent.update(real_batch, fake_batch)

        # Log metrics.
        if i == 1 or i % FLAGS.log_interval == 0:
            if hasattr(agent, 'compute_metrics'):
                rng, key = jax.random.split(rng)
                add_metrics = agent.compute_metrics(real_batch, fake_batch, rng=key)
                update_info.update({f'metrics/{k}': v for k, v in add_metrics.items()})
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}

            val_batch = val_dataset.sample(config['batch_size'] if (use_model and in_real_stage) else data_batch_size)
            _, val_info = agent.total_loss(val_batch, fake_batch, grad_params=None)
            train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})

            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == -1 or i % FLAGS.eval_interval == 0):
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)

            if goal_conditioned: 
                task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
                num_tasks = len(task_infos)
                for task_id in tqdm.trange(1, num_tasks + 1):
                    task_name = task_infos[task_id - 1]['task_name']
                    eval_info, trajs, cur_renders = evaluate(
                        agent=agent,
                        env=env,
                        env_name=FLAGS.env_name,
                        goal_conditioned=True,
                        task_id=task_id,
                        config=config,
                        num_eval_episodes=FLAGS.eval_episodes,
                        num_video_episodes=FLAGS.video_episodes,
                        video_frame_skip=FLAGS.video_frame_skip,
                        eval_temperature=FLAGS.eval_temperature,
                        eval_gaussian=FLAGS.eval_gaussian,
                        scale=scale,
                    )

                    renders.extend(cur_renders)
                    metric_names = ['success', 'dynamics_loss', 'state_loss', 'value_loss']
                    eval_metrics.update(
                        {f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k in metric_names}
                    )
                    for k, v in eval_info.items():
                        if k in metric_names:
                            overall_metrics[k].append(v)
               
                for k, v in overall_metrics.items():
                    eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)

                if FLAGS.video_episodes > 0:
                    video = get_wandb_video(renders=renders, n_cols=5)
                    eval_metrics['video'] = video
            else:
                eval_info, trajs, cur_renders = evaluate(
                    agent=agent,
                    env=env,
                    env_name=FLAGS.env_name,
                    goal_conditioned=False,
                    task_id=None,
                    config=config,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    eval_temperature=FLAGS.eval_temperature,
                    eval_gaussian=FLAGS.eval_gaussian,
                    scale=scale,
                )
                renders.extend(cur_renders)
                metric_names = ['success', 'dynamics_loss', 'state_loss', 'value_loss']
                eval_metrics.update(
                    {f'evaluation/{k}': v for k, v in eval_info.items() if k in metric_names}
                )
                for k, v in eval_info.items():
                    if k in metric_names:
                        eval_metrics[f'evaluation/{k}'] = v

                if FLAGS.video_episodes > 0:
                    video = get_wandb_video(renders=renders, n_cols=1)
                    eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i == 1 or i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)
            if FLAGS.job_id:
                with open(f'wandb_id/step_{FLAGS.job_id}', 'w') as F: F.write(f"{i}")
            if FLAGS.keep_last_checkpoint_only:
                # Delete only after the step file points at the new checkpoint, so a crash can always resume.
                for path in glob.glob(os.path.join(FLAGS.save_dir, 'params_*.pkl')):
                    if path != os.path.join(FLAGS.save_dir, f'params_{i}.pkl'):
                        os.remove(path)

        if FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0 and len(datasets) > 1:
            dataset_idx = (dataset_idx + 1) % len(datasets)
            train_dataset, val_dataset = make_env_and_datasets(
                FLAGS.env_name, dataset_path=datasets[dataset_idx], dataset_only=True, cur_env=env
            )
            train_dataset = dataset_class(Dataset.create(scale=scale, **train_dataset), config)
            val_dataset = dataset_class(Dataset.create(scale=scale, **val_dataset), config)

    train_logger.close()
    eval_logger.close()
    if consistency_logger is not None:
        consistency_logger.close()

    if FLAGS.delete_checkpoints_on_finish:
        for path in glob.glob(os.path.join(FLAGS.save_dir, 'params_*.pkl')):
            os.remove(path)
    with open(os.path.join(FLAGS.save_dir, 'DONE'), 'w') as f:
        f.write(f'{FLAGS.offline_steps}\n')


if __name__ == '__main__':
    app.run(main)
