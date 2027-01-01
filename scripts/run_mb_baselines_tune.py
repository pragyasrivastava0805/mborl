#!/usr/bin/env python3
r"""Two-phase hyperparameter tuning sweep for standard model-based offline RL baselines:
MOPO, MOReL, COMBO, and MOBILE across all 5 OGBench stitch environments (Task 1, canonical gamma).

Phase 0 (World Model Pretraining — 5 runs total, ~20 min on 5 GPUs):
  Pretrain ONE converged 7-member Gaussian ensemble (5 elites, 300k steps, normalized obs,
  512x4 MLP + LayerNorm) per environment under ~/mborl-baselines/exp_wm_gaussian_v1/.

Phase 1 (Stage-1 Seed-0 HP Screening — 130 runs, ~13h on 24 GPU slots):
  Restore the shared pretrained Gaussian ensemble via `--restore_model_only=True` (fresh policy/critic,
  zero redundant model training, 100% apples-to-apples dynamics across all 4 baselines):
    - MOPO   (7 configs x 5 envs = 35): H in {1, 5} x beta in {0.1, 1.0, 5.0} at f=0.10 + (H=1, beta=1.0, f=0.50)
    - MOReL  (6 configs x 5 envs = 30): H in {1, 5} x (std_mult, halt) in {(1.5,-1), (1.5,-10), (3.0,-1)} at f=0.10
    - COMBO  (7 configs x 5 envs = 35): H in {1, 5} x beta in {0.5, 1.0, 5.0} at f=0.10 + (H=1, beta=1.0, f=0.50)
    - MOBILE (6 configs x 5 envs = 30): H in {1, 5} x beta in {0.1, 0.5, 1.5} at f=0.10
"""
import argparse
import glob
import os
import queue
import subprocess
import sys
import threading
import time

REPO_DIR = os.path.expanduser('~/mborl-baselines')
VENV_PY = os.path.expanduser('~/mborl-baselines/.venv/bin/python')
WM_SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_wm_gaussian_v1')
WM_ROOT = os.path.expanduser('~/mborl-baselines/exp_wm_gaussian_v1/scalembrl')
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_baselines_tune')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_baselines_tune')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
]


def fmt(v):
    return f'{v:g}'.replace('-', 'm').replace('.', 'p')


def wm_is_done(env_name):
    matches = glob.glob(os.path.join(WM_ROOT, f'wm_gauss_v1_{env_name}', '*', 'params_0.pkl'))
    return len(matches) > 0


def find_wm_dir(env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'wm_gauss_v1_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained Gaussian world model params_0.pkl for {env_name}')


def is_done(run_group, job_id):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    return len(glob.glob(pat)) > 0


def build_wm_jobs(env_filter=None):
    jobs = []
    for short, env_base, discount in ENVS:
        if env_filter and short not in env_filter:
            continue
        env_name = env_base.replace('-v0', '-singletask-task1-v0')
        if wm_is_done(env_name):
            continue
        ddir = os.path.join(DATASET_ROOT, env_base)
        rg = f'wm_gauss_v1_{env_name}'
        jid = f'wmgauss-{short}-s0'
        cmd = [
            VENV_PY, 'main_mbpo.py',
            '--agent=agents/mopo.py',
            f'--env_name={env_name}',
            f'--dataset_dir={ddir}',
            f'--save_dir={WM_SAVE_ROOT}',
            f'--run_group={rg}',
            f'--job_id={jid}',
            '--seed=0',
            '--offline_steps=0',
            '--eval_interval=1000000',
            '--eval_episodes=1',
            '--save_interval=1000000',
            '--video_episodes=0',
            '--wandb_mode=offline',
            '--normalize_obs=True',
            '--agent.model_train_steps=300000',
            '--agent.num_dynamics=7',
            '--agent.num_elites=5',
            '--agent.model_layer_norm=True',
            '--agent.model_lr=3e-4',
            f'--agent.discount={discount}',
        ]
        jobs.append(dict(run_group=rg, job_id=jid, cmd=cmd))
    return jobs


def build_tune_jobs(seeds, algo_filter=None, env_filter=None):
    # (algo, agent_file, tag, extra_agent_flags)
    # Calibrated to official OGBench / scalembrl (MAC paper) parameter scales:
    # - MAC: Table 7 reward profile (bs=256, 512x4, ACDataset), action_chunking in {5, 10} x H in {5, 10}
    # - MOPO: beta in {0.003, 0.03, 0.1, 1.0} (scalembrl OGBench default=0.003 + standard paper scale)
    # - MOReL: auto-scaled absorbing HALT <= -1/(1-gamma) (already 18/18 Loco-3 done with 82.2% AM-M)
    # - MOBILE: beta in {0.003, 0.03, 0.5, 1.5, 3.0} (scalembrl default=0.003 + upper ICML 2023 scale)
    # - COMBO: OGBench CQL-aligned actor_lr=1e-4, critic_lr=3e-4, bs=256 (4x faster), beta in {0.1, 0.3, 1.0, 5.0}
    configs = [
        # MAC (Scalable Offline MBRL with Action Chunks, main.py + Table 7 reward profile)
        ('mac', 'agents/mac.py:reward', 'ac5_H5', ['--agent.action_chunking=5', '--agent.rollout_steps=5']),
        ('mac', 'agents/mac.py:reward', 'ac5_H10', ['--agent.action_chunking=5', '--agent.rollout_steps=10']),
        ('mac', 'agents/mac.py:reward', 'ac10_H5', ['--agent.action_chunking=10', '--agent.rollout_steps=5']),
        ('mac', 'agents/mac.py:reward', 'ac10_H10', ['--agent.action_chunking=10', '--agent.rollout_steps=10']),
        # MOPO (fast ~4h/run; includes scalembrl OGBench scale 0.003/0.03 + 0.1/1.0)
        ('mopo', 'agents/mopo.py', 'H1_f10_b0p003', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.003']),
        ('mopo', 'agents/mopo.py', 'H1_f10_b0p03', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.03']),
        ('mopo', 'agents/mopo.py', 'H1_f10_b0p1', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.1']),
        ('mopo', 'agents/mopo.py', 'H1_f10_b1p0', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=1.0']),
        ('mopo', 'agents/mopo.py', 'H1_f50_b0p03', ['--agent.rollout_steps=1', '--agent.real_ratio=0.5', '--agent.beta=0.03']),
        ('mopo', 'agents/mopo.py', 'H5_f10_b0p003', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.003']),
        ('mopo', 'agents/mopo.py', 'H5_f10_b0p03', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.03']),
        ('mopo', 'agents/mopo.py', 'H5_f10_b0p1', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.1']),
        ('mopo', 'agents/mopo.py', 'H5_f10_b1p0', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=1.0']),
        # MOReL (auto-scaled absorbing HALT penalty <= -1/(1-gamma) to prevent negative-reward HALT exploit)
        ('morel', 'agents/morel.py', 'H1_f10_s1p5_hm1x', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=1.5', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.0']),
        ('morel', 'agents/morel.py', 'H1_f10_s1p5_hm1p5x', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=1.5', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.5']),
        ('morel', 'agents/morel.py', 'H1_f10_s3p0_hm1x', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=3.0', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.0']),
        ('morel', 'agents/morel.py', 'H5_f10_s1p5_hm1x', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=1.5', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.0']),
        ('morel', 'agents/morel.py', 'H5_f10_s1p5_hm1p5x', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=1.5', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.5']),
        ('morel', 'agents/morel.py', 'H5_f10_s3p0_hm1x', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.morel_thresh_std_mult=3.0', '--agent.halt_penalty_auto=True', '--agent.halt_penalty_mult=1.0']),
        # MOBILE (includes scalembrl 0.003/0.03 + 0.5/1.5/3.0)
        ('mobile', 'agents/mobile.py', 'H1_f10_b0p003', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.003']),
        ('mobile', 'agents/mobile.py', 'H1_f10_b0p03', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.03']),
        ('mobile', 'agents/mobile.py', 'H1_f10_b0p5', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.5']),
        ('mobile', 'agents/mobile.py', 'H1_f10_b1p5', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=1.5']),
        ('mobile', 'agents/mobile.py', 'H1_f10_b3p0', ['--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=3.0']),
        ('mobile', 'agents/mobile.py', 'H5_f10_b0p003', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.003']),
        ('mobile', 'agents/mobile.py', 'H5_f10_b0p03', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.03']),
        ('mobile', 'agents/mobile.py', 'H5_f10_b0p5', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.5']),
        ('mobile', 'agents/mobile.py', 'H5_f10_b1p5', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=1.5']),
        ('mobile', 'agents/mobile.py', 'H5_f10_b3p0', ['--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=3.0']),
        # COMBO (OGBench CQL-aligned actor_lr=1e-4, bs=256 -> ~4x faster & covers winning CQL betas 0.1/0.3/1.0/5.0)
        ('combo', 'agents/combo.py', 'H1_f10_b0p1_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.1']),
        ('combo', 'agents/combo.py', 'H1_f10_b0p3_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=0.3']),
        ('combo', 'agents/combo.py', 'H1_f10_b1p0_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=1.0']),
        ('combo', 'agents/combo.py', 'H1_f10_b5p0_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=1', '--agent.real_ratio=0.9', '--agent.beta=5.0']),
        ('combo', 'agents/combo.py', 'H1_f50_b0p3_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=1', '--agent.real_ratio=0.5', '--agent.beta=0.3']),
        ('combo', 'agents/combo.py', 'H5_f10_b0p1_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.1']),
        ('combo', 'agents/combo.py', 'H5_f10_b0p3_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=0.3']),
        ('combo', 'agents/combo.py', 'H5_f10_b1p0_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=1.0']),
        ('combo', 'agents/combo.py', 'H5_f10_b5p0_cql', ['--agent.batch_size=256', '--agent.actor_lr=1e-4', '--agent.critic_lr=3e-4', '--agent.alpha_lr=3e-4', '--agent.rollout_steps=5', '--agent.real_ratio=0.9', '--agent.beta=5.0']),
    ]

    jobs = []
    for seed in seeds:
        for algo, agent_file, tag, extra in configs:
            if algo_filter and algo not in algo_filter:
                continue
            for short, env_base, discount in ENVS:
                if env_filter and short not in env_filter:
                    continue
                env_name = env_base.replace('-v0', '-singletask-task1-v0')
                ddir = os.path.join(DATASET_ROOT, env_base)
                rg = f'mb_tune_{algo}_{tag}_{env_name}'
                jid = f'mbt-{algo}-{tag}-{short}-s{seed}'
                if algo == 'mac':
                    cmd = [
                        VENV_PY, 'main.py',
                        f'--agent={agent_file}',
                        f'--env_name={env_name}',
                        f'--dataset_dir={ddir}',
                        f'--save_dir={SAVE_ROOT}',
                        f'--run_group={rg}',
                        f'--job_id={jid}',
                        f'--seed={seed}',
                        '--offline_steps=1000000',
                        '--eval_interval=100000',
                        '--eval_episodes=15',
                        '--save_interval=250000',
                        '--keep_last_checkpoint_only=True',
                        '--delete_checkpoints_on_finish=True',
                        '--video_episodes=0',
                        '--wandb_mode=offline',
                        '--normalize_obs=True',
                        f'--agent.discount={discount}',
                    ] + extra
                else:
                    wm_dir = find_wm_dir(env_name)
                    cmd = [
                        VENV_PY, 'main_mbpo.py',
                        f'--agent={agent_file}',
                        f'--env_name={env_name}',
                        f'--dataset_dir={ddir}',
                        f'--save_dir={SAVE_ROOT}',
                        f'--run_group={rg}',
                        f'--job_id={jid}',
                        f'--seed={seed}',
                        f'--restore_path={wm_dir}',
                        '--restore_epoch=0',
                        '--restore_model_only=True',
                        '--offline_steps=1000000',
                        '--eval_interval=100000',
                        '--eval_episodes=15',
                        '--save_interval=250000',
                        '--keep_last_checkpoint_only=True',
                        '--delete_checkpoints_on_finish=True',
                        '--video_episodes=0',
                        '--wandb_mode=offline',
                        '--normalize_obs=True',
                        '--mb_rollout_freq=5000',
                        '--mb_batch_size=50000',
                        '--mb_retain_epoch=5',
                        '--agent.model_train_steps=300000',
                        '--agent.num_dynamics=7',
                        '--agent.num_elites=5',
                        '--agent.model_layer_norm=True',
                        f'--agent.discount={discount}',
                    ] + extra
                jobs.append(dict(run_group=rg, job_id=jid, cmd=cmd))
    return jobs


def run_pool(jobs, gpu_ids, workers_per_gpu, phase_name):
    if not jobs:
        return []
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    failed = []
    lock = threading.Lock()
    t0 = time.time()

    def worker(gpu_id, slot_id):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.28'
        env['MUJOCO_GL'] = 'egl'
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            if phase_name == 'MB-Tune' and is_done(job['run_group'], job['job_id']):
                q.task_done()
                continue
            jid = job['job_id']
            log_path = os.path.join(LOG_DIR, f'{jid}.log')
            print(f'[{phase_name} GPU {gpu_id}.{slot_id}] START {jid} (rem={q.qsize()})', flush=True)
            js = time.time()
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = (time.time() - js) / 60.0
            if proc.returncode == 0:
                print(f'[{phase_name} GPU {gpu_id}.{slot_id}] DONE  {jid} ({dt:.1f}m)', flush=True)
            else:
                print(f'[{phase_name} GPU {gpu_id}.{slot_id}] FAIL  {jid} rc={proc.returncode} ({dt:.1f}m)', flush=True)
                with lock:
                    failed.append((jid, proc.returncode))
            q.task_done()

    threads = []
    for g in gpu_ids:
        for s in range(workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f'[{phase_name}] Finished in {(time.time() - t0)/60.0:.1f}m (failed={len(failed)})', flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=3)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--algos', type=str, default='')
    ap.add_argument('--envs', type=str, default='')
    ap.add_argument('--wm_only', action='store_true')
    ap.add_argument('--reverse_order', action='store_true')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    algo_filter = [x.strip() for x in args.algos.split(',') if x.strip()] or None
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(WM_SAVE_ROOT, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    # Phase 0: Pretrain any missing Gaussian world models (1 worker/GPU for fast convergence)
    wm_jobs = build_wm_jobs(env_filter=env_filter)
    if wm_jobs:
        print(f'[MB-Tune Phase 0] Pretraining {len(wm_jobs)} shared Gaussian world models...', flush=True)
        wm_fail = run_pool(wm_jobs, gpu_ids, 1, 'WM-Gauss')
        if wm_fail:
            print(f'ERROR: Phase 0 world model pretraining failed: {wm_fail}', file=sys.stderr)
            sys.exit(1)
    if args.wm_only:
        return

    # Phase 1: Stage-1 HP sweep reusing pretrained Gaussian ensembles
    jobs = build_tune_jobs(seeds, algo_filter=algo_filter, env_filter=env_filter)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    if args.reverse_order:
        todo.reverse()
    print(
        f'[MB-Tune Phase 1] seeds={seeds} total={len(jobs)} already_done={len(jobs)-len(todo)} '
        f'remaining={len(todo)} gpus={gpu_ids} x {args.workers_per_gpu}',
        flush=True,
    )
    if args.dry_run or not todo:
        return
    failed = run_pool(todo, gpu_ids, args.workers_per_gpu, 'MB-Tune')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
