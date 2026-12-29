#!/usr/bin/env python3
r"""Run discount-factor x synthetic-fraction sweep: gamma in {0.99, 0.995, 0.999} x f in {0.10, 0.25, 0.50}.

Reuses all 10 converged v2 pure-flow world models (independent of discount gamma) under
~/mborl-baselines/exp_wm_v2/scalembrl.
Tests across all 5 OGBench stitch environments (Task 1, ordered PM-L -> PM-M -> locomotion):
  - Base IQL (main.py, agents/iql.py) across gamma in {0.99, 0.995, 0.999} (15 cells)
  - Fwd/Rev MB-IQL v2 across H in {1, 5} x f in {0.10, 0.25, 0.50} x gamma in {0.99, 0.995, 0.999}
    at beta=0.50, Wmax=100 (180 cells)
Total = 195 cells, automatically reusing all 60 canonical-gamma seed=0 MB-IQL cells already completed
in exp_mb_v2_beta_sweep (20) and exp_mb_v2_hf_sweep (40) -> 135 new runs.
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
WM_ROOT = os.path.expanduser('~/mborl-baselines/exp_wm_v2/scalembrl')
BETA_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_beta_sweep/scalembrl')
HF_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_hf_sweep/scalembrl')
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_gamma_sweep')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_gamma_sweep')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

# Order PointMaze-Large and PointMaze-Medium first so PointMaze gamma diagnostics land first.
ENVS = [
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
]

GAMMAS = [0.99, 0.995, 0.999]


def g_tag(g):
    return 'g' + f'{g:g}'.replace('.', 'p')


def is_done(run_group, job_id, seed, canonical_beta_rg=None):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    if len(glob.glob(pat)) > 0:
        return True
    if seed == 0 and canonical_beta_rg is not None:
        for root in (BETA_ROOT, HF_ROOT):
            if len(glob.glob(os.path.join(root, canonical_beta_rg, '*', 'DONE'))) > 0:
                return True
    return False


def find_wm_dir(dtag, env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'mb_iql_wm_v2_{dtag}_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained v2 world model params_0.pkl for {dtag} {env_name}')


def build_jobs(seeds, beta=0.5, clip_max=100.0, env_filter=None, extra_f_only=False):
    jobs = []
    btag = 'b0p5_clip100'
    # Ordered highest-signal (H, f) pairs first, covering all f in {0.10, 0.25, 0.50} x H in {1, 5}.
    base_variants = [
        ('fwd', 'forward', 1, 0.10, 'f10'),
        ('rev', 'reverse', 1, 0.10, 'f10'),
        ('fwd', 'forward', 5, 0.25, 'f25'),
        ('rev', 'reverse', 5, 0.25, 'f25'),
    ]
    extra_variants = [
        ('fwd', 'forward', 5, 0.10, 'f10'),
        ('rev', 'reverse', 5, 0.10, 'f10'),
        ('fwd', 'forward', 1, 0.25, 'f25'),
        ('rev', 'reverse', 1, 0.25, 'f25'),
        ('fwd', 'forward', 1, 0.50, 'f50'),
        ('rev', 'reverse', 1, 0.50, 'f50'),
        ('fwd', 'forward', 5, 0.50, 'f50'),
        ('rev', 'reverse', 5, 0.50, 'f50'),
    ]
    mb_variants = extra_variants if extra_f_only else (base_variants + extra_variants)
    for seed in seeds:
        for short, env_base, canonical_g in ENVS:
            if env_filter and short not in env_filter:
                continue
            env_name = env_base.replace('-v0', '-singletask-task1-v0')
            ddir = os.path.join(DATASET_ROOT, env_base)
            for g in GAMMAS:
                gt = g_tag(g)
                if not extra_f_only:
                    # 1. Base IQL (real data only)
                    rg_iql = f'iql_gamma_{gt}_{env_name}'
                    jid_iql = f'gam-iql-{gt}-{short}-s{seed}'
                    cmd_iql = [
                        VENV_PY, 'main.py',
                        '--agent=agents/iql.py',
                        f'--env_name={env_name}',
                        f'--dataset_dir={ddir}',
                        f'--save_dir={SAVE_ROOT}',
                        f'--run_group={rg_iql}',
                        f'--job_id={jid_iql}',
                        f'--seed={seed}',
                        '--offline_steps=1000000',
                        '--eval_interval=100000',
                        '--eval_episodes=15',
                        '--save_interval=250000',
                        '--keep_last_checkpoint_only=True',
                        '--delete_checkpoints_on_finish=True',
                        '--video_episodes=0',
                        '--wandb_mode=offline',
                        '--normalize_obs=False',
                        f'--agent.discount={g}',
                    ]
                    jobs.append(dict(run_group=rg_iql, job_id=jid_iql, seed=seed, canonical_beta_rg=None, cmd=cmd_iql))

                # 2-5. MB-IQL v2 (Fwd/Rev x H=1 f=0.10, H=5 f=0.25)
                for dtag, direction, H, f_val, f_tag in mb_variants:
                    wm_dir = find_wm_dir(dtag, env_name)
                    rg = f'mb_iql_v2_{dtag}_H{H}_{f_tag}_{btag}_{gt}_{env_name}'
                    jid = f'gam-{dtag}-H{H}-{f_tag}-{gt}-{short}-s{seed}'
                    canonical_rg = (
                        f'mb_iql_v2_{dtag}_H{H}_{f_tag}_{btag}_{env_name}'
                        if abs(g - canonical_g) < 1e-9 else None
                    )
                    cmd = [
                        VENV_PY, 'main_mbpo.py',
                        '--agent=agents/mb_iql.py',
                        f'--env_name={env_name}',
                        f'--dataset_dir={ddir}',
                        f'--save_dir={SAVE_ROOT}',
                        f'--run_group={rg}',
                        f'--job_id={jid}',
                        f'--seed={seed}',
                        f'--restore_path={wm_dir}',
                        '--restore_epoch=0',
                        '--offline_steps=1000000',
                        '--eval_interval=100000',
                        '--eval_episodes=15',
                        '--save_interval=250000',
                        '--keep_last_checkpoint_only=True',
                        '--delete_checkpoints_on_finish=True',
                        '--video_episodes=0',
                        '--wandb_mode=offline',
                        '--normalize_obs=False',
                        '--staged_warmup_steps=200000',
                        '--mb_rollout_freq=100000',
                        '--mb_batch_size=50000',
                        '--mb_retain_epoch=5',
                        f'--agent.direction={direction}',
                        f'--agent.discount={g}',
                        f'--agent.rollout_steps={H}',
                        f'--agent.model_data_fraction={f_val}',
                        '--agent.num_candidates=16',
                        '--agent.weight_mode=softmax',
                        f'--agent.weight_temperature={beta}',
                        f'--agent.weight_clip_max={clip_max}',
                        '--agent.rollout_chunk=1024',
                        '--agent.model_normalize_obs=True',
                        '--agent.model_lr_schedule=cosine',
                        '--agent.model_warmup_steps=5000',
                        '--agent.model_ema_decay=0.999',
                        '--agent.model_train_steps=300000',
                    ]
                    jobs.append(dict(run_group=rg, job_id=jid, seed=seed, canonical_beta_rg=canonical_rg, cmd=cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=3)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--envs', type=str, default='')
    ap.add_argument('--extra_f_only', action='store_true')
    args = ap.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(seeds, env_filter=env_filter, extra_f_only=args.extra_f_only)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'], j['seed'], j['canonical_beta_rg'])]
    done_init = len(jobs) - len(todo)
    print(
        f'[MB-v2-Gamma] seeds={seeds} total={len(jobs)} already_done={done_init} '
        f'remaining={len(todo)} gpus={gpu_ids} x {args.workers_per_gpu}',
        flush=True,
    )
    if not todo:
        return

    q = queue.Queue()
    for j in todo:
        q.put(j)

    failed = []
    lock = threading.Lock()
    done_count = [done_init]

    def worker(gpu_id, slot_id):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.28'
        env['MUJOCO_GL'] = 'egl'
        env['WANDB_MODE'] = 'offline'
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            if is_done(job['run_group'], job['job_id'], job['seed'], job['canonical_beta_rg']):
                q.task_done()
                continue
            t0 = time.time()
            log_path = os.path.join(LOG_DIR, f"{job['job_id']}.log")
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                if proc.returncode == 0 and is_done(job['run_group'], job['job_id'], job['seed'], job['canonical_beta_rg']):
                    done_count[0] += 1
                    print(f"[MB-v2-Gamma] OK ({done_count[0]}/{len(jobs)}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[MB-v2-Gamma] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = []
    for g in gpu_ids:
        for s in range(args.workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f'=== MB-v2-GAMMA SWEEP DONE! done={done_count[0]}/{len(jobs)} fails={len(failed)} ===', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
