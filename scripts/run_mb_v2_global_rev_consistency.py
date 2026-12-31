#!/usr/bin/env python3
r"""Run Global Trajectory Selection Reverse MB-IQL v2 with Forward-Model Consistency Filtering.

Tests whether filtering unphysical reverse jumps (low-V(s_0) backward teleports) before the
global 800k-candidate softmax improves Global Reverse at our champion setting (H=5, f=0.25, beta=1.0, Wmax=100):
  1. Cycle Top-50% (cycle_k50): per-anchor top 8/16 by full H-step cycle error
  2. Adaptive Step p95 (step_p95): global holdout 95th-percentile 1-step forward consistency threshold

Reuses all 10 converged v2 pure-flow world models (5 Reverse + 5 Forward) under
~/mborl-baselines/exp_wm_v2/scalembrl with ZERO additional world-model pretraining.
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_global_rev_consistency')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_global_rev_consistency')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
]

# Tuple: (mode, keep_frac, val_pct, cal_mode, eps_tol, ctag, H, f_val, f_tag)
# Locked Method B + eps_tol floor first, followed by Method A, Method B (no floor), and Cycle Top-50%
VARIANTS = [
    ('step', 1.00, 95.0, 'roundtrip', 0.01, 'step_rt_p95_eps0p01', 5, 0.25, 'f25'),  # Unified: max(Q_95(e_rt), 0.01)
    ('step', 1.00, 95.0, 'real', 0.0, 'step_p95', 5, 0.25, 'f25'),                   # Method A: Real Holdout Conformal Quantile
    ('step', 1.00, 95.0, 'roundtrip', 0.0, 'step_rt_p95', 5, 0.25, 'f25'),           # Method B: In-Dist Round-Trip Quantile
    ('cycle', 0.50, 0.0, 'real', 0.0, 'cycle_k50', 5, 0.25, 'f25'),
]


def b_tag(beta, clip_max):
    s = f'{beta:.2f}'.rstrip('0')
    if s.endswith('.'):
        s += '0'
    return 'b' + s.replace('.', 'p') + f'_clip{int(clip_max)}'


def is_done(save_root, run_group, job_id):
    pat = os.path.join(save_root, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    return len(glob.glob(pat)) > 0


def find_wm_dir(dtag, env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'mb_iql_wm_v2_{dtag}_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained v2 world model params_0.pkl for {dtag} {env_name}')


def build_jobs(seeds, beta=1.0, clip_max=100.0, warmup_steps=200000, save_root=SAVE_ROOT, variant_filter=None, env_filter=None):
    jobs = []
    btag = b_tag(beta, clip_max)
    bshort = btag.split('_')[0]
    w_suffix = '' if warmup_steps == 200000 else f'-w{warmup_steps // 1000}k'
    for seed in seeds:
        for mode, keep_frac, val_pct, cal_mode, eps_tol, ctag, H, f_val, f_tag in VARIANTS:
            if variant_filter and ctag not in variant_filter:
                continue
            for short, env_base, discount in ENVS:
                if env_filter and short not in env_filter:
                    continue
                env_name = env_base.replace('-v0', '-singletask-task1-v0')
                ddir = os.path.join(DATASET_ROOT, env_base)
                rev_wm = find_wm_dir('rev', env_name)
                fwd_wm = find_wm_dir('fwd', env_name)
                rg = f'mb_iql_v2_global_rev_cons_{ctag}_H{H}_{f_tag}_{btag}_{env_name}'
                jid = f'grcons-{ctag}-H{H}-{f_tag}-{bshort}-{short}-s{seed}{w_suffix}'
                cmd = [
                    VENV_PY, 'main_mbpo.py',
                    '--agent=agents/mb_iql.py',
                    f'--env_name={env_name}',
                    f'--dataset_dir={ddir}',
                    f'--save_dir={save_root}',
                    f'--run_group={rg}',
                    f'--job_id={jid}',
                    f'--seed={seed}',
                    f'--restore_path={rev_wm}',
                    '--restore_epoch=0',
                    f'--consistency_restore_path={fwd_wm}',
                    '--consistency_restore_epoch=0',
                    '--offline_steps=1000000',
                    '--eval_interval=100000',
                    '--eval_episodes=15',
                    '--save_interval=250000',
                    '--keep_last_checkpoint_only=True',
                    '--delete_checkpoints_on_finish=True',
                    '--video_episodes=0',
                    '--wandb_mode=offline',
                    '--normalize_obs=False',
                    f'--staged_warmup_steps={warmup_steps}',
                    '--mb_rollout_freq=100000',
                    '--mb_batch_size=50000',
                    '--mb_retain_epoch=5',
                    '--agent.direction=reverse',
                    f'--agent.discount={discount}',
                    f'--agent.rollout_steps={H}',
                    f'--agent.model_data_fraction={f_val}',
                    '--agent.num_candidates=16',
                    '--agent.weight_mode=softmax',
                    f'--agent.weight_temperature={beta}',
                    f'--agent.weight_clip_max={clip_max}',
                    '--agent.resample_scope=global',
                    f'--agent.consistency_mode={mode}',
                    f'--agent.consistency_keep_frac={keep_frac}',
                    f'--agent.consistency_val_percentile={val_pct}',
                    f'--agent.consistency_cal_mode={cal_mode}',
                    f'--agent.consistency_eps_tol={eps_tol}',
                    '--agent.rollout_chunk=1024',
                    '--agent.model_normalize_obs=True',
                    '--agent.model_lr_schedule=cosine',
                    '--agent.model_warmup_steps=5000',
                    '--agent.model_ema_decay=0.999',
                    '--agent.model_train_steps=300000',
                ]
                jobs.append(dict(run_group=rg, job_id=jid, cmd=cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--warmup_steps', type=int, default=200000)
    ap.add_argument('--variants', type=str, default='')
    ap.add_argument('--envs', type=str, default='')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    variant_filter = [x.strip() for x in args.variants.split(',') if x.strip()] or None
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None

    if args.warmup_steps == 200000:
        save_root, log_dir = SAVE_ROOT, LOG_DIR
    else:
        wtag = f'w{args.warmup_steps // 1000}k'
        save_root = os.path.expanduser(f'~/mborl-baselines/exp_mb_v2_global_rev_consistency_{wtag}')
        log_dir = os.path.expanduser(f'~/mborl-baselines/logs_mb_v2_global_rev_consistency_{wtag}')

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_root, exist_ok=True)

    jobs = build_jobs(
        seeds,
        beta=args.beta,
        warmup_steps=args.warmup_steps,
        save_root=save_root,
        variant_filter=variant_filter,
        env_filter=env_filter,
    )
    todo = [j for j in jobs if not is_done(save_root, j['run_group'], j['job_id'])]
    print(
        f'[MB-v2-Global-RevCons] warmup={args.warmup_steps} seeds={seeds} beta={args.beta} total={len(jobs)} '
        f'already_done={len(jobs)-len(todo)} remaining={len(todo)} gpus={gpu_ids} x {args.workers_per_gpu} '
        f'save_root={save_root}',
        flush=True,
    )
    if args.dry_run or not todo:
        return

    q = queue.Queue()
    for j in todo:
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
            jid = job['job_id']
            log_path = os.path.join(log_dir, f'{jid}.log')
            print(f'[MB-v2-Global-RevCons GPU {gpu_id}.{slot_id}] START {jid} (rem={q.qsize()})', flush=True)
            js = time.time()
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = (time.time() - js) / 60.0
            if proc.returncode == 0:
                print(f'[MB-v2-Global-RevCons GPU {gpu_id}.{slot_id}] DONE  {jid} ({dt:.1f}m)', flush=True)
            else:
                print(f'[MB-v2-Global-RevCons GPU {gpu_id}.{slot_id}] FAIL  {jid} rc={proc.returncode} ({dt:.1f}m)', flush=True)
                with lock:
                    failed.append((jid, proc.returncode))
            q.task_done()

    threads = []
    for g in gpu_ids:
        for s in range(args.workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f'[MB-v2-Global-RevCons] Finished in {(time.time() - t0)/60.0:.1f}m (failed={len(failed)})', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
