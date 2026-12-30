#!/usr/bin/env python3
r"""Run Global Trajectory Selection (implicit anchor selection) A/B sweep for MB-IQL v2.

Reuses all 10 converged v2 pure-flow world models (5 Reverse + 5 Forward) under
~/mborl-baselines/exp_wm_v2/scalembrl with ZERO additional world-model pretraining.

Single-variable causal comparison against our completed Per-Anchor MB-IQL v2 runs:
  Wave 1 (25 runs, ~2.5h on 24 GPU slots):
    1. Global Reverse H=5 f=0.25 at beta in {0.50, 1.00, 2.00} (Wmax=100) — paired vs Per-Anchor Rev 51.1% Loco / 57.3% All-5
    2. Global Reverse H=1 f=0.10 at beta=0.50 (Wmax=100) — tests whether implicit anchor selection fixes H=1 Reverse
    3. Global Forward H=5 f=0.10 at beta=0.50 (Wmax=100) — paired vs best Per-Anchor Fwd 65.9% Loco / 52.9% All-5
  Wave 2 (--include_wave2, +15 runs, ~1.5h):
    4. Global Reverse H=5 f=0.50 at beta=0.50 (Wmax=100)
    5. Global Reverse H=5 f=0.25 at beta=1.00, Wmax=0 (unclipped global softmax control)
    6. Global Forward H=5 f=0.25 at beta=0.50 (Wmax=100)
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_global_resample')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_global_resample')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
]

# Tuple: (dtag, direction, H, f_val, f_tag, beta, b_tag, clip_max, clip_tag)
# Strictly symmetric Forward vs. Reverse pairs under Global Trajectory Selection.
WAVE1 = [
    ('rev', 'reverse', 5, 0.25, 'f25', 0.50, 'b0p5', 100.0, 'clip100'),
    ('fwd', 'forward', 5, 0.25, 'f25', 0.50, 'b0p5', 100.0, 'clip100'),
    ('rev', 'reverse', 5, 0.10, 'f10', 0.50, 'b0p5', 100.0, 'clip100'),
    ('fwd', 'forward', 5, 0.10, 'f10', 0.50, 'b0p5', 100.0, 'clip100'),
    ('rev', 'reverse', 5, 0.25, 'f25', 1.00, 'b1p0', 100.0, 'clip100'),
    ('fwd', 'forward', 5, 0.25, 'f25', 1.00, 'b1p0', 100.0, 'clip100'),
]

WAVE2 = [
    ('rev', 'reverse', 1, 0.10, 'f10', 0.50, 'b0p5', 100.0, 'clip100'),
    ('fwd', 'forward', 1, 0.10, 'f10', 0.50, 'b0p5', 100.0, 'clip100'),
    ('rev', 'reverse', 5, 0.50, 'f50', 0.50, 'b0p5', 100.0, 'clip100'),
    ('fwd', 'forward', 5, 0.50, 'f50', 0.50, 'b0p5', 100.0, 'clip100'),
    ('rev', 'reverse', 5, 0.25, 'f25', 2.00, 'b2p0', 100.0, 'clip100'),
    ('fwd', 'forward', 5, 0.25, 'f25', 2.00, 'b2p0', 100.0, 'clip100'),
]


def is_done(run_group, job_id):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    return len(glob.glob(pat)) > 0


def find_wm_dir(dtag, env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'mb_iql_wm_v2_{dtag}_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained v2 world model params_0.pkl for {dtag} {env_name}')


def build_jobs(seeds, include_wave2=False, wave2_only=False, env_filter=None):
    variants = WAVE2 if wave2_only else (WAVE1 + (WAVE2 if include_wave2 else []))
    jobs = []
    for seed in seeds:
        for dtag, direction, H, f_val, f_tag, beta, b_tag, clip_max, clip_tag in variants:
            for short, env_base, discount in ENVS:
                if env_filter and short not in env_filter:
                    continue
                env_name = env_base.replace('-v0', '-singletask-task1-v0')
                ddir = os.path.join(DATASET_ROOT, env_base)
                wm_dir = find_wm_dir(dtag, env_name)
                rg = f'mb_iql_v2_global_{dtag}_H{H}_{f_tag}_{b_tag}_{clip_tag}_{env_name}'
                jid = f'glob-{dtag}-H{H}-{f_tag}-{b_tag}-{clip_tag}-{short}-s{seed}'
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
                    f'--agent.discount={discount}',
                    f'--agent.rollout_steps={H}',
                    f'--agent.model_data_fraction={f_val}',
                    '--agent.num_candidates=16',
                    '--agent.weight_mode=softmax',
                    f'--agent.weight_temperature={beta}',
                    f'--agent.weight_clip_max={clip_max}',
                    '--agent.resample_scope=global',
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
    ap.add_argument('--workers_per_gpu', type=int, default=3)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--include_wave2', action='store_true')
    ap.add_argument('--wave2_only', action='store_true')
    ap.add_argument('--envs', type=str, default='')
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(seeds, include_wave2=args.include_wave2, wave2_only=args.wave2_only, env_filter=env_filter)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    print(
        f'[MB-v2-Global] seeds={seeds} total={len(jobs)} already_done={len(jobs)-len(todo)} '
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
            log_path = os.path.join(LOG_DIR, f'{jid}.log')
            print(f'[MB-v2-Global GPU {gpu_id}.{slot_id}] START {jid} (rem={q.qsize()})', flush=True)
            js = time.time()
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = (time.time() - js) / 60.0
            if proc.returncode == 0:
                print(f'[MB-v2-Global GPU {gpu_id}.{slot_id}] DONE  {jid} ({dt:.1f}m)', flush=True)
            else:
                print(f'[MB-v2-Global GPU {gpu_id}.{slot_id}] FAIL  {jid} rc={proc.returncode} ({dt:.1f}m)', flush=True)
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
    print(f'[MB-v2-Global] Finished in {(time.time() - t0)/60.0:.1f}m (failed={len(failed)})', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
