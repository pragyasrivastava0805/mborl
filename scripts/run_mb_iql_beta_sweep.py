#!/usr/bin/env python3
r"""Run AWR-clipped soft-sampling beta sweep (BoN -> soft -> Uniform) on converged v2 world models.

Reuses the 10 converged v2 pure-flow world models (300k steps, batch=1024, normalized inputs,
cosine LR, EMA weights; epoch=0) under ~/mborl-baselines/exp_wm_v2/scalembrl.
Tests two regimes across all 5 OGBench stitch environments (Task 1, Seed 0):
  - Regime A (H=1, f=0.10): beta in {BoN, 0.05, 0.1, 0.25, 0.5, 1.0, Uniform} -> 70 runs
  - Regime B (H=5, f=0.25): beta in {BoN, 0.1, 0.25, 0.5, 1.0, Uniform}       -> 60 runs
All soft-sampling runs use AWR-style weight clipping: weight_clip_max=100.0 -> p_k \propto min(exp(U/beta), 100).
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_beta_sweep')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_beta_sweep')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
]

# (tag, weight_mode, weight_temperature, weight_clip_max)
BETA_GRID_H1 = [
    ('bon', 'argmax', 1.0, 0.0),
    ('b0p05_clip100', 'softmax', 0.05, 100.0),
    ('b0p1_clip100', 'softmax', 0.1, 100.0),
    ('b0p25_clip100', 'softmax', 0.25, 100.0),
    ('b0p5_clip100', 'softmax', 0.5, 100.0),
    ('b1p0_clip100', 'softmax', 1.0, 100.0),
    ('unif', 'uniform', 1.0, 0.0),
]
BETA_GRID_H5 = [
    ('bon', 'argmax', 1.0, 0.0),
    ('b0p1_clip100', 'softmax', 0.1, 100.0),
    ('b0p25_clip100', 'softmax', 0.25, 100.0),
    ('b0p5_clip100', 'softmax', 0.5, 100.0),
    ('b1p0_clip100', 'softmax', 1.0, 100.0),
    ('unif', 'uniform', 1.0, 0.0),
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


def build_jobs(only_h1_clip=False):
    jobs = []
    regimes = [
        (1, 0.10, 'f10', BETA_GRID_H1),
        (5, 0.25, 'f25', BETA_GRID_H5),
    ]
    for H, f_val, f_tag, grid in regimes:
        if only_h1_clip and H != 1:
            continue
        for btag, wmode, wtemp, wclip in grid:
            if only_h1_clip and wclip <= 0.0:
                continue
            for direction, dtag in [('forward', 'fwd'), ('reverse', 'rev')]:
                for short, env_base, disc in ENVS:
                    env_name = env_base.replace('-v0', '-singletask-task1-v0')
                    wm_dir = find_wm_dir(dtag, env_name)
                    rg = f'mb_iql_v2_{dtag}_H{H}_{f_tag}_{btag}_{env_name}'
                    jid = f'mbbetav2-{dtag}-H{H}-{f_tag}-{btag}-{short}-s0'
                    ddir = os.path.join(DATASET_ROOT, env_base)
                    cmd = [
                        VENV_PY, 'main_mbpo.py',
                        '--agent=agents/mb_iql.py',
                        f'--env_name={env_name}',
                        f'--dataset_dir={ddir}',
                        f'--save_dir={SAVE_ROOT}',
                        f'--run_group={rg}',
                        f'--job_id={jid}',
                        '--seed=0',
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
                        f'--agent.discount={disc}',
                        f'--agent.rollout_steps={H}',
                        f'--agent.model_data_fraction={f_val}',
                        '--agent.num_candidates=16',
                        f'--agent.weight_mode={wmode}',
                        f'--agent.weight_temperature={wtemp}',
                        f'--agent.weight_clip_max={wclip}',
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
    ap.add_argument('--only_h1_clip', action='store_true')
    args = ap.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(only_h1_clip=args.only_h1_clip)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    done_init = len(jobs) - len(todo)
    print(f'[MB-Beta] total={len(jobs)}, already_done={done_init}, remaining={len(todo)}, gpus={gpu_ids} x {args.workers_per_gpu}', flush=True)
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
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = f'{0.85 / args.workers_per_gpu:.2f}'
        env['MUJOCO_GL'] = 'egl'
        env['WANDB_MODE'] = 'offline'
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            log_path = os.path.join(LOG_DIR, f"{job['job_id']}.log")
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                if proc.returncode == 0 and is_done(job['run_group'], job['job_id']):
                    done_count[0] += 1
                    print(f"[MB-Beta] OK ({done_count[0]}/{len(jobs)}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[MB-Beta] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = []
    for g in gpu_ids:
        for s in range(args.workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f'=== MB-BETA SWEEP DONE! done={done_count[0]}/{len(jobs)} fails={len(failed)} ===', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
