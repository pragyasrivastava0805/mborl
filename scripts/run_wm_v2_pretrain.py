#!/usr/bin/env python3
"""Pretrain all 10 upgraded pure-flow world models (5 stitch envs x forward/reverse) to full convergence.

Upgrades vs v1 (100k constant-LR, unnormalized inputs, batch=256):
  - Input state standardization inside the world model only (model_normalize_obs=True)
  - Warmup (5k) + cosine LR decay to 1% over 300k steps (model_lr_schedule='cosine')
  - 4x larger pretraining batch size (model_batch_size=1024 -> 307M transition views)
  - EMA weights for flow velocity fields & heads (model_ema_decay=0.999)
  - Periodic validation open-loop H=1, H=3, H=5 NRMSE logging every 50k steps in model.csv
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_wm_v2')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_wm_v2')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
]


def is_done(run_group, job_id):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'params_0.pkl')
    return len(glob.glob(pat)) > 0


def build_jobs(train_steps, batch_size):
    jobs = []
    # Put hardest/slowest locomotion envs first so the 8-GPU wave balances cleanly.
    order = ['hm_m', 'am_l', 'am_m', 'pm_l', 'pm_m']
    env_map = {e[0]: e for e in ENVS}
    for short in order:
        _, env_base, disc = env_map[short]
        env_name = env_base.replace('-v0', '-singletask-task1-v0')
        ddir = os.path.join(DATASET_ROOT, env_base)
        for direction, dtag in [('forward', 'fwd'), ('reverse', 'rev')]:
            rg = f'mb_iql_wm_v2_{dtag}_{env_name}'
            jid = f'wm-v2-{dtag}-{short}'
            cmd = [
                VENV_PY, 'main_mbpo.py',
                '--agent=agents/mb_iql.py',
                f'--env_name={env_name}',
                f'--dataset_dir={ddir}',
                f'--save_dir={SAVE_ROOT}',
                f'--run_group={rg}',
                f'--job_id={jid}',
                '--seed=0',
                '--offline_steps=0',
                '--eval_interval=0',
                '--save_interval=1000000',
                '--log_interval=10000',
                '--video_episodes=0',
                '--wandb_mode=offline',
                '--normalize_obs=False',
                '--staged_warmup_steps=1000000',
                f'--agent.direction={direction}',
                f'--agent.discount={disc}',
                '--agent.model_data_fraction=0.1',
                '--agent.model_normalize_obs=True',
                '--agent.model_lr_schedule=cosine',
                '--agent.model_warmup_steps=5000',
                '--agent.model_ema_decay=0.999',
                f'--agent.model_batch_size={batch_size}',
                f'--agent.model_train_steps={train_steps}',
                '--agent.model_eval_interval=50000',
            ]
            jobs.append(dict(run_group=rg, job_id=jid, cmd=cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--train_steps', type=int, default=300000)
    ap.add_argument('--batch_size', type=int, default=1024)
    args = ap.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(args.train_steps, args.batch_size)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    done_init = len(jobs) - len(todo)
    print(f'[WM-v2] total={len(jobs)}, already_done={done_init}, remaining={len(todo)}, gpus={gpu_ids}', flush=True)
    if not todo:
        return

    q = queue.Queue()
    for j in todo:
        q.put(j)

    failed = []
    lock = threading.Lock()
    done_count = [done_init]

    def worker(gpu_id):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.80'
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
                    print(f"[WM-v2] OK ({done_count[0]}/{len(jobs)}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[WM-v2] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpu_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'=== WM-v2 PRETRAIN DONE! done={done_count[0]}/{len(jobs)} fails={len(failed)} ===', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
