#!/usr/bin/env python3
r"""Run Reverse MB-IQL v2 with Forward-Model Consistency Filtering across all 5 OGBench stitch envs.

Reuses all 10 converged v2 pure-flow world models (5 Reverse + 5 Forward) under
~/mborl-baselines/exp_wm_v2/scalembrl with ZERO additional world-model pretraining.

Single-variable causal comparison against unfiltered Reverse MB-IQL v2 (beta=0.50, Wmax=100):
  1. H=5, f=0.25: step keep_frac=0.50 (top 8/16), step keep_frac=0.25 (top 4/16), cycle keep_frac=0.50
  2. H=5, f=0.50: step keep_frac=0.50 (top 8/16)
  3. H=1, f=0.25: step keep_frac=0.50 (top 8/16)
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_rev_consistency')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_rev_consistency')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
]

# Ordered by highest causal signal first:
# Tuple: (mode, keep_frac, val_pct, ctag, H, f_val, f_tag)
VARIANTS = [
    ('step', 1.00, 95.0, 'step_p95', 5, 0.25, 'f25'),
    ('step', 1.00, 90.0, 'step_p90', 5, 0.25, 'f25'),
    ('cycle', 1.00, 95.0, 'cycle_p95', 5, 0.25, 'f25'),
    ('step', 1.00, 95.0, 'step_p95', 5, 0.50, 'f50'),
    ('step', 1.00, 95.0, 'step_p95', 1, 0.25, 'f25'),
    ('step', 0.50, 0.0, 'step_k50', 5, 0.25, 'f25'),
    ('step', 0.25, 0.0, 'step_k25', 5, 0.25, 'f25'),
    ('cycle', 0.50, 0.0, 'cycle_k50', 5, 0.25, 'f25'),
    ('step', 0.50, 0.0, 'step_k50', 5, 0.50, 'f50'),
    ('step', 0.50, 0.0, 'step_k50', 1, 0.25, 'f25'),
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


def build_jobs(seeds, beta=0.5, clip_max=100.0, variant_filter=None, env_filter=None):
    jobs = []
    btag = 'b0p5_clip100'
    for seed in seeds:
        for mode, keep_frac, val_pct, ctag, H, f_val, f_tag in VARIANTS:
            if variant_filter and ctag not in variant_filter:
                continue
            for short, env_base, discount in ENVS:
                if env_filter and short not in env_filter:
                    continue
                env_name = env_base.replace('-v0', '-singletask-task1-v0')
                ddir = os.path.join(DATASET_ROOT, env_base)
                rev_wm = find_wm_dir('rev', env_name)
                fwd_wm = find_wm_dir('fwd', env_name)
                rg = f'mb_iql_v2_rev_cons_{ctag}_H{H}_{f_tag}_{btag}_{env_name}'
                jid = f'rcons-{ctag}-H{H}-{f_tag}-{short}-s{seed}'
                cmd = [
                    VENV_PY, 'main_mbpo.py',
                    '--agent=agents/mb_iql.py',
                    f'--env_name={env_name}',
                    f'--dataset_dir={ddir}',
                    f'--save_dir={SAVE_ROOT}',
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
                    '--staged_warmup_steps=200000',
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
                    f'--agent.consistency_mode={mode}',
                    f'--agent.consistency_keep_frac={keep_frac}',
                    f'--agent.consistency_val_percentile={val_pct}',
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
    ap.add_argument('--variants', type=str, default='')
    ap.add_argument('--envs', type=str, default='')
    args = ap.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    variant_filter = [x.strip() for x in args.variants.split(',') if x.strip()] or None
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(seeds, variant_filter=variant_filter, env_filter=env_filter)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    done_init = len(jobs) - len(todo)
    print(
        f'[MB-v2-RevCons] seeds={seeds} total={len(jobs)} already_done={done_init} '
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
            if is_done(job['run_group'], job['job_id']):
                q.task_done()
                continue
            t0 = time.time()
            log_path = os.path.join(LOG_DIR, f"{job['job_id']}.log")
            with open(log_path, 'a') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = (time.time() - t0) / 60.0
            with lock:
                if proc.returncode == 0 and is_done(job['run_group'], job['job_id']):
                    done_count[0] += 1
                    print(f"[MB-v2-RevCons] OK ({done_count[0]}/{len(jobs)}) gpu={gpu_id} {dt:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[MB-v2-RevCons] FAIL rc={proc.returncode} gpu={gpu_id} {dt:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = []
    for g in gpu_ids:
        for s in range(args.workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(2.0)

    for t in threads:
        t.join()

    print(f'[MB-v2-RevCons] FINISHED done={done_count[0]}/{len(jobs)} failed={len(failed)}', flush=True)
    if failed:
        print('FAILED:', failed, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
