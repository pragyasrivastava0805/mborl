#!/usr/bin/env python3
"""Run 5-seed x 25-task Stitch-Tuned FQL baseline with full 8-GPU utilization & preemption-safe resume.

- Stage 1 (3 Task-1 PM-L gamma=0.99 probes): runs/waits in parallel with Stage 2 (zero idle GPUs!).
- Stage 2 (75 runs): PM-M, AM-M, AM-L x 5 tasks x 5 seeds with alpha=3.0, discount=0.99, q_agg=min.
- Stage 3 (25 runs): PM-L x 5 tasks x 5 seeds automatically enqueued once all 3 Stage-1 probes write DONE.
- HM-M already completed 25 runs at its optimal alpha=30.0, discount=0.995, q_agg=mean (44.6 +/- 3.5%).
"""
import argparse
import csv
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time

REPO_DIR = os.path.expanduser('~/mborl-baselines')
VENV_PY = os.path.expanduser('~/mborl-baselines/.venv/bin/python')
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_fql_tuned_1m')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_fql_tuned')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS_A3_G99 = [
    ('pm_m', 'pointmaze-medium-stitch-v0'),
    ('am_m', 'antmaze-medium-stitch-v0'),
    ('am_l', 'antmaze-large-stitch-v0'),
]
PML_ENV = ('pm_l', 'pointmaze-large-stitch-v0')


def find_dataset_dir(env_base):
    p = os.path.join(DATASET_ROOT, env_base)
    return p if os.path.isdir(p) else None


def is_done(run_group, job_id):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    return len(glob.glob(pat)) > 0


def is_running(job_id):
    out = subprocess.run(['pgrep', '-f', f'--job_id={job_id}'], capture_output=True, text=True)
    return out.returncode == 0 and bool(out.stdout.strip())


def read_eval_l3_pk(run_group, job_id):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'eval.csv')
    matches = glob.glob(pat)
    if not matches:
        return 0.0, 0.0
    with open(matches[0]) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0.0, 0.0
    col = [k for k in rows[0] if 'success' in k][0]
    vals = [float(r[col]) * 100.0 for r in rows]
    return sum(vals[-3:]) / min(3, len(vals)), max(vals)


def make_cmd(env_base, task_id, seed, alpha, discount, run_group, job_id):
    env_name = env_base.replace('-v0', f'-singletask-task{task_id}-v0')
    cmd = [
        VENV_PY, 'main.py',
        '--agent=agents/fql.py',
        f'--env_name={env_name}',
        f'--save_dir={SAVE_ROOT}',
        f'--run_group={run_group}',
        f'--job_id={job_id}',
        f'--seed={seed}',
        '--offline_steps=1000000',
        '--eval_interval=100000',
        '--eval_episodes=15',
        '--save_interval=100000',
        '--keep_last_checkpoint_only=True',
        '--delete_checkpoints_on_finish=True',
        '--video_episodes=0',
        '--wandb_mode=offline',
        '--normalize_obs=False',
        f'--agent.alpha={alpha}',
        f'--agent.discount={discount}',
        '--agent.q_agg=min',
    ]
    ddir = find_dataset_dir(env_base)
    if ddir:
        cmd.append(f'--dataset_dir={ddir}')
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_gpus', type=int, default=8)
    ap.add_argument('--workers_per_gpu', type=int, default=4)
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    pml_short, pml_base = PML_ENV
    pml_probes = [
        (3.0, 0.99, 'a3p0_g99'),
        (1.0, 0.99, 'a1p0_g99'),
        (0.3, 0.99, 'a0p3_g99'),
    ]
    probe_jobs = []
    for alpha, disc, tag in pml_probes:
        rg = f'fql_probe_{tag}_{pml_base.replace("-v0", "-singletask-task1-v0")}'
        jid = f'fql-probe-{tag}-pml-t1-s0'
        probe_jobs.append(dict(
            run_group=rg, job_id=jid, alpha=alpha, discount=disc, tag=tag,
            cmd=make_cmd(pml_base, 1, 0, alpha, disc, rg, jid),
        ))

    q = queue.Queue()
    # Enqueue any probe jobs that are neither done nor already running
    for pj in probe_jobs:
        if not is_done(pj['run_group'], pj['job_id']) and not is_running(pj['job_id']):
            q.put(pj)

    # Enqueue all 75 Stage-2 jobs (PM-M, AM-M, AM-L at alpha=3.0, discount=0.99) IMMEDIATELY
    stage2_jobs = []
    for short, env_base in ENVS_A3_G99:
        for t in range(1, 6):
            for s in range(5):
                env_name = env_base.replace('-v0', f'-singletask-task{t}-v0')
                rg = f'fql_tuned_{env_name}'
                jid = f'fql-tuned-{short}-t{t}-s{s}'
                j = dict(run_group=rg, job_id=jid, cmd=make_cmd(env_base, t, s, 3.0, 0.99, rg, jid))
                stage2_jobs.append(j)
                if not is_done(rg, jid) and not is_running(jid):
                    q.put(j)

    pml_enqueued = threading.Event()
    failed = []
    lock = threading.Lock()
    done_count = [sum(1 for j in stage2_jobs if is_done(j['run_group'], j['job_id']))]
    total_main = [100]

    def pml_feeder():
        # Wait until all 3 Stage-1 probes have written DONE
        while not all(is_done(pj['run_group'], pj['job_id']) for pj in probe_jobs):
            time.sleep(10)
        candidates = [
            ('a1p0_g999', 1.0, 0.999, 8.89, 26.67),
            ('a0p3_g999', 0.3, 0.999, 6.67, 100.0),
        ]
        for pj in probe_jobs:
            l3, pk = read_eval_l3_pk(pj['run_group'], pj['job_id'])
            candidates.append((pj['tag'], pj['alpha'], pj['discount'], l3, pk))
            print(f"  PM-L probe {pj['tag']}: L3={l3:.2f}% Pk={pk:.2f}%", flush=True)
        candidates.sort(key=lambda x: (x[3], x[4]), reverse=True)
        best_tag, best_a, best_g, best_l3, best_pk = candidates[0]
        print(f"=== Selected PM-L HP: {best_tag} (alpha={best_a}, discount={best_g}; T1 s0 L3={best_l3:.1f}%, Pk={best_pk:.1f}%) ===", flush=True)
        with open(os.path.join(SAVE_ROOT, 'pml_selected_hp.json'), 'w') as f:
            json.dump(dict(selected=dict(tag=best_tag, alpha=best_a, discount=best_g, l3=best_l3, pk=best_pk), all_candidates=candidates), f, indent=2)
        for t in range(1, 6):
            for s in range(5):
                env_name = pml_base.replace('-v0', f'-singletask-task{t}-v0')
                rg = f'fql_tuned_{env_name}'
                jid = f'fql-tuned-{pml_short}-t{t}-s{s}'
                if is_done(rg, jid):
                    with lock:
                        done_count[0] += 1
                elif not is_running(jid):
                    q.put(dict(run_group=rg, job_id=jid, cmd=make_cmd(pml_base, t, s, best_a, best_g, rg, jid)))
        pml_enqueued.set()

    threading.Thread(target=pml_feeder, daemon=True).start()

    def worker(gpu_id, slot_id):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = f'{0.85 / args.workers_per_gpu:.2f}'
        env['MUJOCO_GL'] = 'egl'
        env['WANDB_MODE'] = 'offline'
        while True:
            try:
                job = q.get(timeout=5)
            except queue.Empty:
                if pml_enqueued.is_set() and q.empty():
                    return
                continue
            if is_done(job['run_group'], job['job_id']) or is_running(job['job_id']):
                q.task_done()
                continue
            t0 = time.time()
            log_path = os.path.join(LOG_DIR, f"{job['job_id']}.log")
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                if proc.returncode == 0 and is_done(job['run_group'], job['job_id']):
                    if job['job_id'].startswith('fql-tuned-'):
                        done_count[0] += 1
                    print(f"[FQL] OK ({done_count[0]}/{total_main[0]}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[FQL] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    print(f"=== Launching parallel FQL pool: {args.num_gpus} GPUs x {args.workers_per_gpu} workers (Stage 2 active immediately; Stage 3 auto-enqueues after 3 PM-L probes) ===", flush=True)
    threads = []
    for g in range(args.num_gpus):
        # Leave 1 slot headroom on GPUs 0-2 if external probes are running there (4 total/GPU easily fits 23GB L4, FQL uses <1GB!)
        n_slots = args.workers_per_gpu - (1 if g < 3 and any(is_running(pj['job_id']) for pj in probe_jobs) else 0)
        for s in range(n_slots):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f"=== ALL DONE! main_done={done_count[0]}/{total_main[0]} fails={len(failed)} ===", flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
