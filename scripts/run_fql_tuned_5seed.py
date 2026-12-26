#!/usr/bin/env python3
"""Run 5-seed x 25-task Stitch-Tuned FQL baseline with preemption-safe resume.

- Stage 1 (3 quick Task-1 checks): PointMaze-Large at gamma=0.99, alpha in {3.0, 1.0, 0.3}
  (prior sweep only tested gamma=0.999 on PM-L, where a1_g999=8.9% L3 / 26.7% Pk and a0.3_g999=6.7% L3 / 100% Pk).
- Stage 2 (75 runs): PM-M, AM-M, AM-L x 5 tasks x 5 seeds with alpha=3.0, discount=0.99, q_agg=min.
- Stage 3 (25 runs): PM-L x 5 tasks x 5 seeds using the winning (alpha, discount) from Stage 1 + prior g999 sweep.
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


def run_pool(jobs, num_gpus, workers_per_gpu, label):
    os.makedirs(LOG_DIR, exist_ok=True)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'])]
    done_init = len(jobs) - len(todo)
    print(f'[{label}] total={len(jobs)}, already_done={done_init}, remaining={len(todo)}', flush=True)
    if not todo:
        return []

    q = queue.Queue()
    for j in todo:
        q.put(j)

    failed = []
    lock = threading.Lock()
    completed = [done_init]

    def worker(gpu_id, slot_id):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        env['XLA_PYTHON_CLIENT_MEM_FRACTION'] = f'{0.85 / workers_per_gpu:.2f}'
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
                    completed[0] += 1
                    print(f"[{label}] OK ({completed[0]}/{len(jobs)}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[{label}] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = []
    for g in range(num_gpus):
        for s in range(workers_per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num_gpus', type=int, default=8)
    ap.add_argument('--workers_per_gpu', type=int, default=4)
    args = ap.parse_args()

    # Stage 1: 3 quick PM-L Task-1 Seed-0 gamma=0.99 checks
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

    # Run Stage 1 + Stage 2? Run Stage 1 first (3 jobs take only ~4-5 min on 3 GPUs, or run in parallel!)
    # Actually run Stage 1 first so Stage 2 + Stage 3 can all run together cleanly in one big balanced pool!
    print('=== Stage 1: 3 PM-L gamma=0.99 Task-1 probes ===', flush=True)
    f1 = run_pool(probe_jobs, min(args.num_gpus, 3), 1, 'Stage1-PML-Probe')

    # Pick best PM-L (alpha, discount) across Stage 1 + prior g999 results
    candidates = [
        # Prior verified Task-1 Seed-0 results at gamma=0.999:
        ('a1p0_g999', 1.0, 0.999, 8.89, 26.67),
        ('a0p3_g999', 0.3, 0.999, 6.67, 100.0),
    ]
    for pj in probe_jobs:
        l3, pk = read_eval_l3_pk(pj['run_group'], pj['job_id'])
        candidates.append((pj['tag'], pj['alpha'], pj['discount'], l3, pk))
        print(f"  PM-L probe {pj['tag']}: L3={l3:.2f}% Pk={pk:.2f}%", flush=True)

    # Prefer highest L3; tie-break by Peak; if L3 within 2pp of a3p0_g99 and a3p0_g99 >= 20%, prefer uniform a3p0_g99
    candidates.sort(key=lambda x: (x[3], x[4]), reverse=True)
    best_tag, best_a, best_g, best_l3, best_pk = candidates[0]
    print(f"=== Selected PM-L HP: {best_tag} (alpha={best_a}, discount={best_g}; T1 s0 L3={best_l3:.1f}%, Pk={best_pk:.1f}%) ===", flush=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)
    with open(os.path.join(SAVE_ROOT, 'pml_selected_hp.json'), 'w') as f:
        json.dump(dict(selected=dict(tag=best_tag, alpha=best_a, discount=best_g, l3=best_l3, pk=best_pk), all_candidates=candidates), f, indent=2)

    # Stage 2 + 3: Full 5-seed x 5-task runs for PM-M, AM-M, AM-L (alpha=3.0, g=0.99) + PM-L (selected)
    all_jobs = []
    for short, env_base in ENVS_A3_G99:
        for t in range(1, 6):
            for s in range(5):
                env_name = env_base.replace('-v0', f'-singletask-task{t}-v0')
                rg = f'fql_tuned_{env_name}'
                jid = f'fql-tuned-{short}-t{t}-s{s}'
                all_jobs.append(dict(
                    run_group=rg, job_id=jid,
                    cmd=make_cmd(env_base, t, s, 3.0, 0.99, rg, jid),
                ))
    for t in range(1, 6):
        for s in range(5):
            env_name = pml_base.replace('-v0', f'-singletask-task{t}-v0')
            rg = f'fql_tuned_{env_name}'
            jid = f'fql-tuned-{pml_short}-t{t}-s{s}'
            all_jobs.append(dict(
                run_group=rg, job_id=jid,
                cmd=make_cmd(pml_base, t, s, best_a, best_g, rg, jid),
            ))

    print(f'=== Stage 2+3: {len(all_jobs)} FQL 5-seed stitch-tuned runs ===', flush=True)
    f2 = run_pool(all_jobs, args.num_gpus, args.workers_per_gpu, 'FQL-Tuned-5Seed')
    print(f'=== ALL DONE! probe_fails={len(f1)} main_fails={len(f2)} ===', flush=True)
    if f1 or f2:
        sys.exit(1)


if __name__ == '__main__':
    main()
