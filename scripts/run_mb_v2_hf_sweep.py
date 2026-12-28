#!/usr/bin/env python3
r"""Run full H in {1,2,3,4,5} x f in {0.10,0.25,0.50} sweep on converged v2 world models.

Reuses all 10 converged v2 pure-flow world models (300k steps, batch=1024, standardized inputs,
cosine LR, EMA=0.999) under ~/mborl-baselines/exp_wm_v2/scalembrl.
For seed=0, automatically skips (H=1, f=0.10) and (H=5, f=0.25) cells already completed at the
same beta in ~/mborl-baselines/exp_mb_v2_beta_sweep.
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
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_hf_sweep')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_hf_sweep')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
]

HORIZONS = [1, 2, 3, 4, 5]
FRACTIONS = [(0.10, 'f10'), (0.25, 'f25'), (0.50, 'f50')]


def beta_tag(weight_mode, beta, clip_max):
    if weight_mode == 'argmax':
        return 'bon'
    if weight_mode == 'uniform':
        return 'unif'
    bstr = f'{beta:g}'.replace('.', 'p')
    if 'p' not in bstr:
        bstr += 'p0'
    return f'b{bstr}_clip{int(round(clip_max))}' if clip_max > 0 else f'b{bstr}'


def is_done(run_group, job_id, seed):
    pat = os.path.join(SAVE_ROOT, 'scalembrl', run_group, f'*_{job_id}', 'DONE')
    if len(glob.glob(pat)) > 0:
        return True
    if seed == 0:
        beta_pat = os.path.join(BETA_ROOT, run_group, '*', 'DONE')
        if len(glob.glob(beta_pat)) > 0:
            return True
    return False


def find_wm_dir(dtag, env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'mb_iql_wm_v2_{dtag}_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained v2 world model params_0.pkl for {dtag} {env_name}')


def build_jobs(seeds, weight_mode, beta, clip_max, horizons=None):
    jobs = []
    btag = beta_tag(weight_mode, beta, clip_max)
    h_list = HORIZONS if horizons is None else horizons
    for seed in seeds:
        for H in h_list:
            for f_val, f_tag in FRACTIONS:
                for direction, dtag in [('forward', 'fwd'), ('reverse', 'rev')]:
                    for short, env_base, disc in ENVS:
                        env_name = env_base.replace('-v0', '-singletask-task1-v0')
                        wm_dir = find_wm_dir(dtag, env_name)
                        rg = f'mb_iql_v2_{dtag}_H{H}_{f_tag}_{btag}_{env_name}'
                        jid = f'mbhfv2-{dtag}-H{H}-{f_tag}-{btag}-{short}-s{seed}'
                        ddir = os.path.join(DATASET_ROOT, env_base)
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
                            f'--agent.discount={disc}',
                            f'--agent.rollout_steps={H}',
                            f'--agent.model_data_fraction={f_val}',
                            '--agent.num_candidates=16',
                            f'--agent.weight_mode={weight_mode}',
                            f'--agent.weight_temperature={beta}',
                            f'--agent.weight_clip_max={clip_max}',
                            '--agent.rollout_chunk=1024',
                            '--agent.model_normalize_obs=True',
                            '--agent.model_lr_schedule=cosine',
                            '--agent.model_warmup_steps=5000',
                            '--agent.model_ema_decay=0.999',
                            '--agent.model_train_steps=300000',
                        ]
                        jobs.append(dict(run_group=rg, job_id=jid, seed=seed, cmd=cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=3)
    ap.add_argument('--gpu_slots', type=str, default='', help='Optional per-GPU worker counts, e.g. 0:3,2:3,1:1')
    ap.add_argument('--horizons', type=str, default='1,2,3,4,5')
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--weight_mode', type=str, default='softmax')
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--clip_max', type=float, default=100.0)
    args = ap.parse_args()
    if args.gpu_slots.strip():
        slot_pairs = []
        for tok in args.gpu_slots.split(','):
            g_s, n_s = tok.strip().split(':')
            for s in range(int(n_s)):
                slot_pairs.append((int(g_s), s))
    else:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
        slot_pairs = [(g, s) for g in gpu_ids for s in range(args.workers_per_gpu)]
    horizons = [int(x.strip()) for x in args.horizons.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_ROOT, exist_ok=True)

    jobs = build_jobs(seeds, args.weight_mode, args.beta, args.clip_max, horizons=horizons)
    todo = [j for j in jobs if not is_done(j['run_group'], j['job_id'], j['seed'])]
    done_init = len(jobs) - len(todo)
    btag = beta_tag(args.weight_mode, args.beta, args.clip_max)
    print(
        f'[MB-v2-HF] btag={btag} horizons={horizons} seeds={seeds} total={len(jobs)} already_done={done_init} '
        f'remaining={len(todo)} workers={len(slot_pairs)}',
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
            t0 = time.time()
            log_path = os.path.join(LOG_DIR, f"{job['job_id']}.log")
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                if proc.returncode == 0 and is_done(job['run_group'], job['job_id'], job['seed']):
                    done_count[0] += 1
                    print(f"[MB-v2-HF] OK ({done_count[0]}/{len(jobs)}) gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
                else:
                    failed.append((job['job_id'], proc.returncode))
                    print(f"[MB-v2-HF] FAIL rc={proc.returncode} gpu={gpu_id} {dt/60:.1f}m {job['job_id']}", flush=True)
            q.task_done()

    threads = []
    for g, s in slot_pairs:
        t = threading.Thread(target=worker, args=(g, s), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    print(f'=== MB-v2-HF SWEEP DONE! done={done_count[0]}/{len(jobs)} fails={len(failed)} ===', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
