#!/usr/bin/env python3
r"""Run the corrected Global Trajectory Selection (`resample_scope=global`) H x f x gamma sweep:
  H in {1, 5} x f in {0.10, 0.25, 0.50} x gamma in {0.99, 0.995, 0.999} x {Forward, Reverse} x 5 envs
  (180 cells total, Seed 0, beta=0.50, Wmax=100, reusing all 10 converged v2 pure-flow world models).

Automatically reuses any matching canonical-gamma cells already completed under
~/mborl-baselines/exp_mb_v2_global_resample/scalembrl so zero GPU-minutes are duplicated.

Optional `--include_mid_h` adds H in {2, 3, 4} x f in {0.10, 0.25, 0.50} at canonical gamma (+90 cells).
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
GLOBAL_W12_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_global_resample/scalembrl')
SAVE_ROOT = os.path.expanduser('~/mborl-baselines/exp_mb_v2_global_hfg_sweep')
LOG_DIR = os.path.expanduser('~/mborl-baselines/logs_mb_v2_global_hfg_sweep')
DATASET_ROOT = os.path.expanduser('~/ogbench/prepared')

ENVS = [
    ('am_m', 'antmaze-medium-stitch-v0', 0.99),
    ('am_l', 'antmaze-large-stitch-v0', 0.99),
    ('hm_m', 'humanoidmaze-medium-stitch-v0', 0.995),
    ('pm_l', 'pointmaze-large-stitch-v0', 0.999),
    ('pm_m', 'pointmaze-medium-stitch-v0', 0.99),
]

GAMMAS = [0.99, 0.995, 0.999]


def g_tag(g):
    return 'g' + f'{g:g}'.replace('.', 'p')


def b_tag(beta, clip_max):
    s = f'{beta:.2f}'.rstrip('0')
    if s.endswith('.'):
        s += '0'
    return 'b' + s.replace('.', 'p') + f'_clip{int(clip_max)}'


def is_done(save_root, run_group, job_id, seed, canonical_w12_rg=None):
    if len(glob.glob(os.path.join(save_root, 'scalembrl', run_group, f'*_{job_id}', 'DONE'))) > 0:
        return True
    if seed == 0 and canonical_w12_rg is not None:
        if len(glob.glob(os.path.join(GLOBAL_W12_ROOT, canonical_w12_rg, '*', 'DONE'))) > 0:
            return True
    return False


def find_wm_dir(dtag, env_name):
    matches = sorted(glob.glob(os.path.join(WM_ROOT, f'mb_iql_wm_v2_{dtag}_{env_name}', '*')))
    for m in matches:
        if os.path.exists(os.path.join(m, 'params_0.pkl')):
            return m
    raise FileNotFoundError(f'Missing pretrained v2 world model params_0.pkl for {dtag} {env_name}')


def build_jobs(seeds, betas=(0.50,), clip_max=100.0, warmup_steps=200000, save_root=SAVE_ROOT, env_filter=None, dir_filter=None, include_mid_h=False, non_canonical_only=False, canonical_only=False):
    # Order highest-signal (H, f) pairs first, symmetric Reverse & Forward
    hf_pairs = [
        (5, 0.25, 'f25'),
        (5, 0.10, 'f10'),
        (1, 0.10, 'f10'),
        (5, 0.50, 'f50'),
        (1, 0.25, 'f25'),
        (1, 0.50, 'f50'),
    ]
    dirs = [('rev', 'reverse'), ('fwd', 'forward')]
    if dir_filter:
        dirs = [d for d in dirs if d[0] in dir_filter]
    w_suffix = '' if warmup_steps == 200000 else f'-w{warmup_steps // 1000}k'
    allow_w12_reuse = (warmup_steps == 200000)

    jobs = []
    for seed in seeds:
        for beta in betas:
            btag = b_tag(beta, clip_max)
            bshort = btag.split('_')[0]
            # Phase 1: Full H in {1, 5} x f in {0.10, 0.25, 0.50} x gamma in {0.99, 0.995, 0.999} (180 cells per beta)
            for H, f_val, f_tag in hf_pairs:
                for dtag, direction in dirs:
                    for g in GAMMAS:
                        gt = g_tag(g)
                        for short, env_base, canonical_g in ENVS:
                            if env_filter and short not in env_filter:
                                continue
                            if non_canonical_only and abs(g - canonical_g) < 1e-9:
                                continue
                            if canonical_only and abs(g - canonical_g) >= 1e-9:
                                continue
                            env_name = env_base.replace('-v0', '-singletask-task1-v0')
                            ddir = os.path.join(DATASET_ROOT, env_base)
                            wm_dir = find_wm_dir(dtag, env_name)
                            rg = f'mb_iql_v2_global_{dtag}_H{H}_{f_tag}_{btag}_{gt}_{env_name}'
                            jid = (
                                f'ghfg-{dtag}-H{H}-{f_tag}-{gt}-{short}-s{seed}{w_suffix}'
                                if abs(beta - 0.50) < 1e-9
                                else f'ghfg-{dtag}-H{H}-{f_tag}-{bshort}-{gt}-{short}-s{seed}{w_suffix}'
                            )
                            canonical_w12_rg = (
                                f'mb_iql_v2_global_{dtag}_H{H}_{f_tag}_{btag}_{env_name}'
                                if (allow_w12_reuse and abs(g - canonical_g) < 1e-9) else None
                            )
                            cmd = [
                                VENV_PY, 'main_mbpo.py',
                                '--agent=agents/mb_iql.py',
                                f'--env_name={env_name}',
                                f'--dataset_dir={ddir}',
                                f'--save_dir={save_root}',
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
                                f'--staged_warmup_steps={warmup_steps}',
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
                                '--agent.resample_scope=global',
                                '--agent.rollout_chunk=1024',
                                '--agent.model_normalize_obs=True',
                                '--agent.model_lr_schedule=cosine',
                                '--agent.model_warmup_steps=5000',
                                '--agent.model_ema_decay=0.999',
                                '--agent.model_train_steps=300000',
                            ]
                            jobs.append(dict(
                                run_group=rg,
                                job_id=jid,
                                seed=seed,
                                canonical_w12_rg=canonical_w12_rg,
                                is_canonical=(abs(g - canonical_g) < 1e-9),
                                cmd=cmd,
                            ))

            # Optional Phase 2: H in {2, 3, 4} x f in {0.10, 0.25, 0.50} at canonical gamma (+90 cells per beta)
            if include_mid_h:
                for H in (2, 3, 4):
                    for f_val, f_tag in ((0.10, 'f10'), (0.25, 'f25'), (0.50, 'f50')):
                        for dtag, direction in dirs:
                            for short, env_base, canonical_g in ENVS:
                                if env_filter and short not in env_filter:
                                    continue
                                gt = g_tag(canonical_g)
                                env_name = env_base.replace('-v0', '-singletask-task1-v0')
                                ddir = os.path.join(DATASET_ROOT, env_base)
                                wm_dir = find_wm_dir(dtag, env_name)
                                rg = f'mb_iql_v2_global_{dtag}_H{H}_{f_tag}_{btag}_{gt}_{env_name}'
                                jid = (
                                    f'ghfg-{dtag}-H{H}-{f_tag}-{gt}-{short}-s{seed}{w_suffix}'
                                    if abs(beta - 0.50) < 1e-9
                                    else f'ghfg-{dtag}-H{H}-{f_tag}-{bshort}-{gt}-{short}-s{seed}{w_suffix}'
                                )
                                cmd = [
                                    VENV_PY, 'main_mbpo.py',
                                    '--agent=agents/mb_iql.py',
                                    f'--env_name={env_name}',
                                    f'--dataset_dir={ddir}',
                                    f'--save_dir={save_root}',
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
                                    f'--staged_warmup_steps={warmup_steps}',
                                    '--mb_rollout_freq=100000',
                                    '--mb_batch_size=50000',
                                    '--mb_retain_epoch=5',
                                    f'--agent.direction={direction}',
                                    f'--agent.discount={canonical_g}',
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
                                jobs.append(dict(
                                    run_group=rg,
                                    job_id=jid,
                                    seed=seed,
                                    canonical_w12_rg=None,
                                    is_canonical=True,
                                    cmd=cmd,
                                ))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=3)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--betas', type=str, default='0.5')
    ap.add_argument('--warmup_steps', type=int, default=200000)
    ap.add_argument('--envs', type=str, default='')
    ap.add_argument('--dirs', type=str, default='')
    ap.add_argument('--include_mid_h', action='store_true')
    ap.add_argument('--non_canonical_only', action='store_true')
    ap.add_argument('--canonical_only', action='store_true')
    ap.add_argument('--canonical_first', action='store_true',
                    help='Order canonical-gamma matched-beta Fwd vs Rev pairs ahead of non-canonical gamma cells')
    ap.add_argument('--reverse_order', action='store_true')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    betas = [float(x.strip()) for x in args.betas.split(',') if x.strip()]
    env_filter = [x.strip() for x in args.envs.split(',') if x.strip()] or None
    dir_filter = [x.strip() for x in args.dirs.split(',') if x.strip()] or None

    if args.warmup_steps == 200000:
        save_root, log_dir = SAVE_ROOT, LOG_DIR
    else:
        wtag = f'w{args.warmup_steps // 1000}k'
        save_root = os.path.expanduser(f'~/mborl-baselines/exp_mb_v2_global_hfg_{wtag}')
        log_dir = os.path.expanduser(f'~/mborl-baselines/logs_mb_v2_global_hfg_{wtag}')

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_root, exist_ok=True)

    jobs = build_jobs(
        seeds,
        betas=betas,
        warmup_steps=args.warmup_steps,
        save_root=save_root,
        env_filter=env_filter,
        dir_filter=dir_filter,
        include_mid_h=args.include_mid_h,
        non_canonical_only=args.non_canonical_only,
        canonical_only=args.canonical_only,
    )
    todo = [j for j in jobs if not is_done(save_root, j['run_group'], j['job_id'], j['seed'], j['canonical_w12_rg'])]
    if args.canonical_first:
        # Stable sort: run canonical-gamma matched-beta Fwd/Rev pairs first, then non-canonical gamma cells.
        todo = [j for j in todo if j.get('is_canonical', False)] + [j for j in todo if not j.get('is_canonical', False)]
    if args.reverse_order:
        todo.reverse()
    print(
        f'[MB-v2-Global-HFG] warmup={args.warmup_steps} seeds={seeds} betas={betas} total={len(jobs)} '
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
            if is_done(save_root, job['run_group'], job['job_id'], job['seed'], job['canonical_w12_rg']):
                q.task_done()
                continue
            jid = job['job_id']
            log_path = os.path.join(log_dir, f'{jid}.log')
            print(f'[MB-v2-Global-HFG GPU {gpu_id}.{slot_id}] START {jid} (rem={q.qsize()})', flush=True)
            js = time.time()
            with open(log_path, 'w') as lf:
                proc = subprocess.run(job['cmd'], cwd=REPO_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = (time.time() - js) / 60.0
            if proc.returncode == 0:
                print(f'[MB-v2-Global-HFG GPU {gpu_id}.{slot_id}] DONE  {jid} ({dt:.1f}m)', flush=True)
            else:
                print(f'[MB-v2-Global-HFG GPU {gpu_id}.{slot_id}] FAIL  {jid} rc={proc.returncode} ({dt:.1f}m)', flush=True)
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
    print(f'[MB-v2-Global-HFG] Finished in {(time.time() - t0)/60.0:.1f}m (failed={len(failed)})', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
