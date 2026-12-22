# Offline RL Baselines — OGBench Stitch Mazes (5 Seeds, 1M Steps)

Canonical 5-seed results for all four standalone offline RL baselines (**BC**, **IQL**, **ReBRAC**, **CQL**) across all **5 OGBench stitch maze environments × 5 tasks = 25 tasks** (125 runs per baseline, 1M gradient steps each).

All superseded intermediate runs and Task-1 hyperparameter-tuning scratch folders have been removed so each baseline has **one canonical directory prefix** under `results/exp_baselines_1m/scalembrl/` and **clean default configs** under `agents/`.

## 1. Results Summary (5 Seeds, Last-3-Eval `800k/900k/1M` Mean ± Seed SD, Peak in parentheses)

| Environment (5 tasks × 5 seeds) | `BC` (`baselines_bc_*`) | `IQL` (`baselines_iql_*`) | `ReBRAC` (`baselines_rebrac_*`) | `CQL` (`baselines_cql_*`) |
| :--- | :---: | :---: | :---: | :---: |
| **PointMaze-Medium-Stitch** | 0.0 ± 0.0% (0.0%) | 86.0 ± 1.7% (100.0%) | 28.4 ± 9.0% (55.7%) | **98.8 ± 1.7%** (100.0%) |
| **PointMaze-Large-Stitch** | 0.0 ± 0.0% (0.0%) | **75.5 ± 12.8%** (97.3%) | 0.0 ± 0.0% (0.0%) | 38.7 ± 3.0% (59.5%) |
| **AntMaze-Medium-Stitch** | 1.3 ± 0.7% (4.8%) | 62.8 ± 5.0% (92.5%) | **98.8 ± 0.9%** (100.0%) | 92.3 ± 2.9% (98.1%) |
| **AntMaze-Large-Stitch** | 0.0 ± 0.0% (0.3%) | 20.1 ± 5.4% (49.1%) | **84.6 ± 1.7%** (97.3%) | 72.5 ± 3.3% (88.8%) |
| **HumanoidMaze-Medium-Stitch** | 2.8 ± 1.0% (6.9%) | 26.8 ± 4.7% (41.6%) | **38.3 ± 9.5%** (65.6%) | 2.9 ± 1.6% (8.3%) |
| **ALL-25 Stitch Mean** | **0.8 ± 0.3%** (2.4%) | **54.2 ± 3.0%** (76.1%) | **50.0 ± 3.1%** (63.7%) | **61.0 ± 0.6%** (70.9%) |

## 2. Directory Layout & Agent Files

| Baseline | Agent File | Canonical Results Prefix (`results/exp_baselines_1m/scalembrl/`) | Runs Included |
| :--- | :--- | :--- | :---: |
| **BC** | `agents/bc.py` | `baselines_bc_<env>-singletask-task<1..5>-v0` | 25 tasks × 5 seeds = 125 |
| **IQL** | `agents/iql.py` | `baselines_iql_<env>-singletask-task<1..5>-v0` | 25 tasks × 5 seeds = 125 |
| **ReBRAC** | `agents/rebrac.py` | `baselines_rebrac_<env>-singletask-task<1..5>-v0` | 25 tasks × 5 seeds = 125 |
| **CQL** | `agents/cql.py` | `baselines_cql_<env>-singletask-task<1..5>-v0` | 25 tasks × 5 seeds = 125 |

Machine-readable 5-seed summary: `results/final_4baselines_5seed.json`.
Full 1M leaderboard across all repo methods: `results/RESULTS_1M_SUMMARY.md` (regenerated via `python3 scripts/summarize_1m_results.py`).

## 3. Winning Hyperparameters & Reproduction

All defaults in `agents/{bc,iql,rebrac,cql}.py` match the canonical runs below (each run directory also saves its exact `flags.json`):

- **BC (`agents/bc.py`):** `512×3`, `batch_size=1024`, `layer_norm=True`, `const_std=True` across all 5 environments.
- **IQL (`agents/iql.py`):** Official OGBench single-task AWR (`actor_loss=awr`, `alpha=10.0`, `expectile=0.9`, `512×4`, `batch_size=256`, `layer_norm=True`, `actor_layer_norm=False`).
  - Per-env `discount`: `0.99` (PointMaze-Medium, AntMaze-Medium, AntMaze-Large), `0.995` (HumanoidMaze-Medium), `0.999` (PointMaze-Large).
- **ReBRAC (`agents/rebrac.py`):** Official OGBench ReBRAC (`512×4`, `batch_size=256`, `layer_norm=True`, `actor_layer_norm=False`, `actor_freq=2`, `actor_bc_sum=True`, `clip_target_q=False`).
  - AntMaze-Medium: `beta_actor=0.01`, `beta_critic=0.01`, `discount=0.995`.
  - AntMaze-Large: `beta_actor=0.003`, `beta_critic=0.01`, `discount=0.99`.
  - HumanoidMaze-Medium: `beta_actor=0.01`, `beta_critic=0.01`, `discount=0.999`.
  - PointMaze-Medium/Large (`agents/rebrac.py:pointmaze`): `512×3`, `batch_size=1024`, `beta_actor=0.03`, `beta_critic=0.001`, `discount=0.99`.
- **CQL (`agents/cql.py`):** `1024×4`, `batch_size=1024`, `layer_norm=True`, `discount=0.999`.
  - Per-env `beta`: `1.0` (PointMaze-Medium, HumanoidMaze-Medium), `0.1` (PointMaze-Large), `0.3` (AntMaze-Medium, AntMaze-Large).
