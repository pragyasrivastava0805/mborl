# Offline RL Baselines — OGBench Stitch Mazes (5 Seeds, 6 Baselines)

Canonical 5-seed results for all six standalone offline RL baselines (**CQL**, **IQL**, **ReBRAC**, **FQL**, **IDQL**, **BC**) across all **5 OGBench stitch maze environments × 5 tasks = 25 tasks** (125 runs per baseline, 750 runs total).

Each baseline has **one canonical directory prefix** under `results/exp_baselines_1m/scalembrl/` and **clean default configs** under `agents/`. FQL and diffusion-based IDQL use the exact official architectures and hyperparameters from Park et al. (ICML 2025, `arXiv:2502.02538`, Appendix E.2 & Tables 5–6) and `philippe-eecs/IDQL`.

## 1. Results Summary (5 Seeds, Last-3-Eval Mean ± Seed SD, Peak in parentheses)

- **Evaluation window:** Last 3 evaluations (`800k / 900k / 1M` steps for BC, IQL, ReBRAC, CQL, FQL; `1.25M / 1.375M / 1.5M` critic steps = `2.5M / 2.75M / 3.0M` actor steps for diffusion IDQL).

| Environment (5 tasks × 5 seeds) | `CQL` | `IQL` | `ReBRAC` | `FQL` | `IDQL` (Diffusion) | `BC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PointMaze-Medium-Stitch** | **98.8 ± 1.7%** (100.0%) | 86.0 ± 1.7% (100.0%) | 28.4 ± 9.0% (55.7%) | 2.1 ± 0.7% (5.9%) | 0.1 ± 0.2% (5.6%) | 0.0 ± 0.0% (0.0%) |
| **PointMaze-Large-Stitch** | 38.7 ± 3.0% (59.5%) | **75.5 ± 12.8%** (97.3%) | 0.0 ± 0.0% (0.0%) | 0.0 ± 0.0% (0.0%) | 0.0 ± 0.0% (0.0%) | 0.0 ± 0.0% (0.0%) |
| **AntMaze-Medium-Stitch** | 92.3 ± 2.9% (98.1%) | 62.8 ± 5.0% (92.5%) | **98.8 ± 0.9%** (100.0%) | 93.9 ± 1.8% (99.2%) | 19.4 ± 1.2% (45.9%) | 1.3 ± 0.7% (4.8%) |
| **AntMaze-Large-Stitch** | 72.5 ± 3.3% (88.8%) | 20.1 ± 5.3% (49.1%) | **84.6 ± 1.7%** (97.3%) | 28.3 ± 3.8% (38.7%) | 1.1 ± 1.6% (3.2%) | 0.0 ± 0.0% (0.3%) |
| **HumanoidMaze-Medium-Stitch** | 2.9 ± 1.6% (8.3%) | 26.8 ± 4.7% (41.6%) | 38.3 ± 9.5% (65.6%) | **44.6 ± 3.5%** (62.7%) | 14.1 ± 1.6% (32.8%) | 2.8 ± 1.0% (6.9%) |
| **ALL-25 Stitch Mean** | **61.0 ± 0.6%** (70.9%) | **54.2 ± 3.0%** (76.1%) | **50.0 ± 3.1%** (63.7%) | **33.8 ± 1.2%** (41.3%) | **6.9 ± 0.6%** (17.5%) | **0.8 ± 0.3%** (2.4%) |

## 2. Per-Task Breakdown for New Baselines (`FQL` & Diffusion `IDQL`, 5-Seed Mean ± SD)

| Environment | Method | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Env Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PointMaze-Medium-Stitch | `FQL` | 0.0 ± 0.0% | 0.0 ± 0.0% | 9.3 ± 2.9% | 0.0 ± 0.0% | 1.3 ± 1.2% | **2.1 ± 0.7%** |
| PointMaze-Medium-Stitch | `IDQL` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.4 ± 1.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | **0.1 ± 0.2%** |
| PointMaze-Large-Stitch | `FQL` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | **0.0 ± 0.0%** |
| PointMaze-Large-Stitch | `IDQL` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | **0.0 ± 0.0%** |
| AntMaze-Medium-Stitch | `FQL` | 98.7 ± 1.2% | 96.0 ± 3.3% | 84.9 ± 6.0% | 90.7 ± 4.8% | 99.1 ± 1.2% | **93.9 ± 1.8%** |
| AntMaze-Medium-Stitch | `IDQL` | 14.2 ± 8.4% | 0.0 ± 0.0% | 76.4 ± 2.5% | 4.4 ± 3.5% | 1.8 ± 2.9% | **19.4 ± 1.2%** |
| AntMaze-Large-Stitch | `FQL` | 13.3 ± 5.9% | 0.4 ± 1.0% | 91.6 ± 3.6% | 16.9 ± 5.3% | 19.1 ± 8.8% | **28.3 ± 3.8%** |
| AntMaze-Large-Stitch | `IDQL` | 0.0 ± 0.0% | 0.0 ± 0.0% | 5.3 ± 8.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | **1.1 ± 1.6%** |
| HumanoidMaze-Medium-Stitch | `FQL` | 19.6 ± 11.8% | 92.9 ± 5.1% | 14.7 ± 7.5% | 1.8 ± 2.4% | 94.2 ± 6.0% | **44.6 ± 3.5%** |
| HumanoidMaze-Medium-Stitch | `IDQL` | 3.1 ± 1.2% | 7.6 ± 5.6% | 22.7 ± 4.8% | 19.6 ± 8.8% | 17.8 ± 5.7% | **14.1 ± 1.6%** |

## 2b. Fair Stitch-Tuned FQL Audit (5 Seeds × 25 Tasks, 100 New Runs)

Following the Task-1 fairness HP audit (`results/MB_IQL_AND_FAIR_HP_SWEEP.md`), we re-ran full 5-seed × 5-task FQL with stitch-tuned `alpha` (`alpha=3.0, discount=0.99` on `PM-M`, `AM-M`, `AM-L`; `alpha=0.3, discount=0.99` on `PM-L`; keeping optimal `alpha=30.0, discount=0.995` on `HM-M`). Raw logs live under `results/exp_fql_tuned_1m/scalembrl/` and machine-readable stats in `results/fql_stitch_tuned_5seed.json`.

| Environment (5 tasks × 5 seeds) | FQL Paper HPs (`a=10/30`) | FQL Stitch-Tuned (`a=3/0.3/30`) | Best-Per-Env Fair FQL | Task 1 / 2 / 3 / 4 / 5 (Tuned) |
| :--- | :---: | :---: | :---: | :--- |
| **PointMaze-Medium-Stitch** | 2.1 ± 0.7% (5.9%) | **58.8 ± 1.6%** (81.6%) | **58.8 ± 1.6%** (`a=3.0`) | 65.3 / 7.1 / 100.0 / 92.9 / 28.9 |
| **PointMaze-Large-Stitch** | 0.0 ± 0.0% (0.0%) | **1.9 ± 2.4%** (20.0%) | **1.9 ± 2.4%** (`a=0.3`) | 9.3 / 0.0 / 0.0 / 0.0 / 0.0 |
| **AntMaze-Medium-Stitch** | **93.9 ± 1.8%** (99.2%) | 77.5 ± 10.2% (86.4%) | **93.9 ± 1.8%** (`a=10.0`) | 98.2 / 96.4 / 71.1 / 24.4 / 97.3 |
| **AntMaze-Large-Stitch** | 28.3 ± 3.8% (38.7%) | **48.4 ± 15.8%** (64.5%) | **48.4 ± 15.8%** (`a=3.0`) | 52.9 / 17.3 / 76.9 / 11.6 / 83.6 |
| **HumanoidMaze-Medium-Stitch** | **44.6 ± 3.5%** (62.7%) | **44.6 ± 3.5%** (62.7%) | **44.6 ± 3.5%** (`a=30.0`) | 19.6 / 92.9 / 14.7 / 1.8 / 94.2 |
| **ALL-25 Stitch Mean** | **33.8 ± 1.2%** (41.3%) | **46.3 ± 3.2%** (63.0%) | **49.5 ± 2.4%** (65.6%) | **+15.7 pp** vs Paper HPs |

## 3. Directory Layout & Agent Files

| Baseline | Agent File | Canonical Results Prefix (`results/exp_baselines_1m/scalembrl/`) | Training Budget | Runs |
| :--- | :--- | :--- | :--- | :---: |
| **CQL** | `agents/cql.py` | `baselines_cql_<env>-singletask-task<1..5>-v0` | 1M steps | 125 |
| **IQL** | `agents/iql.py` | `baselines_iql_<env>-singletask-task<1..5>-v0` | 1M steps | 125 |
| **ReBRAC** | `agents/rebrac.py` | `baselines_rebrac_<env>-singletask-task<1..5>-v0` | 1M steps | 125 |
| **FQL** | `agents/fql.py` | `baselines_fql_<env>-singletask-task<1..5>-v0` | 1M steps | 125 |
| **IDQL** | `agents/idql.py` | `baselines_idql_<env>-singletask-task<1..5>-v0` | 3M actor / 1.5M critic | 125 |
| **BC** | `agents/bc.py` | `baselines_bc_<env>-singletask-task<1..5>-v0` | 1M steps | 125 |

Machine-readable 5-seed summary: `results/final_6baselines_5seed.json`.
Full 1M leaderboard across all repo methods: `results/RESULTS_1M_SUMMARY.md` (regenerated via `python3 scripts/summarize_1m_results.py`).

## 4. Hyperparameters & Reproduction

All defaults in `agents/{bc,iql,rebrac,cql,fql,idql}.py` match the canonical runs below (each run directory also saves its exact `flags.json`):

- **CQL (`agents/cql.py`):** `1024×4`, `batch_size=1024`, `layer_norm=True`, `discount=0.999`; per-env `beta`: `1.0` (PointMaze-M, HumanoidMaze-M), `0.1` (PointMaze-L), `0.3` (AntMaze-M/L).
- **IQL (`agents/iql.py`):** Official OGBench AWR (`actor_loss=awr`, `alpha=10.0`, `expectile=0.9`, `512×4`, `batch_size=256`, `layer_norm=True`, `actor_layer_norm=False`); `discount`: `0.99` (PointMaze-M, AntMaze-M/L), `0.995` (HumanoidMaze-M), `0.999` (PointMaze-L).
- **ReBRAC (`agents/rebrac.py`):** Official OGBench ReBRAC (`512×4`, `batch_size=256`, `layer_norm=True`, `actor_freq=2`, `actor_bc_sum=True`); `beta_actor=0.01/0.003/0.01`, `beta_critic=0.01`, `discount=0.995/0.99/0.999` (AntMaze-M/L, HumanoidMaze-M); PointMaze uses `512×3`, `batch_size=1024`, `beta_actor=0.03`, `beta_critic=0.001`, `discount=0.99`.
- **FQL (`agents/fql.py`, Park et al. ICML 2025):** `512×4` GELU MLPs, `batch_size=256`, `lr=3e-4`, `tau=0.005`, `flow_steps=10`, `layer_norm=True`, `actor_layer_norm=False`, `normalize_obs=False`. PointMaze-M/L & AntMaze-M/L: `discount=0.99`, `q_agg=min`, `alpha=10.0`. HumanoidMaze-M: `discount=0.995`, `q_agg=mean`, `alpha=30.0`.
- **IDQL (`agents/idql.py`, `philippe-eecs/IDQL` + FQL paper Appendix E.2):** Behavioral DDPM actor (`FourierFeatures(64)` + `(128, 128)` Mish cond encoder + 3-block `MLPResNet [256, 1024, 256]` with LayerNorm & `dropout=0.1`, VP schedule `T=5`, `clip_sampler=True`, `actor_tau=0.001`, AdamW cosine decay `3e-4` over 3M actor steps); `(512, 512)` ReLU critic & value (`value_layer_norm=False`, `expectile=0.7`, `tau=0.005`, `N=32` test-time samples, `normalize_obs=False`); 2:1 actor:critic updates (`1.5M` critic / `3.0M` actor steps); `discount=0.99` (PointMaze/AntMaze), `0.995` (HumanoidMaze-M).
- **BC (`agents/bc.py`):** `512×3`, `batch_size=1024`, `layer_norm=True`, `const_std=True`.

## 5. Key Takeaways on OGBench Stitch

- **FQL ranks #1 on `HumanoidMaze-Medium-Stitch` (44.6 ± 3.5%)** and reaches **93.9 ± 1.8%** on `AntMaze-Medium-Stitch`, outperforming every other baseline on high-dimensional humanoid locomotion, but struggles on `PointMaze-Medium/Large-Stitch` (2.1% / 0.0%) where strong behavioral flow regularization (`alpha=10`) resists stitching short 4-cell fragments.
- **Diffusion IDQL averages 6.9 ± 0.6% overall** (`19.4%` on AntMaze-M, `14.1%` on HumanoidMaze-M; peaking higher at `17.5%` ALL-25 peak / `45.9%` AntMaze-M peak). Consistent with FQL paper Table 1 (`21%` on AntMaze-L-navigate, `1%` on HumanoidMaze-M-navigate), pure rejection sampling (`N=32`) from a behavioral DDPM with unnormalized `(512, 512)` critics (`expectile=0.7`) struggles to stitch long multi-junction paths and shows late-stage critic drift on tasks like AntMaze-M-task1.
