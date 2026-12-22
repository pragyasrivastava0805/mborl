# Final 5-Seed Offline RL Baselines — OGBench Stitch Mazes (Option A)

All four offline RL baselines (**BC**, **IQL**, **ReBRAC**, **CQL**) were audited against public OGBench / FQL implementations (`seohongpark/fql`, `seohongpark/ogbench`), patched where bugs/mismatches were found, tuned where no public stitch config existed, and evaluated across all **5 OGBench stitch environments × 5 tasks × 5 seeds = 125 runs per baseline** (1M gradient steps each).

## Summary Results (5 Seeds, Last-3-Eval `800k/900k/1M` Mean ± Seed SD, Peak in parentheses)

| Environment (5 tasks × 5 seeds) | BC | IQL (AWR, OGBench HPs) | ReBRAC (OGBench HPs) | CQL (Tuned, γ=0.999) |
| :--- | :---: | :---: | :---: | :---: |
| **PointMaze-Medium-Stitch** | 0.0 ± 0.0% (0.0%) | 86.0 ± 1.7% (100.0%) | 28.4 ± 9.0% (55.7%) | **98.8 ± 1.7%** (100.0%) |
| **PointMaze-Large-Stitch** | 0.0 ± 0.0% (0.0%) | **75.5 ± 12.8%** (97.3%) | 0.0 ± 0.0% (0.0%) | 38.7 ± 3.0% (59.5%) |
| **AntMaze-Medium-Stitch** | 1.3 ± 0.7% (4.8%) | 62.8 ± 5.0% (92.5%) | **98.8 ± 0.9%** (100.0%) | 92.3 ± 2.9% (98.1%) |
| **AntMaze-Large-Stitch** | 0.0 ± 0.0% (0.3%) | 20.1 ± 5.4% (49.1%) | **84.6 ± 1.7%** (97.3%) | 72.5 ± 3.3% (88.8%) |
| **HumanoidMaze-Medium-Stitch** | 2.8 ± 1.0% (6.9%) | 26.8 ± 4.7% (41.6%) | **38.3 ± 9.5%** (65.6%) | 2.9 ± 1.6% (8.3%) |
| **ALL-25 Stitch Mean** | **0.8 ± 0.3%** (2.4%) | **54.2 ± 3.0%** (76.1%) | **50.0 ± 3.1%** (63.7%) | **61.0 ± 0.6%** (70.9%) |

## Audit & Tuning Lift vs. Pre-Audit Baselines (ALL-25 L3 Mean, 5 Seeds)

| Baseline | Pre-Audit L3 | Intermediate L3 | Final Verified L3 | Root Fix / Tuning Summary |
| :--- | :---: | :---: | :---: | :--- |
| **CQL** | 1.4 ± 0.6% (`γ=0.99, β=1.0`) | 42.0 ± 3.2% (`γ=0.999, β=1.0`) | **61.0 ± 0.6%** | `γ=0.999` fixed horizon decay; tuned `β=0.1` (PM-Large) & `β=0.3` (AntMaze-M/L) fixed late over-conservatism |
| **IQL** | 23.5 ± 4.0% (GCIQL DDPG+BC) | — | **54.2 ± 3.0%** | Switched to official single-task AWR (`α=10.0, τ=0.9, 512×4, bs=256`, no actor LN) + per-env `γ` |
| **ReBRAC** | 26.8 ± 5.2% (buggy) | — | **50.0 ± 3.1%** (73.9% Ant+Hum) | Fixed `.mean()` → `.sum(axis=-1)` actor BC MSE, added `actor_freq=2` delayed updates, `512×4`, `bs=256`, no actor LN |
| **BC** | — | — | **0.8 ± 0.3%** | Standalone `agents/bc.py` (`512×3, bs=1024`) + FQL-parity `agents/bc_fql.py` check (~0% across all tasks) |

## Winning Hyperparameters (Verified from `flags.json`)

- **BC (`baselines_bc_*`):** `512×3`, `batch_size=1024`, `layer_norm=True`, `const_std=True`.
- **IQL (`baselines_iql_fql_*`, `agents/iql.py:fql`):** `actor_loss=awr`, `alpha=10.0`, `expectile=0.9`, `512×4`, `batch_size=256`, `layer_norm=True`, `actor_layer_norm=False`, `discount=0.99` (PM-M, AM-M, AM-L) / `0.995` (HM-M) / `0.999` (PM-L).
- **ReBRAC (`baselines_rebrac_fql_*` on Ant/Humanoid, `agents/rebrac.py:fql`; `baselines_rebrac_*` on PointMaze):**
  - AntMaze-Medium: `actor_freq=2, actor_bc_sum=True, 512×4, bs=256, actor_layer_norm=False, beta_actor=0.01, beta_critic=0.01, discount=0.995`.
  - AntMaze-Large: `actor_freq=2, actor_bc_sum=True, 512×4, bs=256, actor_layer_norm=False, beta_actor=0.003, beta_critic=0.01, discount=0.99`.
  - HumanoidMaze-Medium: `actor_freq=2, actor_bc_sum=True, 512×4, bs=256, actor_layer_norm=False, beta_actor=0.01, beta_critic=0.01, discount=0.999`.
  - PointMaze-Medium/Large: `512×3, bs=1024, beta_actor=0.03, beta_critic=0.001, discount=0.99` (all 23 PointMaze FQL/clip/LN tuning sweeps confirmed 0.0% on PM-Large and ≤28.4% on PM-Medium).
- **CQL (`baselines_cql_g999_*` & `baselines_cql_tuned_*`):** `1024×4`, `batch_size=1024`, `layer_norm=True`, `discount=0.999`, `beta=1.0` (PM-M, HM-M) / `0.1` (PM-L) / `0.3` (AM-M, AM-L).

Structured machine-readable summary: `results/final_4baselines_5seed.json`.
