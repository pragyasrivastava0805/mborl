# Clean MB-IQL (`agents/mb_iql.py`) & FQL/IDQL Fairness HP Sweep (Task 1, Seed 0)

All **98 runs** (60 clean pure-flow forward/reverse MB-IQL runs sharing 10 pretrained pure-flow world models + 23 FQL fairness runs + 15 diffusion IDQL fairness runs) completed with zero failures. Raw `eval.csv` and `flags.json` logs live under `results/exp_mb_sweep/scalembrl/`.

## 1. Clean Trajectory-Weighted MB-IQL: Forward vs. Reverse Across `H` and `f`

Pure 10-step ODE conditional flow dynamics + 10-step flow rollout policy (no distillation), uniform start `s0` (forward) or uniform end `sH` (reverse), exact trajectory advantage weighting `U^pi(eta) = sum gamma^t r_t + gamma^H V^pi(sH) - V^pi(s0)` (`K=16`, `tau=1.0`, `200k` real-only IQL warmup + `100k` rollout refresh) on top of canonical OGBench IQL (`agents/iql.py`).

| Config | PM-M | PM-L | AM-M | AM-L | HM-M | 5-Env Mean L3 | 5-Env Peak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base IQL (`f=0.00`, canonical)** | 100.0% (100.0) | 26.7% (100.0) | 48.9% (93.3) | 33.3% (53.3) | 24.4% (46.7) | **46.7%** | 78.7% |
| **Forward `H=1`, `f=0.10`** | 100.0% (100.0) | 60.0% (100.0) | 73.3% (100.0) | 40.0% (53.3) | 35.6% (80.0) | **61.8%** | 86.7% |
| Forward `H=1`, `f=0.25` | 33.3% (100.0) | 33.3% (100.0) | 75.6% (100.0) | 55.6% (73.3) | 42.2% (66.7) | 48.0% | 88.0% |
| Forward `H=1`, `f=0.50` | 100.0% (100.0) | 64.4% (100.0) | 95.6% (100.0) | 4.4% (80.0) | 8.9% (20.0) | 54.7% | 80.0% |
| Forward `H=5`, `f=0.10` | 33.3% (100.0) | 33.3% (100.0) | 88.9% (100.0) | 53.3% (60.0) | 26.7% (33.3) | 47.1% | 78.7% |
| Forward `H=5`, `f=0.25` | 100.0% (100.0) | 0.0% (0.0) | 0.0% (93.3) | 51.1% (66.7) | 42.2% (66.7) | 38.7% | 65.3% |
| Forward `H=5`, `f=0.50` | 100.0% (100.0) | 0.0% (0.0) | 0.0% (93.3) | 2.2% (26.7) | 24.4% (33.3) | 25.3% | 50.7% |
| Reverse `H=1`, `f=0.10` | 64.4% (100.0) | 33.3% (100.0) | 62.2% (93.3) | 17.8% (46.7) | 40.0% (46.7) | 43.5% | 77.3% |
| Reverse `H=1`, `f=0.25` | 64.4% (100.0) | 88.9% (100.0) | 71.1% (100.0) | 15.6% (33.3) | 31.1% (40.0) | 54.2% | 74.7% |
| Reverse `H=1`, `f=0.50` | 97.8% (100.0) | 0.0% (0.0) | 46.7% (100.0) | 2.2% (53.3) | 20.0% (26.7) | 33.3% | 56.0% |
| Reverse `H=5`, `f=0.10` | 33.3% (100.0) | 93.3% (100.0) | 66.7% (100.0) | 42.2% (66.7) | 26.7% (33.3) | 52.4% | 80.0% |
| Reverse `H=5`, `f=0.25` | 64.4% (100.0) | 80.0% (100.0) | 37.8% (100.0) | 28.9% (60.0) | 24.4% (46.7) | 47.1% | 81.3% |
| Reverse `H=5`, `f=0.50` | 28.9% (100.0) | 84.4% (100.0) | 53.3% (100.0) | 0.0% (53.3) | 20.0% (46.7) | 37.3% | 80.0% |

### Key MB-IQL Takeaways
- **Forward `H=1, f=0.10` achieves `61.8%` L3 (`+15.1 pp` over Base IQL `46.7%`)**, beating or tying canonical IQL on **5 out of 5 environments** (`PM-M 100%`, `PM-L 60.0%`, `AM-M 73.3%`, `AM-L 40.0%`, `HM-M 35.6% / 80.0% Pk`).
- **Forward excels at `H=1` (`61.8%`), while Reverse excels at `H=5` and on `PointMaze-Large` (`93.3%`):** Forward `H=5` degrades sharply as `f` rises (`47.1% -> 38.7% -> 25.3%`), whereas Reverse `H=5` beats Forward `H=5` at every `f` (`52.4%`, `47.1%`, `37.3%`) and reaches `80.0–93.3%` on `PointMaze-Large` (vs `26.7%` Base IQL and `0.0%` Forward `H=5` at `f >= 0.25`).
- **Small model fractions (`f=0.10` or `0.25`) beat `f=0.50`:** High synthetic fraction (`f=0.50`) consistently collapses `AntMaze-Large` (`0.0–4.4%` L3) across both directions and horizons.

## 2. FQL Fairness HP Sweep (23 Runs, Task 1 Seed 0)

| Environment | Original FQL (Paper Nav HPs) | Best Stitch-Tuned FQL Config | Tuned FQL L3 (Peak) | Gain |
| :--- | :---: | :--- | :---: | :---: |
| **PM-M** | 0.0% (0.0) | `a3p0_g99` | **82.2%** (100.0) | +82.2 pp |
| **PM-L** | 0.0% (0.0) | `a1p0_g999` | **8.9%** (26.7) | +8.9 pp |
| **AM-M** | 100.0% (100.0) | `base` | **100.0%** (100.0) | +0.0 pp |
| **AM-L** | 6.7% (26.7) | `a3p0_g99` | **97.8%** (100.0) | +91.1 pp |
| **HM-M** | 28.9% (60.0) | `base` | **28.9%** (60.0) | +0.0 pp |
| **5-Env Mean** | **27.1%** (37.3) | `alpha=3, g=0.99` (PM-M/AM-M/AM-L), `a=1, g=0.999` (PM-L), `a=30, g=0.995` (HM-M) | **63.6%** (77.3) | **+36.5 pp** |

## 3. Diffusion IDQL Fairness HP Sweep (15 Runs, Task 1 Seed 0)

| IDQL Critic Config | PM-M | PM-L | AM-M | AM-L | HM-M | 5-Env Mean L3 (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper App E.2 (`512x2`, no LN, `e=0.7`, `N=32`)** | 0.0% (0.0) | 0.0% (0.0) | 28.9% (100.0) | 0.0% (0.0) | 4.4% (20.0) | **6.7%** (24.0) |
| IQL-matched `512x4` LN, `e=0.7`, `N=32` | 0.0% (0.0) | 0.0% (0.0) | 2.2% (46.7) | 0.0% (0.0) | 0.0% (6.7) | 0.4% (10.7) |
| IQL-matched `512x4` LN, `e=0.9`, `N=32` | 0.0% (0.0) | 0.0% (0.0) | 0.0% (26.7) | 0.0% (0.0) | 0.0% (6.7) | 0.0% (6.7) |
| IQL-matched `512x4` LN, `e=0.9`, `N=64` | 0.0% (0.0) | 0.0% (0.0) | 0.0% (33.3) | 0.0% (0.0) | 0.0% (0.0) | 0.0% (6.7) |

- **Conclusion on IDQL:** Upgrading diffusion IDQL to IQL's `512x4` LayerNorm critic + `expectile=0.9` + `N=64` drops performance (`6.7% -> 0.0–0.4%`), confirming the FQL paper Appendix E.2 config was already optimal for diffusion IDQL and that behavioral rejection sampling itself is the bottleneck on stitch tasks.
