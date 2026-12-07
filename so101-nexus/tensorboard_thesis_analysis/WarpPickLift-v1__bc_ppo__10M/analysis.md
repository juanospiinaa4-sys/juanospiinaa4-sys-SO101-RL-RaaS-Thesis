# WarpPickLift-v1 — bc_ppo — 10M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 69.50% | 43.96% | 14.92% – 124.08% |
| Final training success | 66.50% | 43.31% | 12.73% – 120.27% |
| Final episodic return | 261.82 | 210.20 | — |
| Late throughput (SPS) | 3117 | 13 | — |
| Step to 90% | — | — | median 4,964,352 |
| Step to 95% | — | — | median 5,570,560 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.25% | 97.00% | 3,686,400 | 4,587,520 | 4,964,352 | 5,570,560 | 100.00% |
| 2 | 99.25% | 97.50% | 2,064,384 | 2,555,904 | 2,883,584 | 3,604,480 | 100.00% |
| 3 | 98.00% | 93.25% | 3,063,808 | 4,358,144 | 5,177,344 | 6,537,216 | 100.00% |
| 4 | 50.75% | 44.75% | 9,830,400 | — | — | — | 50.00% |
| 5 | 0.25% | 0.00% | — | — | — | — | 0.00% |

## Automated interpretation

- 3/5 seeds reached at least 90% training success; 3/5 reached at least 95%.
- Across-seed variability is high (final-success SD ≥ 15 percentage points), indicating seed-sensitive convergence.
- Median step to 90% success among converged seeds: 4,964,352.
- Mean per-seed maximum deterministic MuJoCo validation success: 70.0%.

## Figures

All learning-curve figures show the **mean across seeds** with a shaded **95% confidence interval** region.

- `01_training_success_rate.png` — Training success rate
- `02_episodic_return.png` — Episodic return
- `03_mujoco_validation_success.png` — Deterministic MuJoCo validation success
- `04_mujoco_validation_return.png` — Deterministic MuJoCo validation return
- `05_bc_loss.png` — Behavior-cloning loss during PPO
- `06_bc_pretraining_loss.png` — Behavior-cloning pretraining loss
- `07_policy_loss.png` — PPO policy loss
- `08_value_loss.png` — PPO value loss
- `09_entropy_coefficient.png` — Entropy coefficient
- `10_learning_rate.png` — Learning-rate schedule
- `11_training_throughput.png` — GPU training throughput
- `12_bc_coefficient.png` — BC regularization coefficient

Exact plotted values are stored under `curve_data/`.
