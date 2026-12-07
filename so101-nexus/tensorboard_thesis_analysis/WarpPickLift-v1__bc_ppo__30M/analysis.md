# WarpPickLift-v1 — bc_ppo — 30M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 78.65% | 43.84% | 24.21% – 133.09% |
| Final training success | 77.05% | 43.14% | 23.49% – 130.61% |
| Final episodic return | 336.80 | 188.73 | — |
| Late throughput (SPS) | 2948 | 42 | — |
| Step to 90% | — | — | median 4,767,744 |
| Step to 95% | — | — | median 10,207,232 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98.25% | 97.50% | 3,391,488 | 4,063,232 | 5,390,336 | 15,695,872 | 100.00% |
| 2 | 100.00% | 99.00% | 2,260,992 | 2,686,976 | 2,916,352 | 3,244,032 | 100.00% |
| 3 | 0.25% | 0.00% | — | — | — | — | 0.00% |
| 4 | 98.25% | 96.25% | 3,178,496 | 3,522,560 | 4,145,152 | 4,718,592 | 95.00% |
| 5 | 96.50% | 92.50% | 18,464,768 | 19,398,656 | 21,282,816 | 27,033,600 | 95.00% |

## Automated interpretation

- 4/5 seeds reached at least 90% training success; 4/5 reached at least 95%.
- Across-seed variability is high (final-success SD ≥ 15 percentage points), indicating seed-sensitive convergence.
- Median step to 90% success among converged seeds: 4,767,744.
- Mean per-seed maximum deterministic MuJoCo validation success: 78.0%.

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
