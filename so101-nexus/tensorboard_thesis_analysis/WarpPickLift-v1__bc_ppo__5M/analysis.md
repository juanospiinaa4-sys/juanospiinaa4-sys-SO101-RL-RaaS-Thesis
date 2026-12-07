# WarpPickLift-v1 — bc_ppo — 5M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 93.50% | 2.32% | 90.62% – 96.38% |
| Final training success | 92.50% | 1.55% | 90.57% – 94.43% |
| Final episodic return | 350.84 | 33.72 | — |
| Late throughput (SPS) | 3177 | 99 | — |
| Step to 90% | — | — | median 4,374,528 |
| Step to 95% | — | — | median 4,743,168 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 95.50% | 94.75% | 2,244,608 | 2,670,592 | 2,981,888 | 4,800,512 | — |
| 2 | 90.50% | 90.50% | 4,096,000 | 4,554,752 | 4,980,736 | — | — |
| 3 | 93.50% | 93.00% | 2,965,504 | 3,686,400 | 4,374,528 | — | — |
| 4 | 96.00% | 92.25% | 1,720,320 | 2,490,368 | 3,145,728 | 4,685,824 | — |
| 5 | 92.00% | 92.00% | 3,473,408 | 3,784,704 | 4,489,216 | — | — |

## Automated interpretation

- 5/5 seeds reached at least 90% training success; 2/5 reached at least 95%.
- Final training success is high and highly consistent across seeds (SD ≤ 5 percentage points).
- Median step to 90% success among converged seeds: 4,374,528.

## Figures

All learning-curve figures show the **mean across seeds** with a shaded **95% confidence interval** region.

- `01_training_success_rate.png` — Training success rate
- `02_episodic_return.png` — Episodic return
- `05_bc_loss.png` — Behavior-cloning loss during PPO
- `06_bc_pretraining_loss.png` — Behavior-cloning pretraining loss
- `07_policy_loss.png` — PPO policy loss
- `08_value_loss.png` — PPO value loss
- `09_entropy_coefficient.png` — Entropy coefficient
- `10_learning_rate.png` — Learning-rate schedule
- `11_training_throughput.png` — GPU training throughput
- `12_bc_coefficient.png` — BC regularization coefficient

Exact plotted values are stored under `curve_data/`.
