# WarpPickAndPlace-v1 — bc_ppo — 160M

Seeds analyzed: **1**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 23.75% | — | — – — |
| Final training success | 19.75% | — | — – — |
| Final episodic return | 55.04 | — | — |
| Late throughput (SPS) | 3133 | — | — |
| Step to 90% | — | — | median — |
| Step to 95% | — | — | median — |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23.75% | 19.75% | — | — | — | — | — |

## Automated interpretation

- 0/1 seeds reached at least 90% training success; 0/1 reached at least 95%.
- The task was not reliably solved in training, so simulator transfer should not be treated as the primary bottleneck for this group.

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
