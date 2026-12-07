# WarpTouch-v1 — ppo — 5M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final episodic return | 492.36 | 2.79 | — |
| Late throughput (SPS) | 3564 | 16 | — |
| Step to 90% | — | — | median 802,816 |
| Step to 95% | — | — | median 835,584 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | 2,588,672 | 2,932,736 | 3,014,656 | 3,063,808 | — |
| 2 | 100.00% | 100.00% | 1,327,104 | 1,540,096 | 1,622,016 | 1,687,552 | — |
| 3 | 100.00% | 100.00% | 442,368 | 524,288 | 573,440 | 606,208 | — |
| 4 | 100.00% | 100.00% | 589,824 | 753,664 | 802,816 | 835,584 | — |
| 5 | 100.00% | 100.00% | 393,216 | 507,904 | 573,440 | 638,976 | — |

## Automated interpretation

- 5/5 seeds reached at least 90% training success; 5/5 reached at least 95%.
- Final training success is high and highly consistent across seeds (SD ≤ 5 percentage points).
- Median step to 90% success among converged seeds: 802,816.

## Figures

All learning-curve figures show the **mean across seeds** with a shaded **95% confidence interval** region.

- `01_training_success_rate.png` — Training success rate
- `02_episodic_return.png` — Episodic return
- `07_policy_loss.png` — PPO policy loss
- `08_value_loss.png` — PPO value loss
- `09_entropy_coefficient.png` — Entropy coefficient
- `10_learning_rate.png` — Learning-rate schedule
- `11_training_throughput.png` — GPU training throughput

Exact plotted values are stored under `curve_data/`.
