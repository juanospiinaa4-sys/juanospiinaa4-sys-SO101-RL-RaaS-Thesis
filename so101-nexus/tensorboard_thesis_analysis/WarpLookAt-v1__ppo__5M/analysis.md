# WarpLookAt-v1 — ppo — 5M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final episodic return | 507.05 | 0.76 | — |
| Late throughput (SPS) | 3956 | 17 | — |
| Step to 90% | — | — | median 655,360 |
| Step to 95% | — | — | median 671,744 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | 884,736 | 1,228,800 | 1,343,488 | 1,507,328 | — |
| 2 | 100.00% | 100.00% | 311,296 | 491,520 | 606,208 | 671,744 | — |
| 3 | 100.00% | 100.00% | 360,448 | 606,208 | 655,360 | 671,744 | — |
| 4 | 100.00% | 100.00% | 294,912 | 573,440 | 655,360 | 688,128 | — |
| 5 | 100.00% | 100.00% | 212,992 | 327,680 | 393,216 | 442,368 | — |

## Automated interpretation

- 5/5 seeds reached at least 90% training success; 5/5 reached at least 95%.
- Final training success is high and highly consistent across seeds (SD ≤ 5 percentage points).
- Median step to 90% success among converged seeds: 655,360.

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
