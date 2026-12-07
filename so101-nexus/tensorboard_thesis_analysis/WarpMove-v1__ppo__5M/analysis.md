# WarpMove-v1 — ppo — 5M

Seeds analyzed: **1, 2, 3, 4, 5**

## Core statistics

| Metric | Mean | SD | 95% CI / median |
|---|---:|---:|---:|
| Best training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final training success | 100.00% | 0.00% | 100.00% – 100.00% |
| Final episodic return | 508.85 | 1.57 | — |
| Late throughput (SPS) | 4062 | 34 | — |
| Step to 90% | — | — | median 278,528 |
| Step to 95% | — | — | median 294,912 |

## Per-seed results

| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | 163,840 | 245,760 | 278,528 | 294,912 | — |
| 2 | 100.00% | 100.00% | 147,456 | 245,760 | 278,528 | 294,912 | — |
| 3 | 100.00% | 100.00% | 163,840 | 262,144 | 278,528 | 294,912 | — |
| 4 | 100.00% | 100.00% | 294,912 | 360,448 | 393,216 | 409,600 | — |
| 5 | 100.00% | 100.00% | 163,840 | 245,760 | 278,528 | 294,912 | — |

## Automated interpretation

- 5/5 seeds reached at least 90% training success; 5/5 reached at least 95%.
- Final training success is high and highly consistent across seeds (SD ≤ 5 percentage points).
- Median step to 90% success among converged seeds: 278,528.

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
