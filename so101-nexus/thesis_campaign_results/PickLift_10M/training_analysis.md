# WarpPickLift-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **thesis-efficient-bc-ppo**
- Seeds analyzed: **5**
- Timesteps per seed: **10,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.2% | 97.0% | 4,964,352 | 423.63 | 3117 |
| 2 | 99.2% | 97.5% | 2,883,584 | 438.41 | 3131 |
| 3 | 98.0% | 93.2% | 5,177,344 | 378.30 | 3110 |
| 4 | 50.7% | 44.8% | — | 68.60 | 3126 |
| 5 | 0.2% | 0.0% | — | 0.16 | 3099 |

## Aggregate training metrics

- Mean best training success: **69.50%** (SD 43.96%)
- Mean final training success: **66.50%** (SD 43.31%)
- Mean late-run throughput: **3117 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
