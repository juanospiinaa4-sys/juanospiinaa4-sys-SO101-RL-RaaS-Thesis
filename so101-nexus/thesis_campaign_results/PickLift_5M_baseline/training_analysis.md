# WarpPickLift-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **thesis-efficient-bc-ppo**
- Seeds analyzed: **5**
- Timesteps per seed: **5,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 95.5% | 94.8% | 2,981,888 | 392.71 | 3006 |
| 2 | 90.5% | 90.5% | 4,980,736 | 298.64 | 3241 |
| 3 | 93.5% | 93.0% | 4,374,528 | 358.76 | 3246 |
| 4 | 96.0% | 92.2% | 3,145,728 | 353.62 | 3207 |
| 5 | 92.0% | 92.0% | 4,489,216 | 350.48 | 3185 |

## Aggregate training metrics

- Mean best training success: **93.50%** (SD 2.32%)
- Mean final training success: **92.50%** (SD 1.55%)
- Mean late-run throughput: **3177 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
