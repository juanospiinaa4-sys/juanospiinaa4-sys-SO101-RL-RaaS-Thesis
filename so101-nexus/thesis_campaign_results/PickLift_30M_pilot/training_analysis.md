# WarpPickLift-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **thesis-efficient-bc-ppo**
- Seeds analyzed: **5**
- Timesteps per seed: **30,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.2% | 97.0% | 4,964,352 | 423.63 | 3117 |
| 2 | 99.2% | 97.5% | 2,883,584 | 438.41 | 3131 |
| 3 | 98.0% | 93.2% | 5,177,344 | 378.30 | 3110 |
| 4 | 98.2% | 96.2% | 4,145,152 | 426.06 | 2936 |
| 5 | 96.5% | 92.5% | 21,282,816 | 398.64 | 2886 |

## Aggregate training metrics

- Mean best training success: **98.25%** (SD 1.13%)
- Mean final training success: **95.30%** (SD 2.27%)
- Mean late-run throughput: **3036 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
