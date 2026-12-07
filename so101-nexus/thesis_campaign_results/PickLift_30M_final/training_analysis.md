# WarpPickLift-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **thesis-efficient-bc-ppo**
- Seeds analyzed: **5**
- Timesteps per seed: **30,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 98.2% | 97.5% | 5,390,336 | 421.00 | 2977 |
| 2 | 100.0% | 99.0% | 2,916,352 | 438.13 | 2994 |
| 3 | 0.2% | 0.0% | — | 0.16 | 2949 |
| 4 | 98.2% | 96.2% | 4,145,152 | 426.06 | 2936 |
| 5 | 96.5% | 92.5% | 21,282,816 | 398.64 | 2886 |

## Aggregate training metrics

- Mean best training success: **78.65%** (SD 43.84%)
- Mean final training success: **77.05%** (SD 43.14%)
- Mean late-run throughput: **2948 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
