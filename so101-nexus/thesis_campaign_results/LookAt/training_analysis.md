# WarpLookAt-v1 Multi-Seed Training Analysis

- Method: **ppo**
- Recipe status: **upstream-solved**
- Seeds analyzed: **5**
- Timesteps per seed: **5,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 100.0% | 100.0% | 1,343,488 | 508.02 | 3981 |
| 2 | 100.0% | 100.0% | 606,208 | 506.09 | 3949 |
| 3 | 100.0% | 100.0% | 655,360 | 507.43 | 3955 |
| 4 | 100.0% | 100.0% | 655,360 | 506.51 | 3958 |
| 5 | 100.0% | 100.0% | 393,216 | 507.19 | 3935 |

## Aggregate training metrics

- Mean best training success: **100.00%** (SD 0.00%)
- Mean final training success: **100.00%** (SD 0.00%)
- Mean late-run throughput: **3956 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
