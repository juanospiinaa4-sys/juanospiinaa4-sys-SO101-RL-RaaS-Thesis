# WarpMove-v1 Multi-Seed Training Analysis

- Method: **ppo**
- Recipe status: **upstream-solved**
- Seeds analyzed: **5**
- Timesteps per seed: **5,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 100.0% | 100.0% | 278,528 | 509.83 | 4046 |
| 2 | 100.0% | 100.0% | 278,528 | 508.91 | 4122 |
| 3 | 100.0% | 100.0% | 278,528 | 509.46 | 4038 |
| 4 | 100.0% | 100.0% | 393,216 | 509.93 | 4051 |
| 5 | 100.0% | 100.0% | 278,528 | 506.14 | 4052 |

## Aggregate training metrics

- Mean best training success: **100.00%** (SD 0.00%)
- Mean final training success: **100.00%** (SD 0.00%)
- Mean late-run throughput: **4062 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
