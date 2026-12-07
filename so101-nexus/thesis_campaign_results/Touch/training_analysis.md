# WarpTouch-v1 Multi-Seed Training Analysis

- Method: **ppo**
- Recipe status: **upstream-solved**
- Seeds analyzed: **5**
- Timesteps per seed: **5,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 100.0% | 100.0% | 3,014,656 | 487.76 | 3581 |
| 2 | 100.0% | 100.0% | 1,622,016 | 493.65 | 3576 |
| 3 | 100.0% | 100.0% | 573,440 | 494.25 | 3560 |
| 4 | 100.0% | 100.0% | 802,816 | 491.71 | 3565 |
| 5 | 100.0% | 100.0% | 573,440 | 494.42 | 3539 |

## Aggregate training metrics

- Mean best training success: **100.00%** (SD 0.00%)
- Mean final training success: **100.00%** (SD 0.00%)
- Mean late-run throughput: **3564 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
