# WarpPickAndPlace-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **upstream-validated-long**
- Seeds analyzed: **1**
- Timesteps per seed: **160,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 23.8% | 19.8% | — | 55.04 | 3133 |

## Aggregate training metrics

- Mean best training success: **23.75%**
- Mean final training success: **19.75%**
- Mean late-run throughput: **3133 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.
