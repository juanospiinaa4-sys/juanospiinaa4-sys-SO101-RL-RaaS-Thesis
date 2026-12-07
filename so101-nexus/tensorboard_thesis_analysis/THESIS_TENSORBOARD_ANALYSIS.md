# SO101-Nexus TensorBoard Thesis Analysis

Generated directly from TensorBoard scalar event files.

Shaded learning-curve regions: **95% confidence interval of the seed mean**.

## Cross-environment / cross-budget summary

| Environment | Method | Budget | Seeds | Best train mean | Final train mean | SD final | Median step to 90% | Best MuJoCo val mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WarpPickAndPlace-v1 | bc_ppo | 160M | 1 | 23.75% | 19.75% | — | — | — |

## Interpretation guide

- Solid line: mean across independent seeds.
- Shaded region: uncertainty across seeds.
- Narrow shadow: reproducible learning trajectories.
- Wide shadow: seed-sensitive optimization or different convergence times.
- Training success and MuJoCo validation are kept separate.

## Detailed experiment reports

- `WarpPickAndPlace-v1__bc_ppo__160M/analysis.md`
