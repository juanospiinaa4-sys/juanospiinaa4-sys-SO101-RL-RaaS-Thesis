# PickLift Checkpoint Transfer Diagnostic

Deterministic MuJoCo episodes per checkpoint: 200

| Seed | Best checkpoint | Final checkpoint | Final - Best | Winner |
|---:|---:|---:|---:|---|
| 1 | 51.0% | 48.0% | -3.0 pp | best_agent.pt |
| 2 | 97.0% | 97.0% | +0.0 pp | tie |
| 3 | 54.0% | 55.0% | +1.0 pp | agent.pt |
| 4 | 72.5% | 74.0% | +1.5 pp | agent.pt |
| 5 | 72.5% | 65.5% | -7.0 pp | best_agent.pt |

## Aggregate

- Best-checkpoint mean: **69.4%** (SD 18.4%)
- Final-checkpoint mean: **67.9%** (SD 19.1%)

**Interpretation:** best and final checkpoints transfer similarly on average. Checkpoint selection alone is unlikely to explain the PickLift gap.
