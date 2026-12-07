# WarpPickLift-v1 Deterministic Inference Evaluation

Each seed was evaluated for **200 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 83.5% | 167/200 | 1.23 | 84.8% |
| 2 | 100.0% | 200/200 | 1.44 | 99.0% |
| 3 | 0.0% | 0/200 | 0.16 | 0.0% |
| 4 | 86.5% | 173/200 | 1.28 | 68.0% |
| 5 | 87.0% | 174/200 | 1.27 | 93.2% |

- Mean deterministic success across seeds: **71.40%** (SD 40.42%)
- Best evaluated seed: **2** with **100.0%** success.
- Inference showcase video: `thesis_campaign_results\PickLift\videos\PickLift_best_seed_2.mp4` (**10.0 seconds**, 7 successful deterministic rollout(s), reset seeds [110000, 110001, 110002, 110003, 110004, 110005, 110006]).
