# WarpPickLift-v1 Deterministic Inference Evaluation

Each seed was evaluated for **100 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 53.0% | 53/100 | 0.75 | 95.5% |
| 2 | 93.0% | 93/100 | 1.34 | 90.5% |
| 3 | 55.0% | 55/100 | 0.86 | 93.5% |
| 4 | 66.0% | 66/100 | 0.99 | 96.0% |
| 5 | 73.0% | 73/100 | 1.09 | 92.0% |

- Mean deterministic success across seeds: **68.00%** (SD 16.19%)
- Best evaluated seed: **2** with **93.0%** success.
- Inference showcase video: `thesis_campaign_results\PickLift\videos\PickLift_best_seed_2.mp4` (**10.9 seconds**, 6 successful deterministic rollout(s), reset seeds [110000, 110002, 110003, 110004, 110005, 110006]).
