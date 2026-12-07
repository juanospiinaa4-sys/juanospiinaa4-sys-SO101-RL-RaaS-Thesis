# WarpPickLift-v1 Deterministic Inference Evaluation

Each seed was evaluated for **200 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 96.0% | 192/200 | 1.40 | 89.5% |
| 2 | 98.5% | 197/200 | 1.42 | 93.5% |
| 3 | 90.5% | 181/200 | 1.33 | 90.8% |
| 4 | 20.0% | 40/200 | 0.42 | 3.0% |
| 5 | 0.0% | 0/200 | 0.15 | 0.0% |

- Mean deterministic success across seeds: **61.00%** (SD 47.18%)
- Best evaluated seed: **2** with **98.5%** success.
- Inference showcase video: `thesis_campaign_results\PickLift\videos\PickLift_best_seed_2.mp4` (**10.1 seconds**, 6 successful deterministic rollout(s), reset seeds [110000, 110001, 110002, 110003, 110004, 110005]).
