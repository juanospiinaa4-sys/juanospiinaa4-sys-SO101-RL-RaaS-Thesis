# WarpPickLift-v1 Deterministic Inference Evaluation

Each seed was evaluated for **200 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 96.0% | 192/200 | 1.40 | 89.5% |
| 2 | 98.5% | 197/200 | 1.42 | 93.5% |
| 3 | 90.5% | 181/200 | 1.33 | 90.8% |
| 4 | 86.5% | 173/200 | 1.28 | 68.0% |
| 5 | 87.0% | 174/200 | 1.27 | 93.2% |

- Mean deterministic success across seeds: **91.70%** (SD 5.37%)
- Best evaluated seed: **2** with **98.5%** success.
- Inference showcase video: `thesis_campaign_results\PickLift\videos\PickLift_best_seed_2.mp4` (**10.1 seconds**, 6 successful deterministic rollout(s), reset seeds [110000, 110001, 110002, 110003, 110004, 110005]).
