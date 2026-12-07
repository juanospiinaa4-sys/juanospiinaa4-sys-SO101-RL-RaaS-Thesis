# WarpTouch-v1 Deterministic Inference Evaluation

Each seed was evaluated for **100 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 99.0% | 99/100 | 20.44 | 100.0% |
| 2 | 94.0% | 94/100 | 24.85 | 100.0% |
| 3 | 99.0% | 99/100 | 12.38 | 100.0% |
| 4 | 99.0% | 99/100 | 15.73 | 100.0% |
| 5 | 97.0% | 97/100 | 15.92 | 100.0% |

- Mean deterministic success across seeds: **97.60%** (SD 2.19%)
- Best evaluated seed: **1** with **99.0%** success.
- Inference showcase video: `thesis_campaign_results\Touch\videos\Touch_best_seed_1.mp4` (**10.2 seconds**, 9 successful deterministic rollout(s), reset seeds [100000, 100001, 100002, 100003, 100004, 100005, 100006, 100007, 100008]).
