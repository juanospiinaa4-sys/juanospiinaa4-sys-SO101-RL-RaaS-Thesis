# WarpPickAndPlace-v1 Deterministic Inference Evaluation

Each seed was evaluated for **200 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 19.0% | 38/200 | 0.37 | 23.8% |

- Mean deterministic success across seeds: **19.00%**
- Best evaluated seed: **1** with **19.0%** success.
- Inference showcase video: `thesis_campaign_results\PickAndPlace\videos\PickAndPlace_best_seed_1.mp4` (**11.7 seconds**, 3 successful deterministic rollout(s), reset seeds [100008, 100016, 100020]).
