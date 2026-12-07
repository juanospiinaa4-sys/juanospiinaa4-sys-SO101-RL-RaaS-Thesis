# WarpLookAt-v1 Deterministic Inference Evaluation

Each seed was evaluated for **100 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 100.0% | 100/100 | 5.70 | 100.0% |
| 2 | 100.0% | 100/100 | 6.04 | 100.0% |
| 3 | 100.0% | 100/100 | 5.80 | 100.0% |
| 4 | 100.0% | 100/100 | 4.10 | 100.0% |
| 5 | 100.0% | 100/100 | 6.00 | 100.0% |

- Mean deterministic success across seeds: **100.00%** (SD 0.00%)
- Best evaluated seed: **2** with **100.0%** success.
- Inference showcase video: `thesis_campaign_results\LookAt\videos\LookAt_best_seed_2.mp4` (**10.1 seconds**, 20 successful deterministic rollout(s), reset seeds [110000, 110001, 110002, 110003, 110004, 110005, 110006, 110007, 110008, 110009, 110010, 110011, 110012, 110013, 110014, 110015, 110016, 110017, 110018, 110019]).
