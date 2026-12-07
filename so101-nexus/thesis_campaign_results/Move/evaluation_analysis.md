# WarpMove-v1 Deterministic Inference Evaluation

Each seed was evaluated for **100 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 100.0% | 100/100 | 3.47 | 100.0% |
| 2 | 100.0% | 100/100 | 4.14 | 100.0% |
| 3 | 100.0% | 100/100 | 2.97 | 100.0% |
| 4 | 100.0% | 100/100 | 4.78 | 100.0% |
| 5 | 100.0% | 100/100 | 3.09 | 100.0% |

- Mean deterministic success across seeds: **100.00%** (SD 0.00%)
- Best evaluated seed: **4** with **100.0%** success.
- Inference showcase video: `thesis_campaign_results\Move\videos\Move_best_seed_4.mp4` (**10.3 seconds**, 21 successful deterministic rollout(s), reset seeds [130000, 130001, 130002, 130003, 130004, 130005, 130006, 130007, 130008, 130009, 130010, 130011, 130012, 130013, 130014, 130015, 130016, 130017, 130018, 130019, 130020]).
