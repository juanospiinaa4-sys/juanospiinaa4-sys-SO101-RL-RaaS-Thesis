# SO101-Nexus Multi-Environment Reinforcement-Learning Thesis Results

This report combines the available training and deterministic inference results for the continuous multi-environment seed campaign.

## Cross-environment training summary

| Environment | Method | Seeds | Mean best training success | Mean final training success | Mean SPS |
|---|---|---:|---:|---:|---:|
| WarpPickAndPlace-v1 | bc_ppo | 1 | 23.8% | 19.8% | 3133 |

## Cross-environment deterministic evaluation

| Environment | Method | Seeds | Mean evaluation success | Best evaluation success | Best seed | Video |
|---|---|---:|---:|---:|---:|---|
| WarpPickAndPlace-v1 | bc_ppo | 1 | 19.0% | 19.0% | 1 | thesis_campaign_results\PickAndPlace\videos\PickAndPlace_best_seed_1.mp4 |

## Interpretation guidance

- Report deterministic MuJoCo evaluation success as the primary final-policy performance metric.
- Use TensorBoard training success/return curves to explain convergence and sample efficiency.
- Report mean ± standard deviation across seeds to quantify repeatability.
- Do not treat StackCube as a validated baseline unless the experimental campaign actually produces reproducible learning; the upstream repository currently reports no established baseline for that task.
- PickAndPlace should be discussed separately because its validated recipe is substantially longer and uses task-specific reward/schedule settings.

---

## Detailed results: WarpPickAndPlace-v1

# WarpPickAndPlace-v1 Multi-Seed Training Analysis

- Method: **bc_ppo**
- Recipe status: **upstream-validated-long**
- Seeds analyzed: **1**
- Timesteps per seed: **160,000,000**
- Parallel environments: **1024**

| Seed | Best success | Final success | Steps to 90% | Final return | SPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 23.8% | 19.8% | — | 55.04 | 3133 |

## Aggregate training metrics

- Mean best training success: **23.75%**
- Mean final training success: **19.75%**
- Mean late-run throughput: **3133 SPS**

Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.

# WarpPickAndPlace-v1 Deterministic Inference Evaluation

Each seed was evaluated for **200 deterministic MuJoCo episodes** using the saved best checkpoint.

| Seed | Eval success | Successes | Mean return | Training checkpoint success |
|---:|---:|---:|---:|---:|
| 1 | 19.0% | 38/200 | 0.37 | 23.8% |

- Mean deterministic success across seeds: **19.00%**
- Best evaluated seed: **1** with **19.0%** success.
- Inference showcase video: `thesis_campaign_results\PickAndPlace\videos\PickAndPlace_best_seed_1.mp4` (**11.7 seconds**, 3 successful deterministic rollout(s), reset seeds [100008, 100016, 100020]).
