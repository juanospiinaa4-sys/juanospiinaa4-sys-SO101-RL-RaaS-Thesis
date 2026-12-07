# Graph Report - so101-raas  (2026-10-14)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 371 nodes · 964 edges · 33 communities (8 shown, 25 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 61 edges (avg confidence: 0.95)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 12

## God Nodes (most connected - your core abstractions)
1. `Task` - 26 edges
2. `Robot` - 20 edges
3. `TaskStatus` - 20 edges
4. `ExecutionResult` - 17 edges
5. `TaskResult` - 17 edges
6. `write_telemetry()` - 15 edges
7. `get_capability_registry()` - 15 edges
8. `Worker` - 14 edges
9. `RobotStatus` - 14 edges
10. `Worker` - 14 edges

## Surprising Connections (you probably didn't know these)
- `NexusMujocoExecutor` --uses--> `ExecutionResult`  [INFERRED]
  data/final/heldout_nominal_v1/nexus_mujoco.py → raas/executors/base.py
- `NexusMujocoExecutor` --uses--> `PerturbationConfig`  [INFERRED]
  data/final/heldout_nominal_v1/nexus_mujoco.py → raas/robustness.py
- `Worker` --uses--> `Robot`  [INFERRED]
  data/final/heldout_nominal_v1/worker_main.py → raas/db/models.py
- `Worker` --uses--> `RobotStatus`  [INFERRED]
  data/final/heldout_nominal_v1/worker_main.py → raas/db/models.py
- `Worker` --uses--> `Task`  [INFERRED]
  data/final/heldout_nominal_v1/worker_main.py → raas/db/models.py

## Import Cycles
- None detected.

## Communities (33 total, 25 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.06
Nodes (17): NexusMujocoExecutor, publish(), ensure_artifact_dirs(), live_frame_path(), telemetry_path(), video_path(), write_telemetry(), get_capability_registry() (+9 more)

### Community 1 - "Community 1"
Cohesion: 0.08
Nodes (39): analytics_frame(), analytics_frame(), get(), get(), fmean(), main(), median(), wilson_interval() (+31 more)

### Community 2 - "Community 2"
Cohesion: 0.10
Nodes (30): cancel_task(), create_task(), get_task(), list_robots(), list_tasks(), _parameters_to_dict(), system_metrics(), utcnow() (+22 more)

### Community 3 - "Community 3"
Cohesion: 0.08
Nodes (28): cancel(), capabilities(), capability(), health(), latest_frame(), lifespan(), metrics(), robot_stream() (+20 more)

### Community 4 - "Community 4"
Cohesion: 0.10
Nodes (14): exact_mcnemar_p(), parse_float(), parse_int(), read_csv(), validate_file(), wilson(), write_csv(), exact_mcnemar_p() (+6 more)

### Community 5 - "Community 5"
Cohesion: 0.18
Nodes (12): CapabilityOut, MetricsOut, RobotOut, TaskCreate, TaskOut, TaskResultOut, CapabilityOut, MetricsOut (+4 more)

### Community 6 - "Community 6"
Cohesion: 0.23
Nodes (3): Capability, CapabilityRegistry, test_registry_loads_all_five_capabilities()

### Community 7 - "Community 7"
Cohesion: 0.42
Nodes (5): ensure_artifact_dirs(), live_frame_path(), telemetry_path(), video_path(), write_telemetry()

## Knowledge Gaps
- **1 isolated node(s):** `so101-raas`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 86 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **25 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `get_capability_registry()` connect `Community 0` to `Community 3`, `Community 6`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 15 inferred relationships involving `Task` (e.g. with `cancel_task()` and `get_task()`) actually correct?**
  _`Task` has 15 INFERRED edges - model-reasoned connections that need verification._
- **What connects `so101-raas` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.05583308845136644 - nodes in this community are weakly interconnected._
- **Why does `CapabilityRegistry` connect `Community 6` to `Community 0`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.08221153846153846 - nodes in this community are weakly interconnected._
- **Should `Community 2` be split into smaller, more focused modules?**
  _Cohesion score 0.09722222222222222 - nodes in this community are weakly interconnected._