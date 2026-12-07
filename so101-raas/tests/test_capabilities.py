from pathlib import Path

from raas.capabilities.registry import CapabilityRegistry


def test_registry_loads_all_five_capabilities(tmp_path: Path):
    config = tmp_path / "capabilities.yaml"
    config.write_text(
        """
capabilities:
  touch:
    name: Touch
    training_environment: WarpTouch-v1
    deployment_environment: MuJoCoTouch-v1
    algorithm: PPO
    policy_version: test
    checkpoint: C:/missing/checkpoint.pt
    enabled: true
  look_at:
    name: LookAt
    training_environment: WarpLookAt-v1
    deployment_environment: MuJoCoLookAt-v1
    algorithm: PPO
    policy_version: test
    checkpoint: C:/missing/checkpoint.pt
    enabled: true
  move:
    name: Move
    training_environment: WarpMove-v1
    deployment_environment: MuJoCoMove-v1
    algorithm: PPO
    policy_version: test
    checkpoint: C:/missing/checkpoint.pt
    enabled: true
  pick_lift:
    name: PickLift
    training_environment: WarpPickLift-v1
    deployment_environment: MuJoCoPickLift-v1
    algorithm: PPO
    policy_version: test
    checkpoint: C:/missing/checkpoint.pt
    enabled: true
  pick_and_place:
    name: PickAndPlace
    training_environment: WarpPickAndPlace-v1
    deployment_environment: MuJoCoPickAndPlace-v1
    algorithm: PPO
    policy_version: test
    checkpoint: C:/missing/checkpoint.pt
    enabled: true
""",
        encoding="utf-8",
    )
    registry = CapabilityRegistry(config)
    assert len(registry.list()) == 5
    assert registry.get("pick_and_place").deployment_environment == "MuJoCoPickAndPlace-v1"
