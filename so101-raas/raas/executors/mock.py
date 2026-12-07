import random
import time

from raas.capabilities import get_capability_registry
from raas.executors.base import ExecutionResult


class MockExecutor:
    policy_version = "capability-mock-v2"

    def execute(self, task_type: str, parameters: dict) -> ExecutionResult:
        capability = get_capability_registry().require(task_type)
        seed = parameters.get("seed")
        rng = random.Random(seed)
        start = time.perf_counter()
        time.sleep(rng.uniform(0.15, 0.45))
        success = rng.random() < 0.93
        elapsed = time.perf_counter() - start
        error = rng.uniform(0.002, 0.02) if success else rng.uniform(0.03, 0.12)
        return ExecutionResult(
            success=success,
            execution_time=elapsed,
            position_error=error,
            steps=rng.randint(80, 300),
            episode_return=rng.uniform(50, 200),
            failure_reason=None if success else f"mock {task_type} failure",
            metrics={
                "backend": "mock",
                "capability_id": task_type,
                "capability_name": capability.name,
                "deployment_environment": capability.deployment_environment,
                "policy_version": capability.policy_version,
            },
        )

    def close(self) -> None:
        return None
