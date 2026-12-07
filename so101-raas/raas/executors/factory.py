from raas.executors.mock import MockExecutor
from raas.executors.nexus_mujoco import NexusMujocoExecutor
from raas.executors.nexus_warp import NexusWarpExecutor


def build_executor(settings):
    name = settings.executor.lower()
    if name == "mock":
        return MockExecutor()
    if name == "nexus_mujoco":
        return NexusMujocoExecutor(settings)
    if name == "nexus_warp":
        return NexusWarpExecutor(settings)
    raise ValueError(
        f"unknown executor {settings.executor!r}; use mock, nexus_mujoco, or nexus_warp"
    )
