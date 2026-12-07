from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ExecutionResult:
    success: bool
    execution_time: float
    position_error: float | None = None
    steps: int | None = None
    episode_return: float | None = None
    failure_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class RobotExecutor(Protocol):
    policy_version: str

    def execute(self, task_type: str, parameters: dict) -> ExecutionResult: ...

    def close(self) -> None: ...
