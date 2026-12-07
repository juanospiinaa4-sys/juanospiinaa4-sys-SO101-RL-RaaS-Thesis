from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TaskCreate(BaseModel):
    task_type: str = "pick_and_place"
    controller: str = "rl"
    priority: int = 0
    parameters: dict[str, Any] = Field(default_factory=dict)


class TaskResultOut(BaseModel):
    success: bool
    execution_time: float
    position_error: float | None = None
    steps: int | None = None
    episode_return: float | None = None
    failure_reason: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class TaskOut(BaseModel):
    id: str
    task_type: str
    status: str
    robot_id: str | None
    controller: str
    priority: int
    parameters: dict[str, Any]
    created_at: datetime
    assigned_at: datetime | None
    started_at: datetime | None
    completed_at: datetime | None
    result: TaskResultOut | None = None


class RobotOut(BaseModel):
    id: str
    status: str
    executor: str
    policy_version: str | None
    last_heartbeat: datetime
    jobs_completed: int
    jobs_failed: int


class MetricsOut(BaseModel):
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    queued_tasks: int
    running_tasks: int
    success_rate: float
    policy_success_rate: float
    service_reliability: float
    avg_execution_time: float | None
    robots_total: int
    robots_online: int


class CapabilityOut(BaseModel):
    id: str
    name: str
    description: str
    training_environment: str
    deployment_environment: str
    algorithm: str
    policy_version: str
    checkpoint: str
    enabled: bool
    checkpoint_exists: bool
    status: str
    episode_length: int
    video_fps: int

