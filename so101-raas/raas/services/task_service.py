from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from raas.db.models import Robot, RobotStatus, Task, TaskResult, TaskStatus


def utcnow():
    return datetime.now(timezone.utc)


def _parameters_to_dict(value: Any) -> dict:
    """Normalize task parameters from either a Pydantic model or a plain dict.

    Phase 1/2 uses TaskCreate.parameters as dict[str, Any], while older RaaS
    versions used a dedicated Pydantic parameters model. Supporting both keeps
    the API backward compatible and avoids `.model_dump()` failures.
    """
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return dict(value)
    try:
        return dict(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"unsupported task parameters type: {type(value).__name__}") from exc


def create_task(db: Session, payload) -> Task:
    task = Task(
        id=f"job_{uuid.uuid4().hex[:12]}",
        task_type=payload.task_type,
        controller=payload.controller,
        priority=payload.priority,
        parameters=_parameters_to_dict(payload.parameters),
        status=TaskStatus.QUEUED.value,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def get_task(db: Session, task_id: str) -> Task | None:
    return db.scalar(select(Task).options(joinedload(Task.result)).where(Task.id == task_id))


def list_tasks(db: Session, limit: int = 100) -> list[Task]:
    return list(
        db.scalars(
            select(Task).options(joinedload(Task.result)).order_by(Task.created_at.desc()).limit(limit)
        ).all()
    )


def cancel_task(db: Session, task_id: str) -> Task | None:
    task = db.get(Task, task_id)
    if task is None:
        return None
    if task.status in {TaskStatus.QUEUED.value, TaskStatus.ASSIGNED.value}:
        task.status = TaskStatus.CANCELLED.value
        task.completed_at = utcnow()
        db.commit()
        db.refresh(task)
    return task


def list_robots(db: Session) -> list[Robot]:
    return list(db.scalars(select(Robot).order_by(Robot.id)).all())


def system_metrics(db: Session) -> dict:
    total = db.scalar(select(func.count(Task.id))) or 0

    completed = db.scalar(
        select(func.count(Task.id)).where(
            Task.status == TaskStatus.COMPLETED.value
        )
    ) or 0

    failed = db.scalar(
        select(func.count(Task.id)).where(
            Task.status == TaskStatus.FAILED.value
        )
    ) or 0

    queued = db.scalar(
        select(func.count(Task.id)).where(
            Task.status == TaskStatus.QUEUED.value
        )
    ) or 0

    running = db.scalar(
        select(func.count(Task.id)).where(
            Task.status.in_([
                TaskStatus.ASSIGNED.value,
                TaskStatus.RUNNING.value,
            ])
        )
    ) or 0

    # Policy success is evaluated only among cleanly completed executions.
    policy_success_count = db.scalar(
        select(func.count(TaskResult.id))
        .join(Task, Task.id == TaskResult.task_id)
        .where(
            Task.status == TaskStatus.COMPLETED.value,
            TaskResult.success.is_(True),
        )
    ) or 0

    policy_result_count = db.scalar(
        select(func.count(TaskResult.id))
        .join(Task, Task.id == TaskResult.task_id)
        .where(
            Task.status == TaskStatus.COMPLETED.value
        )
    ) or 0

    # Execution time is also calculated only from cleanly completed jobs.
    avg_time = db.scalar(
        select(func.avg(TaskResult.execution_time))
        .join(Task, Task.id == TaskResult.task_id)
        .where(
            Task.status == TaskStatus.COMPLETED.value
        )
    )

    robots_total = db.scalar(select(func.count(Robot.id))) or 0

    robots_online = db.scalar(
        select(func.count(Robot.id)).where(
            Robot.status != RobotStatus.OFFLINE.value
        )
    ) or 0

    policy_success_rate = (
        policy_success_count / policy_result_count
        if policy_result_count
        else 0.0
    )

    terminal_executions = completed + failed
    service_reliability = (
        completed / terminal_executions
        if terminal_executions
        else 0.0
    )

    return {
        "total_tasks": total,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "queued_tasks": queued,
        "running_tasks": running,

        # Backward-compatible alias used by older dashboard/client code.
        "success_rate": policy_success_rate,

        "policy_success_rate": policy_success_rate,
        "service_reliability": service_reliability,

        "avg_execution_time": (
            float(avg_time)
            if avg_time is not None
            else None
        ),
        "robots_total": robots_total,
        "robots_online": robots_online,
    }

