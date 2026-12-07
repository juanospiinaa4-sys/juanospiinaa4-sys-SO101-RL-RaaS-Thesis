from __future__ import annotations

import argparse
import signal
import time
from datetime import datetime, timezone

from sqlalchemy import select

from raas.core.config import get_settings
from raas.db.models import Robot, RobotStatus, Task, TaskResult, TaskStatus
from raas.db.session import SessionLocal, init_db
from raas.executors.factory import build_executor


def utcnow():
    return datetime.now(timezone.utc)


class Worker:
    def __init__(self, robot_id: str):
        self.robot_id = robot_id
        self.settings = get_settings()
        self.executor = build_executor(self.settings)
        self.running = True
        self.last_heartbeat = 0.0

    def register(self):
        with SessionLocal() as db:
            robot = db.get(Robot, self.robot_id)
            if robot is None:
                robot = Robot(id=self.robot_id)
                db.add(robot)
            robot.status = RobotStatus.AVAILABLE.value
            robot.executor = self.settings.executor
            robot.policy_version = self.executor.policy_version
            robot.last_heartbeat = utcnow()
            db.commit()

    def heartbeat(self, status: str | None = None):
        now = time.monotonic()
        if status is None and now - self.last_heartbeat < self.settings.heartbeat_seconds:
            return
        with SessionLocal() as db:
            robot = db.get(Robot, self.robot_id)
            if robot:
                robot.last_heartbeat = utcnow()
                if status:
                    robot.status = status
                db.commit()
        self.last_heartbeat = now

    def claim_task(self) -> str | None:
        # Compare-and-swap claim: several workers may see the same candidate, but only
        # one can change it from QUEUED -> ASSIGNED. Losers retry on the next loop.
        from sqlalchemy import update

        with SessionLocal() as db:
            candidate = db.scalar(
                select(Task.id)
                .where(Task.status == TaskStatus.QUEUED.value)
                .order_by(Task.priority.desc(), Task.created_at.asc())
                .limit(1)
            )
            if candidate is None:
                return None
            now = utcnow()
            result = db.execute(
                update(Task)
                .where(Task.id == candidate, Task.status == TaskStatus.QUEUED.value)
                .values(
                    status=TaskStatus.ASSIGNED.value,
                    robot_id=self.robot_id,
                    assigned_at=now,
                )
            )
            if result.rowcount != 1:
                db.rollback()
                return None
            robot = db.get(Robot, self.robot_id)
            if robot:
                robot.status = RobotStatus.BUSY.value
                robot.last_heartbeat = now
            db.commit()
            return candidate

    def execute_task(self, task_id: str):
        with SessionLocal() as db:
            task = db.get(Task, task_id)
            if task is None:
                return
            task.status = TaskStatus.RUNNING.value
            task.started_at = utcnow()
            params = dict(task.parameters or {})
            params["_task_id"] = task_id
            params["_robot_id"] = self.robot_id
            task_type = task.task_type
            db.commit()

        try:
            result = self.executor.execute(task_type, params)
            with SessionLocal() as db:
                task = db.get(Task, task_id)
                robot = db.get(Robot, self.robot_id)
                if task is None:
                    return
                task.status = TaskStatus.COMPLETED.value if result.success else TaskStatus.FAILED.value
                task.completed_at = utcnow()
                db.add(TaskResult(
                    task_id=task_id,
                    success=result.success,
                    execution_time=result.execution_time,
                    position_error=result.position_error,
                    steps=result.steps,
                    episode_return=result.episode_return,
                    failure_reason=result.failure_reason,
                    metrics=result.metrics,
                ))
                if robot:
                    if result.success:
                        robot.jobs_completed += 1
                    else:
                        robot.jobs_failed += 1
                    robot.status = RobotStatus.AVAILABLE.value
                    robot.last_heartbeat = utcnow()
                db.commit()
            print(
                f"[worker] {task_id} finished status={TaskStatus.COMPLETED.value if result.success else TaskStatus.FAILED.value} "
                f"success={result.success} steps={result.steps} return={result.episode_return:.3f} "
                f"time={result.execution_time:.2f}s"
            )
            video_url = (result.metrics or {}).get("video_url") if result.metrics else None
            if video_url:
                print(f"[worker] replay={video_url}")
        except Exception as exc:
            with SessionLocal() as db:
                task = db.get(Task, task_id)
                robot = db.get(Robot, self.robot_id)
                if task:
                    task.status = TaskStatus.FAILED.value
                    task.completed_at = utcnow()
                    existing = db.scalar(select(TaskResult).where(TaskResult.task_id == task_id))
                    if existing is None:
                        db.add(TaskResult(task_id=task_id, success=False, execution_time=0.0, failure_reason=str(exc), metrics={"exception_type": type(exc).__name__}))
                if robot:
                    robot.jobs_failed += 1
                    robot.status = RobotStatus.ERROR.value
                    robot.last_heartbeat = utcnow()
                db.commit()
            raise

    def loop(self):
        self.register()
        print(f"[worker] robot={self.robot_id} executor={self.settings.executor} policy={self.executor.policy_version}")
        while self.running:
            self.heartbeat()
            task_id = self.claim_task()
            if task_id is None:
                time.sleep(0.25)
                continue
            print(f"[worker] {self.robot_id} claimed {task_id}")
            try:
                self.execute_task(task_id)
            except Exception as exc:
                print(f"[worker] task {task_id} failed with exception: {exc}")
                time.sleep(1.0)
            else:
                self.heartbeat(RobotStatus.AVAILABLE.value)

    def stop(self, *_):
        self.running = False
        try:
            self.heartbeat(RobotStatus.OFFLINE.value)
        finally:
            self.executor.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-id", default="SO101-01")
    args = parser.parse_args()
    init_db()
    worker = Worker(args.robot_id)
    signal.signal(signal.SIGINT, worker.stop)
    signal.signal(signal.SIGTERM, worker.stop)
    try:
        worker.loop()
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
