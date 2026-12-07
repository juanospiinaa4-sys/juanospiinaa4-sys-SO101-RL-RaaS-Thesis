from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
LIVE_DIR = DATA_DIR / "live"
TELEMETRY_DIR = DATA_DIR / "telemetry"
EXPERIMENT_DIR = DATA_DIR / "experiments"


def ensure_artifact_dirs() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)


def video_path(task_id: str) -> Path:
    ensure_artifact_dirs()
    return VIDEO_DIR / f"{task_id}.mp4"


def live_frame_path(robot_id: str) -> Path:
    ensure_artifact_dirs()
    safe = robot_id.replace("/", "_").replace("\\", "_")
    return LIVE_DIR / f"{safe}.jpg"


def telemetry_path(robot_id: str) -> Path:
    ensure_artifact_dirs()
    safe = robot_id.replace("/", "_").replace("\\", "_")
    return TELEMETRY_DIR / f"{safe}.json"


def write_telemetry(robot_id: str, payload: dict[str, Any]) -> Path:
    """
    Publish the latest worker telemetry for one robot.

    Windows may temporarily lock the destination JSON while another process
    (for example the FastAPI telemetry endpoint) is reading it. Telemetry is
    operational metadata and must never cause an otherwise valid robot job to
    fail, so replacement is retried briefly and then skipped if Windows keeps
    the destination locked.
    """
    path = telemetry_path(robot_id)

    tmp = path.with_name(
        f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )

    serialized = json.dumps(
        payload,
        indent=2,
        default=str,
    )

    try:
        tmp.write_text(serialized, encoding="utf-8")

        last_error: PermissionError | None = None

        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return path
            except PermissionError as exc:
                last_error = exc

                # Give short-lived Windows file handles time to close.
                time.sleep(0.01 * (attempt + 1))

        # Telemetry must not turn a successful simulation into a FAILED job.
        print(
            "[telemetry] warning: could not publish latest telemetry "
            f"for robot={robot_id} after retries: {last_error}"
        )

        return path

    except OSError as exc:
        # Telemetry is best-effort auxiliary output. Keep the control/job
        # execution alive even if telemetry storage temporarily fails.
        print(
            "[telemetry] warning: telemetry write failed "
            f"for robot={robot_id}: {exc}"
        )

        return path

    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass