from __future__ import annotations

import json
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
    """Atomically publish the latest worker telemetry for one robot."""
    path = telemetry_path(robot_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path
