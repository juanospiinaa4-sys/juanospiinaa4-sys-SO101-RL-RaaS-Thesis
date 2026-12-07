from contextlib import asynccontextmanager
import asyncio
import json
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from raas.api.schemas import CapabilityOut, MetricsOut, RobotOut, TaskCreate, TaskOut
from raas.artifacts import live_frame_path, telemetry_path, video_path
from raas.capabilities import get_capability_registry
from raas.db.session import get_db, init_db
from raas.services.task_service import cancel_task, create_task, get_task, list_robots, list_tasks, system_metrics


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="SO101 RaaS API",
    version="0.5.0",
    description="Robotics-as-a-Service gateway for trained SO101-Nexus capabilities with MuJoCo deployment artifacts.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "so101-raas", "version": "0.5.0"}


@app.get("/capabilities", response_model=list[CapabilityOut])
def capabilities():
    return get_capability_registry().list()


@app.get("/capabilities/{capability_id}", response_model=CapabilityOut)
def capability(capability_id: str):
    item = get_capability_registry().get(capability_id)
    if item is None:
        raise HTTPException(status_code=404, detail="capability not found")
    return item


@app.post("/tasks", response_model=TaskOut, status_code=202)
def submit_task(payload: TaskCreate, db: Session = Depends(get_db)):
    capability = get_capability_registry().get(payload.task_type)
    if capability is None:
        raise HTTPException(status_code=400, detail=f"unknown capability: {payload.task_type}")
    if not capability.enabled:
        raise HTTPException(status_code=409, detail=f"capability disabled: {payload.task_type}")
    if not capability.checkpoint_exists:
        raise HTTPException(status_code=409, detail=f"checkpoint missing for capability: {payload.task_type}")
    return create_task(db, payload)


@app.get("/tasks", response_model=list[TaskOut])
def tasks(limit: int = Query(100, ge=1, le=1000), db: Session = Depends(get_db)):
    return list_tasks(db, limit)


@app.get("/tasks/{task_id}", response_model=TaskOut)
def task(task_id: str, db: Session = Depends(get_db)):
    item = get_task(db, task_id)
    if item is None:
        raise HTTPException(status_code=404, detail="task not found")
    return item


@app.post("/tasks/{task_id}/cancel", response_model=TaskOut)
def cancel(task_id: str, db: Session = Depends(get_db)):
    item = cancel_task(db, task_id)
    if item is None:
        raise HTTPException(status_code=404, detail="task not found")
    return get_task(db, task_id)


@app.get("/tasks/{task_id}/video")
def task_video(task_id: str):
    path = video_path(task_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="video is not available for this task")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/robots/{robot_id}/latest-frame")
def latest_frame(robot_id: str):
    path = live_frame_path(robot_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="no simulation frame is available yet")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/robots/{robot_id}/telemetry")
def robot_telemetry(robot_id: str):
    path = telemetry_path(robot_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="telemetry is not available yet")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"could not read telemetry: {exc}") from exc


@app.get("/robots/{robot_id}/stream.mjpg")
async def robot_stream(robot_id: str, request: Request):
    path = live_frame_path(robot_id)

    async def frames():
        last = None
        while not await request.is_disconnected():
            try:
                if path.exists():
                    data = path.read_bytes()
                    if data and data != last:
                        last = data
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Cache-Control: no-cache\r\n\r\n" + data + b"\r\n"
                        )
                await asyncio.sleep(0.10)
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(0.25)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/robots", response_model=list[RobotOut])
def robots(db: Session = Depends(get_db)):
    return list_robots(db)


@app.get("/metrics", response_model=MetricsOut)
def metrics(db: Session = Depends(get_db)):
    return system_metrics(db)
