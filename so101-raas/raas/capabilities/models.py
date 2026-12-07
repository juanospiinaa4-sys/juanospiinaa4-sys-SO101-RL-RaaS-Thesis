from __future__ import annotations

from pydantic import BaseModel


class Capability(BaseModel):
    id: str
    name: str
    description: str = ""
    training_environment: str
    deployment_environment: str
    algorithm: str
    policy_version: str
    checkpoint: str
    enabled: bool = True
    checkpoint_exists: bool = False
    status: str = "UNAVAILABLE"
    episode_length: int = 512
    video_fps: int = 30
