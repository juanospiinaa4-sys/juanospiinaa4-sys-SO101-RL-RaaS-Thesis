from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAAS_", extra="ignore")

    database_url: str = "sqlite:///./data/raas.db"
    executor: str = "mock"
    nexus_root: Path = Path.home() / "so101-nexus"
    checkpoint: Path = Path("runs/YOUR_RUN/best_agent.pt")
    env_id: str = "WarpPickAndPlace-v1"
    episode_length: int = 512
    control_mode: str = "pd_joint_delta_pos"
    hidden_dim: int = 256
    device: str = "cuda"
    heartbeat_seconds: float = 5.0
    stale_robot_seconds: float = 20.0
    api_url: str = "http://127.0.0.1:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
