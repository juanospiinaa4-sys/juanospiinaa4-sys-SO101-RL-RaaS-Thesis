from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from raas.capabilities.models import Capability


class CapabilityRegistry:
    def __init__(self, config_path: Path | None = None):
        project_root = Path(__file__).resolve().parents[2]
        self.config_path = config_path or project_root / "config" / "capabilities.yaml"
        if not self.config_path.exists():
            raise FileNotFoundError(f"Capability registry not found: {self.config_path}")
        self._capabilities = self._load()

    def _load(self) -> dict[str, Capability]:
        payload = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        raw = payload.get("capabilities", {})
        result: dict[str, Capability] = {}
        for capability_id, values in raw.items():
            checkpoint = str(values.get("checkpoint", ""))
            checkpoint_exists = bool(checkpoint) and Path(checkpoint).exists()
            enabled = bool(values.get("enabled", True))
            if not enabled:
                status = "DISABLED"
            elif not checkpoint_exists:
                status = "CHECKPOINT_MISSING"
            else:
                status = "READY"
            result[capability_id] = Capability(
                id=capability_id,
                checkpoint_exists=checkpoint_exists,
                status=status,
                **values,
            )
        return result

    def list(self) -> list[Capability]:
        return list(self._capabilities.values())

    def get(self, capability_id: str) -> Capability | None:
        return self._capabilities.get(capability_id)

    def require(self, capability_id: str) -> Capability:
        capability = self.get(capability_id)
        if capability is None:
            known = ", ".join(self._capabilities) or "none"
            raise KeyError(f"Unknown capability {capability_id!r}. Known capabilities: {known}")
        return capability


@lru_cache
def get_capability_registry() -> CapabilityRegistry:
    return CapabilityRegistry()
