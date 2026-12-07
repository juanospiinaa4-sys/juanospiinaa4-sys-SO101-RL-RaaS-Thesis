"""Deployment perturbation configuration for SO101 RaaS robustness experiments.

All perturbations are opt-in task parameters. Defaults are exactly nominal behavior.
The fixed policy checkpoint is never modified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PerturbationConfig:
    action_delay_steps: int = 0
    action_noise_std: float = 0.0
    command_dropout_prob: float = 0.0
    obs_noise_std: float = 0.0
    perturbation_seed: int | None = None
    experiment_label: str = "baseline"

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any], base_seed: int) -> "PerturbationConfig":
        delay = int(parameters.get("action_delay_steps", 0))
        action_noise = float(parameters.get("action_noise_std", 0.0))
        dropout = float(parameters.get("command_dropout_prob", 0.0))
        obs_noise = float(parameters.get("obs_noise_std", 0.0))
        perturb_seed = int(parameters.get("perturbation_seed", base_seed + 1_000_003))
        label = str(parameters.get("experiment_label", "baseline"))

        if delay < 0 or delay > 64:
            raise ValueError("action_delay_steps must be between 0 and 64")
        if action_noise < 0.0 or action_noise > 2.0:
            raise ValueError("action_noise_std must be between 0 and 2")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("command_dropout_prob must be between 0 and 1")
        if obs_noise < 0.0 or obs_noise > 10.0:
            raise ValueError("obs_noise_std must be between 0 and 10")

        return cls(
            action_delay_steps=delay,
            action_noise_std=action_noise,
            command_dropout_prob=dropout,
            obs_noise_std=obs_noise,
            perturbation_seed=perturb_seed,
            experiment_label=label,
        )

    @property
    def active(self) -> bool:
        return any(
            (
                self.action_delay_steps > 0,
                self.action_noise_std > 0.0,
                self.command_dropout_prob > 0.0,
                self.obs_noise_std > 0.0,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["active"] = self.active
        return result
