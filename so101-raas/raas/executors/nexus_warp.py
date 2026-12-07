"""SO101-Nexus Warp checkpoint inference adapter.

This mirrors examples/eval_warp.py from SO101-Nexus: it restores the saved observation
layout and observation normalization statistics before running actor_mean deterministically.

Important: object_position/target_position injection is intentionally not guessed here.
The upstream WarpPickAndPlace environment currently owns its reset randomization. The API
accepts coordinates so the RaaS contract is future-proof, but this adapter records them as
requested parameters and executes one environment episode using the upstream reset logic.
Once your thesis environment exposes an explicit reset/options setter, add it in `_reset`.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from raas.executors.base import ExecutionResult


class NexusWarpExecutor:
    def __init__(self, settings):
        self.settings = settings
        root = Path(settings.nexus_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"SO101-Nexus root not found: {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        import numpy as np
        import torch
        from so101_nexus import observations_from_feature_names, privileged_state_feature_names
        from examples.ppo_warp import Agent, _make_envs, _resolve_env_cls

        self.torch = torch
        checkpoint = Path(settings.checkpoint).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = root / checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

        if settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("RAAS_DEVICE=cuda but torch.cuda.is_available() is False")
        self.device = torch.device(settings.device if settings.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)

        names = ckpt.get("env_state_names")
        default = privileged_state_feature_names(_resolve_env_cls(settings.env_id).default_config_cls().observations)
        observations = None if not names else observations_from_feature_names(names)

        self.envs = _make_envs(
            settings.env_id,
            1,
            self.device,
            12345,
            control_mode=settings.control_mode,
            episode_length=settings.episode_length,
            observations=observations,
        )
        obs_dim = int(np.prod(self.envs.single_observation_space.shape))
        act_dim = int(np.prod(self.envs.single_action_space.shape))
        self.agent = Agent(obs_dim, act_dim, settings.hidden_dim).to(self.device)
        self.agent.load_state_dict(ckpt["model"])
        self.agent.eval()
        self.mean = ckpt["obs_mean"].to(self.device).float()
        self.var = ckpt["obs_var"].to(self.device).float()
        self.policy_version = f"{checkpoint.name}@step-{ckpt.get('step', 'unknown')}"
        self.checkpoint_path = str(checkpoint)
        self.layout_matches_default = not names or list(names) == list(default)

    def _norm(self, obs):
        return ((obs.to(self.device) - self.mean) / self.torch.sqrt(self.var + 1e-8)).clamp(-10.0, 10.0)

    def _reset(self, parameters: dict):
        # Hook for thesis-specific explicit object/target placement.
        seed = parameters.get("seed", 12345)
        return self.envs.reset(seed=seed)

    def execute(self, task_type: str, parameters: dict) -> ExecutionResult:
        torch = self.torch
        start = time.perf_counter()
        obs, _ = self._reset(parameters)
        ever_success = torch.zeros(1, dtype=torch.bool, device=self.device)
        final_success = torch.zeros(1, dtype=torch.bool, device=self.device)
        episode_return = torch.zeros(1, device=self.device)
        steps = 0

        with torch.no_grad():
            for step in range(self.settings.episode_length):
                action = self.agent.actor_mean(self._norm(obs))
                obs, reward, terminated, truncated, info = self.envs.step(action)
                episode_return += reward.to(self.device)
                final_success = info["success"].to(self.device).bool()
                ever_success |= final_success
                steps = step + 1
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    break

        elapsed = time.perf_counter() - start
        success = bool(ever_success[0].item())
        return ExecutionResult(
            success=success,
            execution_time=elapsed,
            steps=steps,
            episode_return=float(episode_return[0].item()),
            failure_reason=None if success else "policy did not satisfy environment success condition",
            metrics={
                "backend": "nexus_warp",
                "requested_capability": task_type,
                "env_id": self.settings.env_id,
                "final_hold_success": bool(final_success[0].item()),
                "checkpoint": self.checkpoint_path,
                "observation_layout_matches_current_default": self.layout_matches_default,
                "requested_object_position": parameters.get("object_position"),
                "requested_target_position": parameters.get("target_position"),
                "coordinate_injection_enabled": False,
            },
        )

    def close(self) -> None:
        self.envs.close()
