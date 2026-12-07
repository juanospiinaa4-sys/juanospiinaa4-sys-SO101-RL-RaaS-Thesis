"""MuJoCo deployment executor for trained SO101-Nexus Warp checkpoints.

The policy-loading logic follows the SO101-Nexus deterministic MuJoCo transfer path:
- load the saved model and observation-normalization statistics;
- restore the checkpoint's pinned observation layout when present;
- create the matching MuJoCo environment;
- run actor_mean deterministically;
- render RGB frames during execution;
- write both a live JPEG frame and an MP4 replay artifact.

This executor is intentionally deployment-only. It never trains or mutates checkpoints.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from collections import deque
from pathlib import Path
from typing import Any

# On native Windows, prefer the normal GLFW/OpenGL path. ppo_warp.py uses setdefault
# for MUJOCO_GL, so setting this first prevents it from forcing Linux-oriented EGL.
os.environ.setdefault("MUJOCO_GL", "glfw")

from raas.artifacts import live_frame_path, video_path, write_telemetry
from raas.capabilities import get_capability_registry
from raas.executors.base import ExecutionResult
from raas.robustness import PerturbationConfig


class NexusMujocoExecutor:
    policy_version = "multi-policy-mujoco-v1"

    def __init__(self, settings):
        self.settings = settings
        root = Path(settings.nexus_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"SO101-Nexus root not found: {root}")
        self.nexus_root = root
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        self.registry = get_capability_registry()

        import numpy as np
        import torch
        import gymnasium as gym
        import so101_nexus.mujoco  # noqa: F401
        from so101_nexus import observations_from_feature_names
        from examples.ppo_warp import Agent, _mujoco_config

        self.np = np
        self.torch = torch
        self.gym = gym
        self.Agent = Agent
        self._mujoco_config = _mujoco_config
        self.observations_from_feature_names = observations_from_feature_names

        if settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("RAAS_DEVICE=cuda but torch.cuda.is_available() is False")
        device_name = settings.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)

    @staticmethod
    def _jsonable(value: Any) -> Any:
        """Convert common NumPy/Torch scalar-ish values to JSON-safe values."""
        try:
            if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
                return value.item()
        except Exception:
            pass
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, (list, tuple)):
            return [NexusMujocoExecutor._jsonable(v) for v in value]
        if isinstance(value, dict):
            return {str(k): NexusMujocoExecutor._jsonable(v) for k, v in value.items()}
        return str(value)

    @staticmethod
    def _position_error_from_info(info: dict[str, Any]) -> float | None:
        # Only return a value when the environment explicitly exposes a distance/error
        # metric. Do not invent a geometric error from undocumented state fields.
        candidates = (
            "position_error",
            "target_distance",
            "distance_to_target",
            "object_target_distance",
            "place_distance",
            "ee_distance",
        )
        for key in candidates:
            if key not in info:
                continue
            try:
                return float(info[key])
            except (TypeError, ValueError):
                continue
        return None

    def _load_policy(self, capability):
        torch = self.torch
        np = self.np
        checkpoint = Path(capability.checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        required = ("model", "obs_mean", "obs_var")
        missing = [key for key in required if key not in ckpt]
        if missing:
            raise KeyError(f"checkpoint {checkpoint.name} is missing keys: {missing}")

        names = ckpt.get("env_state_names")
        observations = None if not names else self.observations_from_feature_names(names)
        kwargs = {
            "control_mode": self.settings.control_mode,
            "render_mode": "rgb_array",
            "max_episode_steps": capability.episode_length,
        }
        if observations is not None:
            kwargs["config"] = self._mujoco_config(capability.deployment_environment, observations)

        env = self.gym.make(capability.deployment_environment, **kwargs)
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        if obs_shape is None or act_shape is None:
            env.close()
            raise ValueError("MuJoCo deployment requires Box observation and action spaces")
        obs_dim = int(np.prod(obs_shape))
        act_dim = int(np.prod(act_shape))
        model_state = ckpt["model"]
        hidden_dim = self.settings.hidden_dim
        first_actor_weight = model_state.get("actor_mean.0.weight")
        if first_actor_weight is not None:
            hidden_dim = int(first_actor_weight.shape[0])
        agent = self.Agent(obs_dim, act_dim, hidden_dim).to(self.device)
        agent.load_state_dict(model_state)
        agent.eval()
        mean = ckpt["obs_mean"].to(self.device).float()
        var = ckpt["obs_var"].to(self.device).float()
        return env, agent, mean, var, ckpt, checkpoint

    def execute(self, task_type: str, parameters: dict) -> ExecutionResult:
        import imageio.v2 as imageio

        capability = self.registry.require(task_type)
        if capability.status != "READY":
            raise RuntimeError(f"capability {task_type!r} is not READY: {capability.status}")

        task_id = str(parameters.get("_task_id") or f"manual-{int(time.time())}")
        robot_id = str(parameters.get("_robot_id") or "SO101-01")
        seed = int(parameters.get("seed", 12345))
        frame_every = max(1, int(parameters.get("frame_every", 1)))
        perturbation = PerturbationConfig.from_parameters(parameters, seed)
        perturb_rng = self.np.random.default_rng(perturbation.perturbation_seed)
        mp4_path = video_path(task_id)
        jpg_path = live_frame_path(robot_id)

        env, agent, mean, var, ckpt, checkpoint = self._load_policy(capability)
        torch = self.torch

        def norm(obs):
            tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            normalized = ((tensor - mean) / torch.sqrt(var + 1e-8)).clamp(-10.0, 10.0)
            # Observation noise is added after normalization, so one sigma has the
            # same interpretation across positions, velocities, poses and offsets.
            if perturbation.obs_noise_std > 0.0:
                noise = perturb_rng.normal(0.0, perturbation.obs_noise_std, size=tuple(normalized.shape))
                normalized = normalized + torch.as_tensor(noise, dtype=torch.float32, device=self.device)
            return normalized.unsqueeze(0)

        start = time.perf_counter()
        episode_return = 0.0
        steps = 0
        ever_success = False
        final_success = False
        final_info: dict[str, Any] = {}
        writer = None

        def publish(status: str, reward: float | None = None) -> None:
            elapsed = time.perf_counter() - start
            progress = min(1.0, steps / max(1, int(capability.episode_length)))
            write_telemetry(robot_id, {
                "robot_id": robot_id,
                "task_id": task_id,
                "capability": task_type,
                "capability_name": capability.name,
                "policy_version": capability.policy_version,
                "deployment_environment": capability.deployment_environment,
                "status": status,
                "step": steps,
                "max_steps": int(capability.episode_length),
                "progress": progress,
                "last_reward": reward,
                "episode_return": episode_return,
                "ever_success": ever_success,
                "final_success": final_success,
                "elapsed_seconds": elapsed,
                "seed": seed,
                "experiment_label": perturbation.experiment_label,
                "perturbation": perturbation.as_dict(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

        try:
            obs, _ = env.reset(seed=seed)
            publish("INITIALIZING")
            first_frame = env.render()
            if first_frame is not None:
                imageio.imwrite(jpg_path, first_frame)
                writer = imageio.get_writer(mp4_path, fps=int(capability.video_fps))
                writer.append_data(first_frame)

            action_low = self.np.asarray(env.action_space.low, dtype=self.np.float32)
            action_high = self.np.asarray(env.action_space.high, dtype=self.np.float32)
            zero_action = self.np.zeros(env.action_space.shape, dtype=self.np.float32)
            delay_queue = deque()
            previous_executed_action = zero_action.copy()

            with torch.no_grad():
                done = False
                while not done and steps < int(capability.episode_length):
                    policy_action = agent.actor_mean(norm(obs)).squeeze(0).cpu().numpy().astype(self.np.float32)

                    # Network/control latency: commands are executed d control steps later.
                    if perturbation.action_delay_steps > 0:
                        delay_queue.append(policy_action.copy())
                        if len(delay_queue) <= perturbation.action_delay_steps:
                            command = zero_action.copy()
                        else:
                            command = delay_queue.popleft()
                    else:
                        command = policy_action.copy()

                    # Missed control update: retain the previously executed command.
                    dropped = False
                    if perturbation.command_dropout_prob > 0.0:
                        dropped = bool(perturb_rng.random() < perturbation.command_dropout_prob)
                        if dropped:
                            command = previous_executed_action.copy()

                    # Actuation/command noise in normalized action units. The SO101
                    # MuJoCo action spaces are [-1, 1] for all six dimensions.
                    if perturbation.action_noise_std > 0.0:
                        command = command + perturb_rng.normal(
                            0.0, perturbation.action_noise_std, size=command.shape
                        ).astype(self.np.float32)

                    action = self.np.clip(command, action_low, action_high).astype(self.np.float32)
                    previous_executed_action = action.copy()
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    episode_return += float(reward)
                    final_info = dict(info or {})
                    final_success = bool(final_info.get("success", False))
                    ever_success = ever_success or final_success
                    done = bool(terminated or truncated)
                    publish("RUNNING", float(reward))

                    frame = env.render()
                    if frame is not None:
                        if writer is None:
                            writer = imageio.get_writer(mp4_path, fps=int(capability.video_fps))
                        writer.append_data(frame)
                        if steps % frame_every == 0:
                            imageio.imwrite(jpg_path, frame)

            elapsed = time.perf_counter() - start
            publish("COMPLETED" if ever_success else "FAILED")
            position_error = self._position_error_from_info(final_info)
            scalar_info = {
                str(k): self._jsonable(v)
                for k, v in final_info.items()
                if isinstance(v, (str, int, float, bool)) or getattr(v, "ndim", 1) == 0
            }
            return ExecutionResult(
                success=ever_success,
                execution_time=elapsed,
                position_error=position_error,
                steps=steps,
                episode_return=episode_return,
                failure_reason=None if ever_success else "policy did not satisfy environment success condition",
                metrics={
                    "backend": "nexus_mujoco",
                    "capability": task_type,
                    "capability_name": capability.name,
                    "training_environment": capability.training_environment,
                    "deployment_environment": capability.deployment_environment,
                    "policy_version": capability.policy_version,
                    "checkpoint": str(checkpoint),
                    "checkpoint_step": self._jsonable(ckpt.get("step")),
                    "checkpoint_saved_success": self._jsonable(ckpt.get("success")),
                    "seed": seed,
                    "experiment_label": perturbation.experiment_label,
                    "perturbation": perturbation.as_dict(),
                    "ever_success": ever_success,
                    "final_success": final_success,
                    "video_path": str(mp4_path.resolve()),
                    "video_url": f"/tasks/{task_id}/video",
                    "live_frame_path": str(jpg_path.resolve()),
                    "final_info": scalar_info,
                },
            )
        finally:
            if writer is not None:
                writer.close()
            env.close()

    def close(self) -> None:
        # Environments are created per job and closed in execute().
        return None
