
from __future__ import annotations

import argparse
import csv
import json
import signal
import importlib.util
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


ENV_ID = "WarpPickAndPlace-v1"
DEMO_REPO = "johnsutor/MuJoCoPickAndPlace-v1"
SKILL_NAMES = (
    "approach",
    "grasp",
    "small_lift",
    "pick",
    "transport",
    "place_release",
    "full_task",
)


# V8 Stage-7 milestones are episode-level events. The final success predicate
# remains the untouched parent PickAndPlace success condition.
STAGE7_MILESTONES = (
    "approach",
    "grasp",
    "small_lift",
    "pick",
    "transport",
    "near_target_5cm",
    "lower_2cm",
    "lower_1cm",
    "placed_exact",
    "released_near_target",
    "settled_released",
    "full_success",
)

STAGE7_SEQUENCE = (
    "approach",
    "grasp",
    "small_lift",
    "pick",
    "transport",
    "near_target_5cm",
    "lower_2cm",
    "lower_1cm",
    "released_near_target",
    "settled_released",
    "full_success",
)


@dataclass(frozen=True)
class Stage:
    index: int
    name: str
    threshold: float
    min_steps: int
    max_steps: int


DEFAULT_STAGES = [
    # Stage 1 proved easy in the pilot (~100% by ~2M), so keep it unchanged.
    Stage(1, "approach",      0.90, 1_000_000,  5_000_000),

    # The previous curriculum jumped directly from Approach to
    # "grasped AND lifted 4 cm" and failed for the full 10M cap.
    # Split that motor skill into three progressively harder competencies.
    Stage(2, "grasp",         0.80, 1_000_000, 10_000_000),
    Stage(3, "small_lift",    0.80, 1_000_000,  5_000_000),
    Stage(4, "pick",          0.80, 1_000_000,  8_000_000),

    Stage(5, "transport",     0.70, 2_000_000, 14_000_000),
    Stage(6, "place_release", 0.60, 3_000_000, 17_000_000),

    # Stage 7 is the untouched original PickAndPlace success predicate.
    Stage(7, "full_task",     0.80,10_000_000, 40_000_000),
]


def load_bc_module():
    path = Path.cwd() / "examples" / "bc_ppo_warp.py"
    if not path.exists():
        raise FileNotFoundError(
            "Run this script from the SO101-Nexus repository root; "
            "examples/bc_ppo_warp.py was not found."
        )
    spec = importlib.util.spec_from_file_location("so101_local_bc_ppo", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)

    # Python 3.12 dataclasses inspect sys.modules while the module is being
    # executed. Register the dynamically-loaded trainer before exec_module().
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        # Avoid leaving a half-imported module behind after a failed import.
        sys.modules.pop(spec.name, None)
        raise

    return mod


def finite_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)


def make_curriculum_env_class(base_cls):
    class CurriculumPickAndPlaceEnv(base_cls):
        curriculum_stage = 1

        approach_distance = 0.040
        small_lift_height = 0.015
        pick_lift_height = 0.040
        transport_lift_height = 0.020
        transport_xy_distance = 0.070
        easy_place_xy_distance = 0.050

        def set_curriculum_stage(self, stage: int) -> None:
            if stage not in (1, 2, 3, 4, 5, 6, 7):
                raise ValueError(f"stage must be 1..7, got {stage}")
            self.curriculum_stage = int(stage)

        def _compute_reward_terminated(self, *args, **kwargs):
            reward, full_success, info = super()._compute_reward_terminated(*args, **kwargs)

            tcp_dist = info["tcp_to_obj_dist"]
            grasped = info["is_grasped"] > 0.5
            lift = info["lift_height"]
            target_dist = info["obj_to_target_dist"]
            obj_static = info["is_obj_static"].bool()

            approach = tcp_dist <= self.approach_distance

            # Explicit intermediate competencies. These are episode-level
            # skills: once achieved during an episode, the trainer records
            # that episode as successful for that skill.
            grasp = grasped
            small_lift = grasped & (lift >= self.small_lift_height)
            pick = grasped & (lift >= self.pick_lift_height)

            transport = (
                grasped
                & (lift >= self.transport_lift_height)
                & (target_dist <= self.transport_xy_distance)
            )
            place_release = (
                (target_dist <= self.easy_place_xy_distance)
                & (lift < 0.010)
                & obj_static
                & (~grasped)
            )

            skills = {
                "approach": approach,
                "grasp": grasp,
                "small_lift": small_lift,
                "pick": pick,
                "transport": transport,
                "place_release": place_release,
                "full_task": full_success.bool(),
            }
            stage_name = SKILL_NAMES[self.curriculum_stage - 1]
            stage_success = skills[stage_name]

            info["full_task_success"] = full_success.bool()
            info["skill_approach"] = approach
            info["skill_grasp"] = grasp
            info["skill_small_lift"] = small_lift
            info["skill_pick"] = pick
            info["skill_transport"] = transport
            info["skill_place_release"] = place_release
            info["success"] = stage_success
            return reward, stage_success, info

    CurriculumPickAndPlaceEnv.__name__ = "CurriculumPickAndPlaceEnv"
    return CurriculumPickAndPlaceEnv


def save_checkpoint(
    path: Path,
    agent,
    obs_norm,
    step: int,
    success: float,
    env_state_names,
    stage: Stage,
    checkpoint_kind: str,
    eval_success: float | None = None,
    eval_return: float | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": agent.state_dict(),
            "obs_mean": obs_norm.rms.mean.detach().cpu(),
            "obs_var": obs_norm.rms.var.detach().cpu(),
            "obs_count": float(getattr(obs_norm.rms, "count", 0.0)),
            "step": int(step),
            "success": float(success),
            "env_state_names": env_state_names,
            "curriculum_stage": stage.index,
            "curriculum_stage_name": stage.name,
            "checkpoint_kind": checkpoint_kind,
            "eval_success": eval_success,
            "eval_return": eval_return,
        },
        path,
    )


def save_resume(
    path: Path,
    agent,
    optimizer,
    obs_norm,
    global_step: int,
    stage_idx: int,
    stage_steps: int,
    promotion_streak: int,
    best_eval_success: float,
    best_eval_return: float,
    env_state_names,
):
    torch.save(
        {
            "model": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "obs_mean": obs_norm.rms.mean.detach().cpu(),
            "obs_var": obs_norm.rms.var.detach().cpu(),
            "obs_count": float(getattr(obs_norm.rms, "count", 0.0)),
            "global_step": int(global_step),
            "stage_idx": int(stage_idx),
            "stage_steps": int(stage_steps),
            "promotion_streak": int(promotion_streak),
            "best_eval_success": float(best_eval_success),
            "best_eval_return": float(best_eval_return),
            "env_state_names": env_state_names,
        },
        path,
    )



def write_stage7_diagnostic(
    save_dir: Path,
    *,
    args,
    stop_reason: str,
    global_step: int,
    stage_steps: int,
    stage_hist,
    full_hist,
    skill_hists,
    total_episodes: int,
    milestone_counts: dict[str, int],
    recent_milestone_hists,
    failure_counts: dict[str, int],
    event_counts: dict[str, int],
    eval_history: list[dict],
    success_trace: list[dict],
    best_eval_success: float,
    best_eval_return: float,
    current_lr: float,
    current_entropy: float,
    current_bc: float,
    nonfinite_updates: int,
):
    """Write detailed Stage-7 diagnostics to TXT/JSON/CSV files."""
    save_dir.mkdir(parents=True, exist_ok=True)

    def rate(count: int, denom: int) -> float:
        return float(count / denom) if denom > 0 else 0.0

    recent_episodes = len(stage_hist)
    recent_stage_success = (
        float(np.mean(stage_hist)) if recent_episodes else 0.0
    )
    recent_full_success = (
        float(np.mean(full_hist)) if len(full_hist) else 0.0
    )

    funnel = []
    previous_count = total_episodes
    for i, name in enumerate(STAGE7_SEQUENCE):
        count = int(milestone_counts.get(name, 0))
        overall = rate(count, total_episodes)
        conversion = rate(count, previous_count) if i > 0 else overall
        recent_hist = recent_milestone_hists.get(name)
        recent_rate = (
            float(np.mean(recent_hist))
            if recent_hist is not None and len(recent_hist)
            else 0.0
        )
        funnel.append(
            {
                "milestone": name,
                "count": count,
                "overall_rate": overall,
                "conversion_from_previous": conversion,
                "recent_rate": recent_rate,
            }
        )
        previous_count = count

    # placed_exact is informative but not forced into the ordered failure path
    # because its timing can overlap lower/release depending on target geometry.
    placed_count = int(milestone_counts.get("placed_exact", 0))
    placed_recent_hist = recent_milestone_hists.get("placed_exact")
    placed_recent = (
        float(np.mean(placed_recent_hist))
        if placed_recent_hist is not None and len(placed_recent_hist)
        else 0.0
    )

    # Find the weakest conditional transition with enough support.
    transition_rows = []
    for prev, cur in zip(STAGE7_SEQUENCE[:-1], STAGE7_SEQUENCE[1:]):
        prev_count = int(milestone_counts.get(prev, 0))
        cur_count = int(milestone_counts.get(cur, 0))
        conv = rate(cur_count, prev_count)
        transition_rows.append(
            {
                "from": prev,
                "to": cur,
                "from_count": prev_count,
                "to_count": cur_count,
                "conversion": conv,
            }
        )

    supported = [x for x in transition_rows if x["from_count"] >= 25]
    weakest = min(supported, key=lambda x: x["conversion"]) if supported else None

    failure_total = sum(int(v) for v in failure_counts.values())
    failure_rows = [
        {
            "failure_mode": k,
            "count": int(v),
            "rate": rate(int(v), failure_total),
        }
        for k, v in sorted(
            failure_counts.items(), key=lambda kv: kv[1], reverse=True
        )
    ]

    trace_recent = success_trace[-20:]
    trace_prev = success_trace[-40:-20]
    recent_trace_mean = (
        float(np.mean([x["stage_success"] for x in trace_recent]))
        if trace_recent
        else 0.0
    )
    previous_trace_mean = (
        float(np.mean([x["stage_success"] for x in trace_prev]))
        if trace_prev
        else None
    )
    trace_delta = (
        recent_trace_mean - previous_trace_mean
        if previous_trace_mean is not None
        else None
    )
    peak_trace = (
        max(success_trace, key=lambda x: x["stage_success"])
        if success_trace
        else None
    )

    latest_eval = eval_history[-1] if eval_history else None
    best_eval_entry = (
        max(
            eval_history,
            key=lambda x: (x["success"], x["return"]),
        )
        if eval_history
        else None
    )

    skill_recent = {
        name: (float(np.mean(hist)) if len(hist) else 0.0)
        for name, hist in skill_hists.items()
    }

    if weakest is None:
        diagnosis = "Not enough completed episodes for a reliable bottleneck estimate."
    else:
        labels = {
            ("approach", "grasp"):
                "Primary bottleneck: converting approach into a secure grasp.",
            ("grasp", "small_lift"):
                "Primary bottleneck: maintaining grasp while initiating lift.",
            ("small_lift", "pick"):
                "Primary bottleneck: extending a small lift into a stable 4 cm pick.",
            ("pick", "transport"):
                "Primary bottleneck: carrying the picked object toward the target.",
            ("transport", "near_target_5cm"):
                "Primary bottleneck: final transport precision inside the 5 cm target region.",
            ("near_target_5cm", "lower_2cm"):
                "Primary bottleneck: lowering the object while maintaining a valid grasp near the target.",
            ("lower_2cm", "lower_1cm"):
                "Primary bottleneck: final lowering precision close to placement height.",
            ("lower_1cm", "released_near_target"):
                "Primary bottleneck: releasing the object after a valid low placement approach.",
            ("released_near_target", "settled_released"):
                "Primary bottleneck: obtaining a stable/static object after release.",
            ("settled_released", "full_success"):
                "Primary bottleneck: satisfying the exact original PickAndPlace completion predicate after an apparently good settle.",
        }
        diagnosis = labels.get(
            (weakest["from"], weakest["to"]),
            f"Weakest transition: {weakest['from']} -> {weakest['to']}.",
        )

    payload = {
        "version": "V8",
        "stop_reason": stop_reason,
        "global_step": int(global_step),
        "stage7_steps": int(stage_steps),
        "stage7_steps_millions": float(stage_steps / 1e6),
        "recent_completed_episodes": int(recent_episodes),
        "recent_stage_success": recent_stage_success,
        "recent_full_success": recent_full_success,
        "all_stage7_completed_episodes": int(total_episodes),
        "best_mujoco_eval_success": (
            None if best_eval_success < 0 else float(best_eval_success)
        ),
        "best_mujoco_eval_return": (
            None if not np.isfinite(best_eval_return) else float(best_eval_return)
        ),
        "latest_eval": latest_eval,
        "best_eval_in_history": best_eval_entry,
        "optimizer": {
            "learning_rate": float(current_lr),
            "entropy_coefficient": float(current_entropy),
            "bc_coefficient": float(current_bc),
            "nonfinite_updates": int(nonfinite_updates),
        },
        "stage7_reward_bonuses": {
            "approach": args.stage7_approach_bonus,
            "grasp": args.stage7_grasp_bonus,
            "small_lift": args.stage7_small_lift_bonus,
            "pick": args.stage7_pick_bonus,
            "transport": args.stage7_transport_bonus,
            "near_target_5cm": args.stage7_near5_bonus,
            "lower_2cm": args.stage7_lower2_bonus,
            "lower_1cm": args.stage7_lower1_bonus,
            "placed_exact": args.stage7_placed_bonus,
            "released_near_target": args.stage7_release_bonus,
            "settled_released": args.stage7_settle_bonus,
            "full_success": args.stage7_full_success_bonus,
        },
        "milestone_funnel": funnel,
        "placed_exact": {
            "count": placed_count,
            "overall_rate": rate(placed_count, total_episodes),
            "recent_rate": placed_recent,
        },
        "transition_conversions": transition_rows,
        "weakest_supported_transition": weakest,
        "diagnosis": diagnosis,
        "failure_modes": failure_rows,
        "events": {k: int(v) for k, v in event_counts.items()},
        "recent_component_skill_rates": skill_recent,
        "success_trace_summary": {
            "last_20_updates_mean": recent_trace_mean,
            "previous_20_updates_mean": previous_trace_mean,
            "delta": trace_delta,
            "peak": peak_trace,
        },
        "evaluation_history": eval_history,
    }

    json_path = save_dir / "stage7_diagnostic.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    funnel_path = save_dir / "stage7_milestone_funnel.csv"
    with funnel_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "milestone",
                "count",
                "overall_rate",
                "conversion_from_previous",
                "recent_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(funnel)

    failure_path = save_dir / "stage7_failure_modes.csv"
    with failure_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["failure_mode", "count", "rate"]
        )
        writer.writeheader()
        writer.writerows(failure_rows)

    eval_path = save_dir / "stage7_eval_history.csv"
    with eval_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["kind", "global_step", "stage_steps", "success", "return"]
        )
        writer.writeheader()
        writer.writerows(eval_history)

    trace_path = save_dir / "stage7_success_trace.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["global_step", "stage_steps", "stage_success", "full_success"]
        )
        writer.writeheader()
        writer.writerows(success_trace)

    txt_lines = [
        "SO101 PickAndPlace Curriculum V8 - Stage 7 Diagnostic",
        "=" * 62,
        f"Stop reason: {stop_reason}",
        f"Global step: {global_step:,}",
        f"Stage-7 steps: {stage_steps:,} ({stage_steps/1e6:.2f}M)",
        f"Completed Stage-7 episodes: {total_episodes:,}",
        f"Recent rolling success: {recent_stage_success:.3f}",
        f"Best MuJoCo evaluation: {max(best_eval_success, 0.0):.3f}",
        "",
        "AUTOMATIC DIAGNOSIS",
        "-" * 62,
        diagnosis,
    ]
    if weakest is not None:
        txt_lines.append(
            f"Weakest supported conversion: {weakest['from']} -> "
            f"{weakest['to']} = {weakest['conversion']:.3f} "
            f"({weakest['to_count']}/{weakest['from_count']})"
        )
    txt_lines += [
        "",
        "MILESTONE FUNNEL",
        "-" * 62,
    ]
    for row in funnel:
        txt_lines.append(
            f"{row['milestone']:<24} "
            f"all={row['overall_rate']:.3f} "
            f"recent={row['recent_rate']:.3f} "
            f"conv={row['conversion_from_previous']:.3f} "
            f"count={row['count']}"
        )
    txt_lines += [
        f"{'placed_exact':<24} all={rate(placed_count, total_episodes):.3f} "
        f"recent={placed_recent:.3f} count={placed_count}",
        "",
        "FAILURE MODES",
        "-" * 62,
    ]
    for row in failure_rows:
        txt_lines.append(
            f"{row['failure_mode']:<34} "
            f"{row['rate']:.3f} ({row['count']})"
        )
    txt_lines += [
        "",
        "SPECIAL EVENTS",
        "-" * 62,
    ]
    for k, v in event_counts.items():
        txt_lines.append(f"{k:<34} {int(v)}")
    txt_lines += [
        "",
        "OPTIMIZATION",
        "-" * 62,
        f"LR={current_lr:.8f}",
        f"Entropy coefficient={current_entropy:.6f}",
        f"BC coefficient={current_bc:.6f}",
        f"Non-finite updates={nonfinite_updates}",
        "",
        "FILES",
        "-" * 62,
        "stage7_diagnostic.json",
        "stage7_milestone_funnel.csv",
        "stage7_failure_modes.csv",
        "stage7_eval_history.csv",
        "stage7_success_trace.csv",
    ]
    txt_path = save_dir / "stage7_diagnostic.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    return {
        "txt": txt_path,
        "json": json_path,
        "funnel_csv": funnel_path,
        "failure_csv": failure_path,
        "eval_csv": eval_path,
        "trace_csv": trace_path,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Adaptive curriculum BC+PPO for WarpPickAndPlace-v1"
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=16)
    p.add_argument("--episode-length", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--control-mode", default="pd_joint_delta_pos")

    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--num-minibatches", type=int, default=32)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.03)
    p.add_argument("--ent-coef-final", type=float, default=0.005)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--anneal-timesteps", type=int, default=80_000_000)
    p.add_argument("--lr-min-frac", type=float, default=0.1)
    p.add_argument("--success-bonus", type=float, default=50.0)

    # V7 Stage-7 conservative fine-tuning. These override the global PPO
    # annealing schedule only while training the exact FullTask stage.
    p.add_argument("--stage7-learning-rate", type=float, default=5e-5)
    p.add_argument("--stage7-ent-coef", type=float, default=0.005)
    p.add_argument("--stage7-bc-coef", type=float, default=0.05)

    # V8 Stage-7 progressive full-task milestones. Each is paid once per
    # episode; the original parent reward remains active underneath.
    p.add_argument("--stage7-approach-bonus", type=float, default=1.0)
    p.add_argument("--stage7-grasp-bonus", type=float, default=2.0)
    p.add_argument("--stage7-small-lift-bonus", type=float, default=3.0)
    p.add_argument("--stage7-pick-bonus", type=float, default=4.0)
    p.add_argument("--stage7-transport-bonus", type=float, default=5.0)
    p.add_argument("--stage7-near5-bonus", type=float, default=6.0)
    p.add_argument("--stage7-lower2-bonus", type=float, default=7.0)
    p.add_argument("--stage7-lower1-bonus", type=float, default=8.0)
    p.add_argument("--stage7-placed-bonus", type=float, default=10.0)
    p.add_argument("--stage7-release-bonus", type=float, default=12.0)
    p.add_argument("--stage7-settle-bonus", type=float, default=15.0)
    p.add_argument("--stage7-full-success-bonus", type=float, default=50.0)

    # Progressive Stage-2 grasp milestones. Each bonus is paid once per episode.
    p.add_argument("--grasp-near-35-bonus", type=float, default=2.0)
    p.add_argument("--grasp-near-25-bonus", type=float, default=4.0)
    p.add_argument("--grasp-near-15-bonus", type=float, default=8.0)
    p.add_argument("--grasp-success-bonus", type=float, default=50.0)

    # Progressive Stage-5 transport milestones. Bonuses are paid once per
    # episode and only while the object is still grasped and lifted.
    p.add_argument("--transport-25-bonus", type=float, default=3.0)
    p.add_argument("--transport-50-bonus", type=float, default=6.0)
    p.add_argument("--transport-70-bonus", type=float, default=12.0)
    p.add_argument("--transport-success-bonus", type=float, default=50.0)

    p.add_argument("--demo-repo", default=DEMO_REPO)
    p.add_argument("--bc-pretrain-updates", type=int, default=2000)
    p.add_argument("--bc-pretrain-lr", type=float, default=1e-3)
    p.add_argument("--bc-batch-size", type=int, default=256)
    p.add_argument("--bc-coef", type=float, default=0.1)

    p.add_argument("--promotion-check-freq", type=int, default=25)
    p.add_argument("--promotion-windows", type=int, default=3)
    p.add_argument("--promotion-history", type=int, default=400)
    p.add_argument("--min-promotion-episodes", type=int, default=200)

    p.add_argument("--eval-freq", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--checkpoint-freq", type=int, default=50)

    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-checkpoint",
        default=None,
        help=(
            "Initialize policy + observation normalizer from a best_stage_N.pt "
            "checkpoint and use a fresh optimizer. Useful for redesigning the "
            "next curriculum stage without retraining solved stages."
        ),
    )
    p.add_argument(
        "--start-stage",
        type=int,
        default=None,
        help="Stage number to start when using --init-checkpoint (e.g. 5).",
    )
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-track", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both.")
    if args.start_stage is not None and args.init_checkpoint is None:
        raise ValueError("--start-stage requires --init-checkpoint.")
    print(
        "[CURRICULUM V8] Progressive Stage-7 FullTask + Automatic Diagnostic",
        flush=True,
    )
    bc = load_bc_module()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    batch_size = args.num_envs * args.num_steps
    if batch_size % args.num_minibatches != 0:
        raise ValueError("batch_size must be divisible by num_minibatches")
    minibatch_size = batch_size // args.num_minibatches

    if args.smoke:
        stages = [
            Stage(i, name, 0.0, batch_size, batch_size)
            for i, name in enumerate(SKILL_NAMES, 1)
        ]
        args.promotion_check_freq = 1
        args.promotion_windows = 1
        args.min_promotion_episodes = 0
        args.eval_freq = 1
        args.eval_episodes = 1
        args.bc_pretrain_updates = min(args.bc_pretrain_updates, 20)
        print("[SMOKE] seven PPO updates total, one per stage", flush=True)
    else:
        stages = DEFAULT_STAGES

    global_cap = sum(s.max_steps for s in stages)
    max_updates = math.ceil(global_cap / batch_size)
    anneal_updates = max(1, args.anneal_timesteps // batch_size)

    bc.seed_everything(args.seed, deterministic=True)
    dev = torch.device(args.device)
    np_rng = np.random.default_rng(args.seed)
    policy_rng = torch.Generator(device=dev).manual_seed(args.seed + 1)
    stagger_rng = torch.Generator(device=dev).manual_seed(args.seed + 2)
    demo_rng = torch.Generator(device=dev).manual_seed(args.seed + 3)

    run_name = args.run_name or (
        f"{ENV_ID}__curriculum_v8_stage7_progressive__{args.seed}__{int(time.time())}"
    )
    save_dir = Path("runs") / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if not args.no_track:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(save_dir))

    train_observations = bc.demo_observations(args.demo_repo)
    base_cls = bc._resolve_env_cls(ENV_ID)
    curriculum_cls = make_curriculum_env_class(base_cls)
    env_cls = bc._fixed_horizon(curriculum_cls)

    config = env_cls.default_config_cls(observations=train_observations)
    envs = env_cls(
        num_envs=args.num_envs,
        config=config,
        control_mode=args.control_mode,
        device=str(dev),
        max_episode_steps=args.episode_length,
        seed=args.seed,
    )

    from so101_nexus import privileged_state_feature_names
    names = privileged_state_feature_names(envs.unwrapped.config.observations)

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))

    agent = bc.Agent(obs_dim, act_dim, args.hidden_dim).to(dev)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    obs_norm = bc.ObsNormalizer(obs_dim, dev, enabled=True)
    rew_scaler = bc.RewardScaler(args.num_envs, dev, args.gamma, enabled=True)

    demo_obs, demo_act = bc.load_demo_transitions(
        args.demo_repo,
        dev,
        observations=envs.unwrapped.config.observations,
        control_dt=envs.unwrapped.control_dt,
    )
    obs_norm(demo_obs, update=True)

    global_step = 0
    stage_idx = 0
    stage_steps = 0
    promotion_streak = 0
    best_eval_success = -1.0
    best_eval_return = -float("inf")
    eval_history = []
    resumed = False

    initialized_from_stage = False
    init_source_stage = None

    if args.resume:
        state = torch.load(args.resume, map_location=dev, weights_only=False)
        agent.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        obs_norm.rms.mean = state["obs_mean"].to(dev).double()
        obs_norm.rms.var = state["obs_var"].to(dev).double()
        if hasattr(obs_norm.rms, "count") and "obs_count" in state:
            obs_norm.rms.count = state["obs_count"]
        global_step = int(state["global_step"])
        stage_idx = int(state["stage_idx"])
        stage_steps = int(state["stage_steps"])
        promotion_streak = int(state.get("promotion_streak", 0))
        best_eval_success = float(state.get("best_eval_success", -1.0))
        best_eval_return = float(state.get("best_eval_return", -float("inf")))
        resumed = True
        print(
            f"[resume] global_step={global_step:,} stage={stage_idx + 1} "
            f"stage_steps={stage_steps:,}",
            flush=True,
        )

    elif args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location=dev, weights_only=False)
        if "model" not in state:
            raise ValueError("--init-checkpoint must contain a 'model' state_dict")
        agent.load_state_dict(state["model"])
        obs_norm.rms.mean = state["obs_mean"].to(dev).double()
        obs_norm.rms.var = state["obs_var"].to(dev).double()
        if hasattr(obs_norm.rms, "count") and "obs_count" in state:
            obs_norm.rms.count = state["obs_count"]

        init_source_stage = int(state.get("curriculum_stage", 0))
        start_stage = args.start_stage
        if start_stage is None:
            start_stage = min(init_source_stage + 1, len(stages))
        if not 1 <= start_stage <= len(stages):
            raise ValueError(f"--start-stage must be 1..{len(stages)}")

        global_step = int(state.get("step", 0))
        stage_idx = start_stage - 1
        stage_steps = 0
        promotion_streak = 0
        # Keep the source score only as legacy metadata. V7 will re-evaluate
        # the imported policy using the SAME 100-episode protocol used during
        # fine-tuning before establishing the new run's best-eval baseline.
        src_eval_success = state.get("eval_success", None)
        src_eval_return = state.get("eval_return", None)
        legacy_eval_success = (
            float(src_eval_success) if src_eval_success is not None else None
        )
        legacy_eval_return = (
            float(src_eval_return) if src_eval_return is not None else None
        )
        best_eval_success = -1.0
        best_eval_return = -float("inf")
        initialized_from_stage = True
        legacy_text = (
            "n/a" if legacy_eval_success is None else f"{legacy_eval_success:.3f}"
        )
        print(
            f"[init-stage] loaded {args.init_checkpoint}; source_stage={init_source_stage} "
            f"-> start_stage={start_stage}; global_step={global_step:,}; "
            f"optimizer=fresh; legacy_source_eval={legacy_text}",
            flush=True,
        )

    # When starting directly from a later checkpoint, global_step may already
    # be large. Recompute the update ceiling so the selected stage still gets
    # its full configured step budget instead of being truncated by the
    # curriculum-wide cap that was calculated for a from-scratch run.
    if resumed or initialized_from_stage:
        remaining_budget = sum(s.max_steps for s in stages[stage_idx:])
        max_updates = math.ceil((global_step + remaining_budget) / batch_size)

    if not resumed and not initialized_from_stage and args.bc_pretrain_updates > 0:
        print(
            f"[demos] BC pretraining once: {args.bc_pretrain_updates} updates",
            flush=True,
        )
        bc_optim = torch.optim.Adam(
            agent.actor_mean.parameters(), lr=args.bc_pretrain_lr
        )
        for u in range(args.bc_pretrain_updates):
            idx = torch.randint(
                0,
                demo_obs.shape[0],
                (args.bc_batch_size,),
                device=dev,
                generator=demo_rng,
            )
            pred = agent.actor_mean(obs_norm(demo_obs[idx], update=False))
            loss = F.mse_loss(pred, demo_act[idx])
            bc_optim.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(
                    agent.actor_mean.parameters(), args.max_grad_norm
                )
                bc_optim.step()
            if writer is not None and (u + 1) % 100 == 0:
                writer.add_scalar("pretrain/bc_loss", loss.item(), u + 1)

    current_stage = stages[stage_idx]
    envs.unwrapped.set_curriculum_stage(current_stage.index)

    if initialized_from_stage:
        # Always preserve the exact imported policy before any PPO update.
        save_checkpoint(
            save_dir / "stage7_v8_source_agent.pt",
            agent,
            obs_norm,
            global_step,
            float(state.get("success", 0.0)),
            names,
            current_stage,
            "stage7_v8_source",
            legacy_eval_success if "legacy_eval_success" in locals() else None,
            legacy_eval_return if "legacy_eval_return" in locals() else None,
        )

        # Establish an apples-to-apples MuJoCo baseline using the SAME number
        # of episodes as all subsequent V7 evaluations.
        if current_stage.index == 7 and not args.smoke:
            print(
                f"[baseline-reeval] evaluating imported policy for "
                f"{args.eval_episodes} MuJoCo episodes before PPO updates...",
                flush=True,
            )
            ev0, _ = bc.evaluate_mujoco(
                agent,
                obs_norm,
                dev,
                env_id=ENV_ID,
                control_mode=args.control_mode,
                episode_length=args.episode_length,
                eval_episodes=args.eval_episodes,
                seed=args.seed,
                capture_video=False,
                observations=train_observations,
            )
            best_eval_success = float(ev0["eval/success_rate"])
            best_eval_return = float(ev0["eval/return"])
            eval_history.append(
                {
                    "kind": "baseline",
                    "global_step": int(global_step),
                    "stage_steps": 0,
                    "success": best_eval_success,
                    "return": best_eval_return,
                }
            )

            if writer is not None:
                writer.add_scalar(
                    "eval_baseline_100ep/success_rate",
                    best_eval_success,
                    global_step,
                )
                writer.add_scalar(
                    "eval_baseline_100ep/return",
                    best_eval_return,
                    global_step,
                )

            save_checkpoint(
                save_dir / "baseline_100ep_agent.pt",
                agent,
                obs_norm,
                global_step,
                float(state.get("success", 0.0)),
                names,
                current_stage,
                "baseline_100ep",
                best_eval_success,
                best_eval_return,
            )
            save_checkpoint(
                save_dir / "best_eval_agent.pt",
                agent,
                obs_norm,
                global_step,
                float(state.get("success", 0.0)),
                names,
                current_stage,
                "best_eval_baseline_100ep",
                best_eval_success,
                best_eval_return,
            )
            print(
                f"[baseline-reeval] 100-episode MuJoCo baseline: "
                f"success={best_eval_success:.3f} "
                f"return={best_eval_return:.3f}",
                flush=True,
            )
        else:
            # Smoke/init fallback.
            best_eval_success = -1.0
            best_eval_return = -float("inf")

    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=dev)
    act_buf = torch.zeros((args.num_steps, args.num_envs, act_dim), device=dev)
    logp_buf = torch.zeros((args.num_steps, args.num_envs), device=dev)
    rew_buf = torch.zeros((args.num_steps, args.num_envs), device=dev)
    done_buf = torch.zeros((args.num_steps, args.num_envs), device=dev)
    val_buf = torch.zeros((args.num_steps, args.num_envs), device=dev)

    ep_ret = torch.zeros(args.num_envs, device=dev)
    ep_len = torch.zeros(args.num_envs, device=dev)
    ep_stage_success = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    ep_full_success = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    bonus_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    grasp_m35_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    grasp_m25_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    grasp_m15_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    grasp_success_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)

    # Stage-5 progressive transport state. Start distance is captured on the
    # first transport step of each episode. Milestones are one-shot.
    transport_start_dist = torch.full(
        (args.num_envs,), float("nan"), dtype=torch.float32, device=dev
    )
    transport_m25_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    transport_m50_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    transport_m70_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    transport_success_fired = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)

    # V8 Stage-7 per-episode milestone flags used for both one-shot reward
    # bonuses and detailed failure diagnostics.
    stage7_flags = {
        name: torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
        for name in STAGE7_MILESTONES
    }
    stage7_drop_after_pick = torch.zeros(
        args.num_envs, dtype=torch.bool, device=dev
    )
    stage7_drop_after_transport = torch.zeros(
        args.num_envs, dtype=torch.bool, device=dev
    )

    stage7_total_episodes = 0
    stage7_milestone_counts = {name: 0 for name in STAGE7_MILESTONES}
    stage7_recent_milestones = {
        name: deque(maxlen=args.promotion_history) for name in STAGE7_MILESTONES
    }
    stage7_failure_counts = {
        "no_approach": 0,
        "approach_no_grasp": 0,
        "grasp_no_small_lift": 0,
        "small_lift_no_pick": 0,
        "pick_no_transport": 0,
        "transport_no_near5": 0,
        "near5_no_lower2": 0,
        "lower2_no_lower1": 0,
        "lower1_no_release": 0,
        "release_no_settle": 0,
        "settle_no_full": 0,
        "full_success": 0,
    }
    stage7_event_counts = {
        "drop_after_pick_before_transport": 0,
        "drop_after_transport_before_valid_release": 0,
    }
    stage7_success_trace = []

    ep_skills = {
        name: torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
        for name in SKILL_NAMES
    }

    ret_hist = deque(maxlen=args.promotion_history)
    len_hist = deque(maxlen=args.promotion_history)
    stage_hist = deque(maxlen=args.promotion_history)
    full_hist = deque(maxlen=args.promotion_history)
    skill_hists = {
        name: deque(maxlen=args.promotion_history)
        for name in SKILL_NAMES
    }

    def clear_histories():
        ret_hist.clear()
        len_hist.clear()
        stage_hist.clear()
        full_hist.clear()
        for h in skill_hists.values():
            h.clear()
        ep_ret.zero_()
        ep_len.zero_()
        ep_stage_success.zero_()
        ep_full_success.zero_()
        bonus_fired.zero_()
        grasp_m35_fired.zero_()
        grasp_m25_fired.zero_()
        grasp_m15_fired.zero_()
        grasp_success_fired.zero_()
        transport_start_dist.fill_(float("nan"))
        transport_m25_fired.zero_()
        transport_m50_fired.zero_()
        transport_m70_fired.zero_()
        transport_success_fired.zero_()
        for x in stage7_flags.values():
            x.zero_()
        stage7_drop_after_pick.zero_()
        stage7_drop_after_transport.zero_()
        for x in ep_skills.values():
            x.zero_()

    def reset_phase(seed_offset: int):
        obs_raw, _ = envs.reset(seed=args.seed + seed_offset)
        envs._elapsed = torch.randint(
            0,
            args.episode_length,
            (args.num_envs,),
            generator=stagger_rng,
            device=dev,
        )
        obs = obs_norm(obs_raw.to(dev), update=True)
        done = torch.zeros(args.num_envs, device=dev)
        return obs, done

    next_obs, next_done = reset_phase(stage_idx * 100_000)

    if initialized_from_stage:
        save_resume(
            save_dir / "resume_state.pt",
            agent,
            optimizer,
            obs_norm,
            global_step,
            stage_idx,
            stage_steps,
            promotion_streak,
            best_eval_success,
            best_eval_return,
            names,
        )
        if init_source_stage is not None and init_source_stage > 0:
            save_resume(
                save_dir / f"resume_after_stage_{init_source_stage}.pt",
                agent,
                optimizer,
                obs_norm,
                global_step,
                stage_idx,
                stage_steps,
                promotion_streak,
                best_eval_success,
                best_eval_return,
                names,
            )
        save_resume(
            save_dir / f"stage_{current_stage.index}_start_resume.pt",
            agent,
            optimizer,
            obs_norm,
            global_step,
            stage_idx,
            stage_steps,
            promotion_streak,
            best_eval_success,
            best_eval_return,
            names,
        )
        print(
            f"[checkpoint] saved full start-state for stage {current_stage.index}",
            flush=True,
        )

    start_time = time.time()

    # A single Ctrl+C requests a graceful stop. The current PPO update finishes,
    # then checkpoints + diagnostic files are written before exit.
    stop_requested = {"value": False}
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def _request_graceful_stop(signum, frame):
        if not stop_requested["value"]:
            stop_requested["value"] = True
            print(
                "\n[CTRL+C] graceful stop requested. Finishing the current "
                "PPO update, then saving checkpoints and Stage-7 diagnostics...",
                flush=True,
            )
        else:
            print(
                "\n[CTRL+C] stop is already pending; please wait for the "
                "diagnostic/checkpoint write to finish.",
                flush=True,
            )

    signal.signal(signal.SIGINT, _request_graceful_stop)

    pg_loss = v_loss = entropy_loss = bc_loss = torch.tensor(0.0, device=dev)
    approx_kl = torch.tensor(0.0, device=dev)
    clipfracs = []
    nonfinite_updates = 0
    stop_reason = "global_cap"

    print(
        f"[stage {current_stage.index}] {current_stage.name}: "
        f"promote>={current_stage.threshold:.0%}, "
        f"min={current_stage.min_steps/1e6:.1f}M, "
        f"cap={current_stage.max_steps/1e6:.1f}M",
        flush=True,
    )
    if current_stage.index == 7:
        print(
            f"[stage7-v8] lr={args.stage7_learning_rate:.2e} "
            f"entropy={args.stage7_ent_coef:.4f} "
            f"bc={args.stage7_bc_coef:.3f} "
            f"mujoco_eval_episodes={args.eval_episodes}",
            flush=True,
        )
        print(
            "[stage7-reward] progressive one-shot bonuses: "
            f"approach={args.stage7_approach_bonus:g}, "
            f"grasp={args.stage7_grasp_bonus:g}, "
            f"small_lift={args.stage7_small_lift_bonus:g}, "
            f"pick={args.stage7_pick_bonus:g}, "
            f"transport={args.stage7_transport_bonus:g}, "
            f"near5={args.stage7_near5_bonus:g}, "
            f"lower2={args.stage7_lower2_bonus:g}, "
            f"lower1={args.stage7_lower1_bonus:g}, "
            f"placed={args.stage7_placed_bonus:g}, "
            f"release={args.stage7_release_bonus:g}, "
            f"settle={args.stage7_settle_bonus:g}, "
            f"full={args.stage7_full_success_bonus:g}",
            flush=True,
        )

    start_update = global_step // batch_size + 1

    for update in range(start_update, max_updates + 1):
        anneal_eff_update = min(update, anneal_updates)
        frac = max(
            args.lr_min_frac,
            1.0 - (anneal_eff_update - 1.0) / anneal_updates,
        )
        if current_stage.index == 7:
            # Stage 7 is precision fine-tuning, not skill discovery. Use a fixed
            # conservative learning rate and low exploration instead of the
            # global curriculum annealing schedule.
            optimizer.param_groups[0]["lr"] = args.stage7_learning_rate
            ent_now = args.stage7_ent_coef
            bc_coef_now = args.stage7_bc_coef
        else:
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate
            ent_now = args.ent_coef + (args.ent_coef_final - args.ent_coef) * (
                (anneal_eff_update - 1.0) / anneal_updates
            )
            bc_coef_now = args.bc_coef

        for step in range(args.num_steps):
            global_step += args.num_envs
            stage_steps += args.num_envs

            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(
                    next_obs, generator=policy_rng
                )
            act_buf[step] = action
            logp_buf[step] = logprob
            val_buf[step] = value

            next_obs_raw, reward, terminated, truncated, info = envs.step(action)
            next_obs_raw = finite_tensor(next_obs_raw.to(dev))
            reward = finite_tensor(reward.to(dev))
            done = (terminated.to(dev) | truncated.to(dev)).float()

            stage_succ = info["success"].to(dev).bool()
            full_succ = info["full_task_success"].to(dev).bool()

            if current_stage.name == "grasp":
                tcp_dist = info["tcp_to_obj_dist"].to(dev)
                grasp_now = info["is_grasped"].to(dev) > 0.5

                hit35 = (tcp_dist <= 0.035) & ~grasp_m35_fired
                hit25 = (tcp_dist <= 0.025) & ~grasp_m25_fired
                hit15 = (tcp_dist <= 0.015) & ~grasp_m15_fired
                hit_grasp = grasp_now & ~grasp_success_fired

                grasp_m35_fired |= (tcp_dist <= 0.035)
                grasp_m25_fired |= (tcp_dist <= 0.025)
                grasp_m15_fired |= (tcp_dist <= 0.015)
                grasp_success_fired |= grasp_now

                progressive_bonus = (
                    args.grasp_near_35_bonus * hit35.float()
                    + args.grasp_near_25_bonus * hit25.float()
                    + args.grasp_near_15_bonus * hit15.float()
                    + args.grasp_success_bonus * hit_grasp.float()
                )
                shaped = reward + progressive_bonus

            elif current_stage.name == "transport":
                target_dist = info["obj_to_target_dist"].to(dev).float()
                grasp_now = info["is_grasped"].to(dev) > 0.5
                lift_now = info["lift_height"].to(dev).float()
                valid_carry = grasp_now & (lift_now >= 0.020)

                unset = torch.isnan(transport_start_dist)
                transport_start_dist[unset] = target_dist[unset].clamp_min(0.071)
                denom = transport_start_dist.clamp_min(0.071)
                progress = (1.0 - target_dist / denom).clamp(0.0, 1.0)

                hit25 = valid_carry & (progress >= 0.25) & ~transport_m25_fired
                hit50 = valid_carry & (progress >= 0.50) & ~transport_m50_fired
                hit70 = valid_carry & (progress >= 0.70) & ~transport_m70_fired
                hit_transport = stage_succ & ~transport_success_fired

                transport_m25_fired |= valid_carry & (progress >= 0.25)
                transport_m50_fired |= valid_carry & (progress >= 0.50)
                transport_m70_fired |= valid_carry & (progress >= 0.70)
                transport_success_fired |= stage_succ

                progressive_bonus = (
                    args.transport_25_bonus * hit25.float()
                    + args.transport_50_bonus * hit50.float()
                    + args.transport_70_bonus * hit70.float()
                    + args.transport_success_bonus * hit_transport.float()
                )
                shaped = reward + progressive_bonus

            elif current_stage.name == "full_task":
                tcp_dist = info["tcp_to_obj_dist"].to(dev).float()
                grasp_now = info["is_grasped"].to(dev) > 0.5
                lift_now = info["lift_height"].to(dev).float()
                target_dist = info["obj_to_target_dist"].to(dev).float()
                obj_static_now = info["is_obj_static"].to(dev).bool()
                placed_exact_now = info["is_obj_placed"].to(dev).bool()

                approach_now = tcp_dist <= 0.040
                small_lift_now = grasp_now & (lift_now >= 0.015)
                pick_now = grasp_now & (lift_now >= 0.040)
                transport_now = (
                    grasp_now
                    & (lift_now >= 0.020)
                    & (target_dist <= 0.070)
                )

                # Later bonuses are protected by a previously achieved carry,
                # so the agent cannot earn placement/release rewards by merely
                # pushing the object across the table.
                had_transport = stage7_flags["transport"] | transport_now
                near5_now = (
                    had_transport & grasp_now & (target_dist <= 0.050)
                )
                lower2_now = (
                    had_transport
                    & grasp_now
                    & (target_dist <= 0.050)
                    & (lift_now <= 0.020)
                )
                had_lower2 = stage7_flags["lower_2cm"] | lower2_now
                lower1_now = (
                    had_lower2
                    & grasp_now
                    & (target_dist <= 0.050)
                    & (lift_now <= 0.010)
                )
                had_lower1 = stage7_flags["lower_1cm"] | lower1_now
                placed_reward_now = had_transport & placed_exact_now
                release_now = (
                    had_lower1
                    & (~grasp_now)
                    & (target_dist <= 0.050)
                    & (lift_now <= 0.015)
                )
                had_release = (
                    stage7_flags["released_near_target"] | release_now
                )
                settled_now = (
                    had_release
                    & (~grasp_now)
                    & (target_dist <= 0.050)
                    & obj_static_now
                )

                milestone_now = {
                    "approach": approach_now,
                    "grasp": grasp_now,
                    "small_lift": small_lift_now,
                    "pick": pick_now,
                    "transport": transport_now,
                    "near_target_5cm": near5_now,
                    "lower_2cm": lower2_now,
                    "lower_1cm": lower1_now,
                    "placed_exact": placed_reward_now,
                    "released_near_target": release_now,
                    "settled_released": settled_now,
                    "full_success": full_succ,
                }
                milestone_bonus = {
                    "approach": args.stage7_approach_bonus,
                    "grasp": args.stage7_grasp_bonus,
                    "small_lift": args.stage7_small_lift_bonus,
                    "pick": args.stage7_pick_bonus,
                    "transport": args.stage7_transport_bonus,
                    "near_target_5cm": args.stage7_near5_bonus,
                    "lower_2cm": args.stage7_lower2_bonus,
                    "lower_1cm": args.stage7_lower1_bonus,
                    "placed_exact": args.stage7_placed_bonus,
                    "released_near_target": args.stage7_release_bonus,
                    "settled_released": args.stage7_settle_bonus,
                    "full_success": args.stage7_full_success_bonus,
                }

                progressive_bonus = torch.zeros_like(reward)
                for milestone in STAGE7_MILESTONES:
                    hit = (
                        milestone_now[milestone]
                        & ~stage7_flags[milestone]
                    )
                    progressive_bonus += (
                        milestone_bonus[milestone] * hit.float()
                    )
                    stage7_flags[milestone] |= milestone_now[milestone]

                # Diagnose accidental loss of the object after a successful
                # pick/carry, before a valid release near the target.
                stage7_drop_after_pick |= (
                    stage7_flags["pick"]
                    & ~stage7_flags["transport"]
                    & (~grasp_now)
                    & (lift_now > 0.010)
                )
                stage7_drop_after_transport |= (
                    stage7_flags["transport"]
                    & ~stage7_flags["released_near_target"]
                    & (~grasp_now)
                    & ((target_dist > 0.050) | (lift_now > 0.015))
                )

                # Do NOT add the generic +success bonus here; full_success has
                # its own +50 V8 milestone, avoiding a double terminal bonus.
                shaped = reward + progressive_bonus

            else:
                first_stage_success = stage_succ & ~bonus_fired
                bonus_fired |= stage_succ
                shaped = reward + args.success_bonus * first_stage_success.float()

            rew_buf[step] = rew_scaler(shaped, done)

            ep_ret += reward
            ep_len += 1
            ep_stage_success |= stage_succ
            ep_full_success |= full_succ
            for name in SKILL_NAMES:
                key = "full_task_success" if name == "full_task" else f"skill_{name}"
                ep_skills[name] |= info[key].to(dev).bool()

            done_mask = done.bool()
            if bool(done_mask.any()):
                idx = done_mask.nonzero(as_tuple=True)[0]
                for j in idx.tolist():
                    ret_hist.append(float(ep_ret[j].item()))
                    len_hist.append(float(ep_len[j].item()))
                    stage_hist.append(float(ep_stage_success[j].item()))
                    full_hist.append(float(ep_full_success[j].item()))
                    for name in SKILL_NAMES:
                        skill_hists[name].append(float(ep_skills[name][j].item()))

                    if current_stage.name == "full_task":
                        stage7_total_episodes += 1
                        flags_j = {
                            name: bool(stage7_flags[name][j].item())
                            for name in STAGE7_MILESTONES
                        }
                        for name, achieved in flags_j.items():
                            if achieved:
                                stage7_milestone_counts[name] += 1
                            stage7_recent_milestones[name].append(
                                1.0 if achieved else 0.0
                            )

                        if bool(stage7_drop_after_pick[j].item()):
                            stage7_event_counts[
                                "drop_after_pick_before_transport"
                            ] += 1
                        if bool(stage7_drop_after_transport[j].item()):
                            stage7_event_counts[
                                "drop_after_transport_before_valid_release"
                            ] += 1

                        # Classify each episode by its deepest sequential
                        # milestone. This produces a clear failure funnel.
                        if flags_j["full_success"]:
                            failure_key = "full_success"
                        elif flags_j["settled_released"]:
                            failure_key = "settle_no_full"
                        elif flags_j["released_near_target"]:
                            failure_key = "release_no_settle"
                        elif flags_j["lower_1cm"]:
                            failure_key = "lower1_no_release"
                        elif flags_j["lower_2cm"]:
                            failure_key = "lower2_no_lower1"
                        elif flags_j["near_target_5cm"]:
                            failure_key = "near5_no_lower2"
                        elif flags_j["transport"]:
                            failure_key = "transport_no_near5"
                        elif flags_j["pick"]:
                            failure_key = "pick_no_transport"
                        elif flags_j["small_lift"]:
                            failure_key = "small_lift_no_pick"
                        elif flags_j["grasp"]:
                            failure_key = "grasp_no_small_lift"
                        elif flags_j["approach"]:
                            failure_key = "approach_no_grasp"
                        else:
                            failure_key = "no_approach"
                        stage7_failure_counts[failure_key] += 1

                ep_ret[idx] = 0.0
                ep_len[idx] = 0.0
                ep_stage_success[idx] = False
                ep_full_success[idx] = False
                bonus_fired[idx] = False
                grasp_m35_fired[idx] = False
                grasp_m25_fired[idx] = False
                grasp_m15_fired[idx] = False
                grasp_success_fired[idx] = False
                transport_start_dist[idx] = float("nan")
                transport_m25_fired[idx] = False
                transport_m50_fired[idx] = False
                transport_m70_fired[idx] = False
                transport_success_fired[idx] = False
                for x in stage7_flags.values():
                    x[idx] = False
                stage7_drop_after_pick[idx] = False
                stage7_drop_after_transport[idx] = False
                for x in ep_skills.values():
                    x[idx] = False

            next_obs = obs_norm(next_obs_raw, update=True)
            next_done = done

        with torch.no_grad():
            next_value = agent.get_value(next_obs).squeeze(-1)
            advantages = torch.zeros_like(rew_buf)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * nextvalues * nextnonterminal - val_buf[t]
                advantages[t] = lastgaelam = (
                    delta
                    + args.gamma * args.gae_lambda
                    * nextnonterminal * lastgaelam
                )
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_logp = logp_buf.reshape(-1)
        b_act = act_buf.reshape(-1, act_dim)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)
        b_inds = np.arange(batch_size)
        clipfracs = []

        for _epoch in range(args.update_epochs):
            np_rng.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb = b_inds[start:start + minibatch_size]
                _, newlogp, entropy, newval = agent.get_action_and_value(
                    b_obs[mb], b_act[mb]
                )
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(
                        ((ratio - 1.0).abs() > args.clip_coef)
                        .float().mean().item()
                    )

                mb_adv = b_adv[mb]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_unclipped = (newval - b_ret[mb]) ** 2
                v_clipped = b_val[mb] + torch.clamp(
                    newval - b_val[mb],
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_now * entropy_loss + args.vf_coef * v_loss

                d_idx = torch.randint(
                    0,
                    demo_obs.shape[0],
                    (args.bc_batch_size,),
                    device=dev,
                    generator=demo_rng,
                )
                d_pred = agent.actor_mean(obs_norm(demo_obs[d_idx], update=False))
                bc_loss = F.mse_loss(d_pred, demo_act[d_idx])
                loss = loss + bc_coef_now * bc_loss

                optimizer.zero_grad(set_to_none=True)
                if torch.isfinite(loss):
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                else:
                    nonfinite_updates += 1

        stage_success = float(np.mean(stage_hist)) if stage_hist else 0.0
        full_success = float(np.mean(full_hist)) if full_hist else 0.0
        mean_ret = float(np.mean(ret_hist)) if ret_hist else 0.0
        mean_len = float(np.mean(len_hist)) if len_hist else 0.0
        skill_rates = {
            name: float(np.mean(hist)) if hist else 0.0
            for name, hist in skill_hists.items()
        }
        sps = int(global_step / max(time.time() - start_time, 1e-6))

        if current_stage.name == "full_task":
            stage7_success_trace.append(
                {
                    "global_step": int(global_step),
                    "stage_steps": int(stage_steps),
                    "stage_success": float(stage_success),
                    "full_success": float(full_success),
                }
            )

        if writer is not None:
            writer.add_scalar("curriculum/stage", current_stage.index, global_step)
            writer.add_scalar("curriculum/stage_steps", stage_steps, global_step)
            writer.add_scalar("curriculum/stage_success", stage_success, global_step)
            writer.add_scalar("curriculum/full_task_success", full_success, global_step)

            if current_stage.name == "grasp":
                writer.add_scalar(
                    "grasp_curriculum/reached_35mm_frac",
                    grasp_m35_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "grasp_curriculum/reached_25mm_frac",
                    grasp_m25_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "grasp_curriculum/reached_15mm_frac",
                    grasp_m15_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "grasp_curriculum/grasped_frac",
                    grasp_success_fired.float().mean().item(),
                    global_step,
                )

            if current_stage.name == "full_task":
                for milestone in STAGE7_MILESTONES:
                    writer.add_scalar(
                        f"stage7_diagnostic/{milestone}_live_frac",
                        stage7_flags[milestone].float().mean().item(),
                        global_step,
                    )
                    recent_hist = stage7_recent_milestones[milestone]
                    if len(recent_hist):
                        writer.add_scalar(
                            f"stage7_diagnostic/{milestone}_recent_episode_rate",
                            float(np.mean(recent_hist)),
                            global_step,
                        )
                writer.add_scalar(
                    "stage7_diagnostic/drop_after_pick_count",
                    stage7_event_counts["drop_after_pick_before_transport"],
                    global_step,
                )
                writer.add_scalar(
                    "stage7_diagnostic/drop_after_transport_count",
                    stage7_event_counts[
                        "drop_after_transport_before_valid_release"
                    ],
                    global_step,
                )

            if current_stage.name == "transport":
                finite_start = torch.isfinite(transport_start_dist)
                if bool(finite_start.any()):
                    current_dist = info["obj_to_target_dist"].to(dev).float()
                    progress_now = (
                        1.0
                        - current_dist[finite_start]
                        / transport_start_dist[finite_start].clamp_min(0.071)
                    ).clamp(0.0, 1.0)
                    writer.add_scalar(
                        "transport_curriculum/mean_progress",
                        progress_now.mean().item(),
                        global_step,
                    )
                    writer.add_scalar(
                        "transport_curriculum/mean_target_dist",
                        current_dist[finite_start].mean().item(),
                        global_step,
                    )
                writer.add_scalar(
                    "transport_curriculum/progress25_frac",
                    transport_m25_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "transport_curriculum/progress50_frac",
                    transport_m50_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "transport_curriculum/progress70_frac",
                    transport_m70_fired.float().mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "transport_curriculum/transport_success_frac",
                    transport_success_fired.float().mean().item(),
                    global_step,
                )

            for name, value in skill_rates.items():
                writer.add_scalar(f"skills/{name}_success", value, global_step)

            writer.add_scalar("charts/success_rate", stage_success, global_step)
            writer.add_scalar("charts/full_task_success_rate", full_success, global_step)
            writer.add_scalar("charts/episodic_return", mean_ret, global_step)
            writer.add_scalar("charts/episodic_length", mean_len, global_step)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/entropy_coef", ent_now, global_step)
            writer.add_scalar("charts/bc_coef", bc_coef_now, global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/bc_loss", bc_loss.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
            writer.add_scalar(
                "losses/clipfrac",
                float(np.mean(clipfracs)) if clipfracs else 0.0,
                global_step,
            )
            writer.add_scalar("charts/nonfinite_updates", nonfinite_updates, global_step)

        if update % 10 == 0 or update == start_update:
            extra = ""
            if current_stage.name == "grasp":
                extra = (
                    f" near35={grasp_m35_fired.float().mean().item():.3f}"
                    f" near25={grasp_m25_fired.float().mean().item():.3f}"
                    f" near15={grasp_m15_fired.float().mean().item():.3f}"
                    f" grasp_live={grasp_success_fired.float().mean().item():.3f}"
                )
            elif current_stage.name == "transport":
                extra = (
                    f" prog25={transport_m25_fired.float().mean().item():.3f}"
                    f" prog50={transport_m50_fired.float().mean().item():.3f}"
                    f" prog70={transport_m70_fired.float().mean().item():.3f}"
                    f" transport_live={transport_success_fired.float().mean().item():.3f}"
                )
            elif current_stage.name == "full_task":
                extra = (
                    f" pick={stage7_flags['pick'].float().mean().item():.3f}"
                    f" carry={stage7_flags['transport'].float().mean().item():.3f}"
                    f" near5={stage7_flags['near_target_5cm'].float().mean().item():.3f}"
                    f" low1={stage7_flags['lower_1cm'].float().mean().item():.3f}"
                    f" release={stage7_flags['released_near_target'].float().mean().item():.3f}"
                    f" settle={stage7_flags['settled_released'].float().mean().item():.3f}"
                )
            print(
                f"[step {global_step:,}] stage={current_stage.index}:{current_stage.name} "
                f"stage_steps={stage_steps/1e6:.2f}M "
                f"stage_success={stage_success:.3f} "
                f"full_success={full_success:.3f}{extra} SPS={sps}",
                flush=True,
            )

        if stop_requested["value"]:
            stop_reason = "keyboard_interrupt"
            print(
                "[CTRL+C] PPO update finished. Proceeding to final checkpoint "
                "and diagnostic generation...",
                flush=True,
            )
            break

        if args.eval_freq > 0 and update % args.eval_freq == 0:
            try:
                ev, _ = bc.evaluate_mujoco(
                    agent,
                    obs_norm,
                    dev,
                    env_id=ENV_ID,
                    control_mode=args.control_mode,
                    episode_length=args.episode_length,
                    eval_episodes=args.eval_episodes,
                    seed=args.seed,
                    capture_video=False,
                    observations=train_observations,
                )
                ev_success = float(ev["eval/success_rate"])
                ev_return = float(ev["eval/return"])
                eval_history.append(
                    {
                        "kind": "periodic",
                        "global_step": int(global_step),
                        "stage_steps": int(stage_steps),
                        "success": ev_success,
                        "return": ev_return,
                    }
                )
                if writer is not None:
                    for k, v in ev.items():
                        writer.add_scalar(k, v, global_step)
                print(
                    f"[full-eval {global_step:,}] success={ev_success:.3f} "
                    f"return={ev_return:.3f}",
                    flush=True,
                )

                if (
                    ev_success > best_eval_success
                    or (
                        ev_success == best_eval_success
                        and ev_return > best_eval_return
                    )
                ):
                    best_eval_success = ev_success
                    best_eval_return = ev_return
                    save_checkpoint(
                        save_dir / "best_eval_agent.pt",
                        agent,
                        obs_norm,
                        global_step,
                        stage_success,
                        names,
                        current_stage,
                        "best_eval",
                        ev_success,
                        ev_return,
                    )
                    print("[best-eval] checkpoint updated", flush=True)
            except Exception as exc:
                print(f"[full-eval] skipped: {exc}", flush=True)

        if stop_requested["value"]:
            stop_reason = "keyboard_interrupt"
            print(
                "[CTRL+C] Evaluation finished. Proceeding to final checkpoint "
                "and diagnostic generation...",
                flush=True,
            )
            break

        if args.checkpoint_freq > 0 and update % args.checkpoint_freq == 0:
            save_resume(
                save_dir / "resume_state.pt",
                agent,
                optimizer,
                obs_norm,
                global_step,
                stage_idx,
                stage_steps,
                promotion_streak,
                best_eval_success,
                best_eval_return,
                names,
            )
            save_resume(
                save_dir / f"stage_{current_stage.index}_latest_resume.pt",
                agent,
                optimizer,
                obs_norm,
                global_step,
                stage_idx,
                stage_steps,
                promotion_streak,
                best_eval_success,
                best_eval_return,
                names,
            )

        if update % args.promotion_check_freq == 0:
            enough = len(stage_hist) >= args.min_promotion_episodes
            above = (
                enough
                and stage_steps >= current_stage.min_steps
                and stage_success >= current_stage.threshold
            )
            promotion_streak = promotion_streak + 1 if above else 0

            print(
                f"[promotion-check] stage={current_stage.index} "
                f"success={stage_success:.3f}/{current_stage.threshold:.3f} "
                f"episodes={len(stage_hist)} "
                f"streak={promotion_streak}/{args.promotion_windows}",
                flush=True,
            )

            if promotion_streak >= args.promotion_windows:
                save_checkpoint(
                    save_dir / f"best_stage_{current_stage.index}.pt",
                    agent,
                    obs_norm,
                    global_step,
                    stage_success,
                    names,
                    current_stage,
                    f"stage_{current_stage.index}_complete",
                )

                if current_stage.index == len(stages):
                    stop_reason = "full_task_competency_reached"
                    print("[COMPLETE] full-task curriculum target reached", flush=True)
                    break

                old_stage = current_stage
                stage_idx += 1
                current_stage = stages[stage_idx]
                stage_steps = 0
                promotion_streak = 0
                envs.unwrapped.set_curriculum_stage(current_stage.index)
                clear_histories()
                next_obs, next_done = reset_phase(stage_idx * 100_000)

                save_resume(
                    save_dir / "resume_state.pt",
                    agent,
                    optimizer,
                    obs_norm,
                    global_step,
                    stage_idx,
                    stage_steps,
                    promotion_streak,
                    best_eval_success,
                    best_eval_return,
                    names,
                )
                save_resume(
                    save_dir / f"resume_after_stage_{old_stage.index}.pt",
                    agent,
                    optimizer,
                    obs_norm,
                    global_step,
                    stage_idx,
                    stage_steps,
                    promotion_streak,
                    best_eval_success,
                    best_eval_return,
                    names,
                )
                save_resume(
                    save_dir / f"stage_{current_stage.index}_start_resume.pt",
                    agent,
                    optimizer,
                    obs_norm,
                    global_step,
                    stage_idx,
                    stage_steps,
                    promotion_streak,
                    best_eval_success,
                    best_eval_return,
                    names,
                )

                print(
                    f"[PROMOTE] {old_stage.index}:{old_stage.name} -> "
                    f"{current_stage.index}:{current_stage.name}",
                    flush=True,
                )

        if stage_steps >= current_stage.max_steps:
            stop_reason = (
                "full_task_stage_cap_reached"
                if current_stage.index == len(stages)
                else f"stage_{current_stage.index}_{current_stage.name}_failed_cap"
            )
            print(
                f"[STOP] stage {current_stage.index}:{current_stage.name} reached "
                f"its {current_stage.max_steps/1e6:.1f}M safety cap with "
                f"success={stage_success:.3f}. It will NOT auto-promote.",
                flush=True,
            )
            break

    final_success = float(np.mean(stage_hist)) if stage_hist else 0.0
    save_checkpoint(
        save_dir / "agent.pt",
        agent,
        obs_norm,
        global_step,
        final_success,
        names,
        current_stage,
        "final",
        None if best_eval_success < 0 else best_eval_success,
        None if not np.isfinite(best_eval_return) else best_eval_return,
    )
    save_resume(
        save_dir / "resume_state.pt",
        agent,
        optimizer,
        obs_norm,
        global_step,
        stage_idx,
        stage_steps,
        promotion_streak,
        best_eval_success,
        best_eval_return,
        names,
    )

    if stop_reason == "keyboard_interrupt":
        save_resume(
            save_dir / "stage7_ctrlc_resume.pt",
            agent,
            optimizer,
            obs_norm,
            global_step,
            stage_idx,
            stage_steps,
            promotion_streak,
            best_eval_success,
            best_eval_return,
            names,
        )
        print(
            f"[CTRL+C] resumable checkpoint saved: "
            f"{save_dir / 'stage7_ctrlc_resume.pt'}",
            flush=True,
        )

    diagnostic_paths = None
    if current_stage.index == 7:
        diagnostic_paths = write_stage7_diagnostic(
            save_dir,
            args=args,
            stop_reason=stop_reason,
            global_step=global_step,
            stage_steps=stage_steps,
            stage_hist=stage_hist,
            full_hist=full_hist,
            skill_hists=skill_hists,
            total_episodes=stage7_total_episodes,
            milestone_counts=stage7_milestone_counts,
            recent_milestone_hists=stage7_recent_milestones,
            failure_counts=stage7_failure_counts,
            event_counts=stage7_event_counts,
            eval_history=eval_history,
            success_trace=stage7_success_trace,
            best_eval_success=best_eval_success,
            best_eval_return=best_eval_return,
            current_lr=optimizer.param_groups[0]["lr"],
            current_entropy=ent_now,
            current_bc=bc_coef_now,
            nonfinite_updates=nonfinite_updates,
        )
        print("[diagnostic] Stage-7 diagnostic generated:", flush=True)
        for label, path in diagnostic_paths.items():
            print(f"  {label}: {path}", flush=True)

    signal.signal(signal.SIGINT, previous_sigint_handler)

    if writer is not None:
        writer.add_text("curriculum/stop_reason", stop_reason, global_step)
        writer.flush()
        writer.close()

    envs.close()

    print("\n=== CURRICULUM RESULT ===")
    print(f"run: {save_dir}")
    print(f"global steps: {global_step:,}")
    print(f"final stage: {current_stage.index}:{current_stage.name}")
    print(f"stop reason: {stop_reason}")
    print(f"best original-task MuJoCo validation: {max(best_eval_success, 0.0):.3f}")
    print(f"best eval checkpoint: {save_dir / 'best_eval_agent.pt'}")
    if diagnostic_paths is not None:
        print(f"stage7 diagnostic: {save_dir / 'stage7_diagnostic.txt'}")
        print(f"diagnostic JSON: {save_dir / 'stage7_diagnostic.json'}")


if __name__ == "__main__":
    main()
