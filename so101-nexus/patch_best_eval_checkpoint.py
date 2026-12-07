from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

TRAINER = Path("examples/bc_ppo_warp.py")
CAMPAIGN = Path("thesis_campaign.py")
MARKER = "SO101_BEST_EVAL_CHECKPOINT_V1"


def backup(path: Path) -> None:
    dst = path.with_name(path.name + ".before_best_eval_patch")
    if dst.exists():
        print(f"[backup exists] {dst}")
    else:
        shutil.copy2(path, dst)
        print(f"[backup] {dst}")


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one matching block, found {count}. "
            "No further changes will be made."
        )
    return text.replace(old, new, 1)


def patch_trainer() -> None:
    path = TRAINER
    if not path.exists():
        raise FileNotFoundError(path)

    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"[already patched] {path}")
        py_compile.compile(str(path), doraise=True)
        return

    backup(path)

    anchor = """# ======================================================================================
# Demo loading: HF teleop dataset -> flat (obs, delta_action) transitions
# ======================================================================================
"""
    helper = f'''# {MARKER}
def _save_best_eval(
    agent,
    obs_norm,
    path,
    step,
    train_success,
    eval_success,
    eval_return,
    env_state_names=None,
):
    """Save the checkpoint with the best deterministic MuJoCo validation score."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {{
            "model": agent.state_dict(),
            "obs_mean": obs_norm.rms.mean.cpu(),
            "obs_var": obs_norm.rms.var.cpu(),
            "step": step,
            "success": train_success,
            "eval_success": eval_success,
            "eval_return": eval_return,
            "checkpoint_kind": "best_eval",
            "env_state_names": env_state_names,
        }},
        path,
    )


''' + anchor
    text = replace_once(text, anchor, helper, "insert _save_best_eval")

    text = replace_once(
        text,
        """    best_success = -1.0
    next_obs_raw, _ = envs.reset(seed=seed)
""",
        """    best_success = -1.0
    best_eval_success = -1.0
    best_eval_return = float("-inf")
    next_obs_raw, _ = envs.reset(seed=seed)
""",
        "initialize best eval state",
    )

    old_eval = """        if capture_video and eval_freq > 0 and (update % eval_freq == 0 or update == num_updates):
            try:
                ev, frames = evaluate_mujoco(
                    agent,
                    obs_norm,
                    dev,
                    env_id=env_id,
                    control_mode=control_mode,
                    episode_length=episode_length,
                    eval_episodes=eval_episodes,
                    seed=seed,
                    capture_video=True,
                    observations=train_observations,
                )
            except Exception as e:  # eval is a best-effort transfer figure; never abort training
                print(f"[eval {global_step}] skipped: {e}", flush=True)
                ev, frames = {}, None
            if writer is not None:
                for k, v in ev.items():
                    writer.add_scalar(k, v, global_step)
            if log:
                print(f"[eval {global_step}] {ev}", flush=True)
            if frames and save_dir:
                write_video(frames, f"{save_dir}/videos/eval_{global_step}.mp4", fps=30)
"""

    new_eval = """        # Periodic deterministic MuJoCo validation. Validation is independent
        # of video capture: --no-capture-video avoids rendering overhead but does
        # NOT disable validation or best_eval_agent.pt selection.
        if eval_freq > 0 and (update % eval_freq == 0 or update == num_updates):
            try:
                ev, frames = evaluate_mujoco(
                    agent,
                    obs_norm,
                    dev,
                    env_id=env_id,
                    control_mode=control_mode,
                    episode_length=episode_length,
                    eval_episodes=eval_episodes,
                    seed=seed,
                    capture_video=capture_video,
                    observations=train_observations,
                )
            except Exception as e:  # validation must never abort a long training run
                print(f"[eval {global_step}] skipped: {e}", flush=True)
                ev, frames = {}, None

            if writer is not None:
                for k, v in ev.items():
                    writer.add_scalar(k, v, global_step)

            if log:
                print(f"[eval {global_step}] {ev}", flush=True)

            if ev:
                eval_success = float(ev.get("eval/success_rate", -1.0))
                eval_return = float(ev.get("eval/return", float("-inf")))
                improved = (
                    eval_success > best_eval_success + 1e-12
                    or (
                        abs(eval_success - best_eval_success) <= 1e-12
                        and eval_return > best_eval_return
                    )
                )
                if improved:
                    best_eval_success = eval_success
                    best_eval_return = eval_return
                    if save_dir:
                        _save_best_eval(
                            agent,
                            obs_norm,
                            f"{save_dir}/best_eval_agent.pt",
                            global_step,
                            succ_rate,
                            best_eval_success,
                            best_eval_return,
                            names,
                        )
                    print(
                        f"[best-eval {global_step}] success={best_eval_success:.3f} "
                        f"return={best_eval_return:.2f} -> best_eval_agent.pt",
                        flush=True,
                    )

            if frames and save_dir:
                write_video(frames, f"{save_dir}/videos/eval_{global_step}.mp4", fps=30)
"""
    text = replace_once(text, old_eval, new_eval, "replace periodic evaluation block")

    text = replace_once(
        text,
        """        "best_success": max(best_success, 0.0),
    }
""",
        """        "best_success": max(best_success, 0.0),
        "best_eval_success": max(best_eval_success, 0.0),
    }
""",
        "return best_eval_success",
    )

    text = replace_once(
        text,
        """        f"[done] best_success={stats['best_success']:.3f} "
        f"final_success={stats['success_rate']:.3f}",
""",
        """        f"[done] best_success={stats['best_success']:.3f} "
        f"final_success={stats['success_rate']:.3f} "
        f"best_eval_success={stats['best_eval_success']:.3f}",
""",
        "print best_eval_success",
    )

    path.write_text(text, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)

    check = path.read_text(encoding="utf-8")
    for token in (MARKER, "best_eval_agent.pt", "best_eval_success", "capture_video=capture_video"):
        if token not in check:
            raise RuntimeError(f"Trainer verification failed: {token!r} missing")

    print(f"[patched] {path}")


def patch_campaign() -> None:
    path = CAMPAIGN
    if not path.exists():
        raise FileNotFoundError(path)

    text = path.read_text(encoding="utf-8")
    campaign_marker = MARKER + "_CAMPAIGN"
    if campaign_marker in text:
        print(f"[already patched] {path}")
        py_compile.compile(str(path), doraise=True)
        return

    backup(path)

    picklift_anchor = """        "bc_coef": 0.1,
        "bc_pretrain_updates": 2000,
        "default_enabled": True,
"""
    picklift_new = f'''        "bc_coef": 0.1,
        "bc_pretrain_updates": 2000,
        "train_eval_freq": 50,
        "train_eval_episodes": 10,
        # {campaign_marker}
        "default_enabled": True,
'''
    text = replace_once(text, picklift_anchor, picklift_new, "enable PickLift validation")

    command_old = """        "--episode-length", str(r["episode_length"]),
        "--no-capture-video",
        "--eval-freq", "0",
    ]
"""
    command_new = """        "--episode-length", str(r["episode_length"]),
        "--no-capture-video",
        "--eval-freq", str(r.get("train_eval_freq", 0)),
        "--eval-episodes", str(r.get("train_eval_episodes", 5)),
    ]
"""
    text = replace_once(text, command_old, command_new, "campaign train eval CLI")

    ckpt_old = """        ckpt_path = run / "best_agent.pt"
        if not ckpt_path.exists():
            ckpt_path = run / "agent.pt"
        if not ckpt_path.exists():
            continue
"""
    ckpt_new = """        ckpt_path = None
        for checkpoint_name in ("best_eval_agent.pt", "best_agent.pt", "agent.pt"):
            candidate = run / checkpoint_name
            if candidate.exists():
                ckpt_path = candidate
                break
        if ckpt_path is None:
            continue
"""
    text = replace_once(text, ckpt_old, ckpt_new, "prefer best_eval checkpoint")

    row_old = """            "training_checkpoint_success": float(ckpt.get("success", math.nan)),
            "eval_episodes": eval_episodes,
"""
    row_new = """            "training_checkpoint_success": float(ckpt.get("success", math.nan)),
            "checkpoint_kind": str(ckpt.get("checkpoint_kind", "best_training_or_final")),
            "checkpoint_validation_success": float(ckpt.get("eval_success", math.nan)),
            "checkpoint_validation_return": float(ckpt.get("eval_return", math.nan)),
            "eval_episodes": eval_episodes,
"""
    text = replace_once(text, row_old, row_new, "record checkpoint validation metadata")

    tags_old = """    "pretrain/bc_loss",
]
"""
    tags_new = """    "pretrain/bc_loss",
    "eval/success_rate",
    "eval/return",
    "eval/ep_len",
]
"""
    text = replace_once(text, tags_old, tags_new, "add validation TensorBoard tags")

    bc_specs_old = """    if manifest["recipe"]["trainer"] == "bc_ppo":
        specs["losses/bc_loss"] = ("BC loss", f"{env_id}: behavior-cloning regularization loss", False, "bc_loss.png")
"""
    bc_specs_new = """    if manifest["recipe"]["trainer"] == "bc_ppo":
        specs["losses/bc_loss"] = ("BC loss", f"{env_id}: behavior-cloning regularization loss", False, "bc_loss.png")
        specs["eval/success_rate"] = (
            "Validation success",
            f"{env_id}: deterministic MuJoCo validation success",
            True,
            "mujoco_validation_success.png",
        )
        specs["eval/return"] = (
            "Validation return",
            f"{env_id}: deterministic MuJoCo validation return",
            False,
            "mujoco_validation_return.png",
        )
"""
    text = replace_once(text, bc_specs_old, bc_specs_new, "plot validation metrics")

    path.write_text(text, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)

    check = path.read_text(encoding="utf-8")
    for token in (
        campaign_marker,
        '"train_eval_freq": 50',
        '"train_eval_episodes": 10',
        '"best_eval_agent.pt"',
        '"eval/success_rate"',
        "mujoco_validation_success.png",
    ):
        if token not in check:
            raise RuntimeError(f"Campaign verification failed: {token!r} missing")

    print(f"[patched] {path}")


def main() -> None:
    print("SO101-Nexus best MuJoCo-validation checkpoint patch")
    print("--------------------------------------------------")
    patch_trainer()
    patch_campaign()
    print()
    print("SUCCESS")
    print("  - examples/bc_ppo_warp.py saves best_eval_agent.pt")
    print("  - periodic validation runs with --no-capture-video")
    print("  - PickLift campaign uses eval_freq=50 and eval_episodes=10")
    print("  - final campaign evaluation prefers best_eval_agent.pt")
    print("  - TensorBoard analysis includes MuJoCo validation curves")


if __name__ == "__main__":
    main()
