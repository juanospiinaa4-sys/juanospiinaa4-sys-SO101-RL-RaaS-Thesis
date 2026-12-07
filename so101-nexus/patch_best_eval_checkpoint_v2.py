from __future__ import annotations

import re
import shutil
from pathlib import Path

TRAINER = Path("examples/bc_ppo_warp.py")
CAMPAIGN = Path("thesis_campaign.py")

TRAINER_MARKER = "SO101_BEST_EVAL_CHECKPOINT_V2"
CAMPAIGN_MARKER = "SO101_BEST_EVAL_CAMPAIGN_V2"


def backup_once(path: Path, suffix: str) -> None:
    dst = path.with_name(path.name + suffix)
    if dst.exists():
        print(f"[backup exists] {dst}")
    else:
        shutil.copy2(path, dst)
        print(f"[backup] {dst}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def patch_trainer_text(text: str) -> str:
    if TRAINER_MARKER in text:
        return text

    # 1) Track independent MuJoCo-validation best values.
    pattern = re.compile(r"(?m)^(\s*)best_success\s*=\s*-?[0-9.]+\s*$")
    matches = list(pattern.finditer(text))
    require(
        len(matches) == 1,
        f"Trainer patch: expected one best_success initialization, found {len(matches)}.",
    )
    m = matches[0]
    indent = m.group(1)
    replacement = (
        m.group(0)
        + "\n"
        + f"{indent}best_eval_success = -1.0\n"
        + f"{indent}best_eval_return = float('-inf')\n"
        + f"{indent}# {TRAINER_MARKER}"
    )
    text = text[:m.start()] + replacement + text[m.end():]

    # 2) Allow evaluation with --no-capture-video.
    old_condition = (
        "if capture_video and eval_freq > 0 and "
        "(update % eval_freq == 0 or update == num_updates):"
    )
    new_condition = (
        "if eval_freq > 0 and "
        "(update % eval_freq == 0 or update == num_updates):"
    )
    require(old_condition in text, "Trainer patch: periodic evaluation condition was not found.")
    text = text.replace(old_condition, new_condition, 1)

    # 3) Do not force rendering during validation.
    cond_pos = text.find(new_condition)
    frames_pos = text.find("            if frames and save_dir:\n", cond_pos)
    require(
        cond_pos >= 0 and frames_pos > cond_pos,
        "Trainer patch: could not isolate periodic evaluation block.",
    )
    eval_segment = text[cond_pos:frames_pos]
    require(
        "capture_video=True" in eval_segment,
        "Trainer patch: expected capture_video=True inside periodic evaluation block.",
    )
    eval_segment = eval_segment.replace("capture_video=True", "capture_video=capture_video", 1)
    text = text[:cond_pos] + eval_segment + text[frames_pos:]

    # Re-locate after replacement.
    cond_pos = text.find(new_condition)
    insert_pos = text.find("            if frames and save_dir:\n", cond_pos)
    require(insert_pos >= 0, "Trainer patch: could not find video-save location.")

    # 4) Save a separate checkpoint selected by deterministic MuJoCo validation.
    best_eval_block = '''            # Select a checkpoint using a fixed deterministic MuJoCo
            # validation set. Primary key: success rate. Tie-breaker: mean return.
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
                        best_eval_path = f"{save_dir}/best_eval_agent.pt"
                        os.makedirs(os.path.dirname(best_eval_path), exist_ok=True)
                        torch.save(
                            {
                                "model": agent.state_dict(),
                                "obs_mean": obs_norm.rms.mean.cpu(),
                                "obs_var": obs_norm.rms.var.cpu(),
                                "step": global_step,
                                "success": succ_rate,
                                "eval_success": best_eval_success,
                                "eval_return": best_eval_return,
                                "checkpoint_kind": "best_eval",
                                "env_state_names": names,
                            },
                            best_eval_path,
                        )
                    print(
                        f"[best-eval {global_step}] "
                        f"success={best_eval_success:.3f} "
                        f"return={best_eval_return:.2f} "
                        "-> best_eval_agent.pt",
                        flush=True,
                    )

'''
    text = text[:insert_pos] + best_eval_block + text[insert_pos:]

    # 5) Return best_eval_success in summary stats.
    return_pattern = re.compile(
        r'(?m)^(\s*)"best_success":\s*max\(best_success,\s*0\.0\),\s*$'
    )
    matches = list(return_pattern.finditer(text))
    require(
        len(matches) == 1,
        f"Trainer patch: expected one best_success return field, found {len(matches)}.",
    )
    m = matches[0]
    return_insert = (
        m.group(0)
        + "\n"
        + f'{m.group(1)}"best_eval_success": max(best_eval_success, 0.0),'
    )
    text = text[:m.start()] + return_insert + text[m.end():]

    # 6) Extend final terminal summary if the standard form is present.
    old_done = (
        'f"[done] best_success={stats[\'best_success\']:.3f} "\n'
        '        f"final_success={stats[\'success_rate\']:.3f}",'
    )
    if old_done in text:
        new_done = (
            'f"[done] best_success={stats[\'best_success\']:.3f} "\n'
            '        f"final_success={stats[\'success_rate\']:.3f} "\n'
            '        f"best_eval_success={stats[\'best_eval_success\']:.3f}",'
        )
        text = text.replace(old_done, new_done, 1)

    return text


def find_picklift_block(text: str) -> tuple[int, int]:
    start_token = '"WarpPickLift-v1": {'
    start = text.find(start_token)
    require(start >= 0, "Campaign patch: WarpPickLift-v1 recipe was not found.")

    brace_start = text.find("{", start)
    depth = 0
    for i in range(brace_start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
    raise RuntimeError("Campaign patch: could not determine PickLift recipe boundaries.")


def patch_campaign_text(text: str) -> str:
    if CAMPAIGN_MARKER in text:
        return text

    # 1) Add periodic validation only to PickLift recipe.
    start, end = find_picklift_block(text)
    block = text[start:end]

    if '"train_eval_freq"' not in block:
        anchor = re.search(r'(?m)^(\s*)"bc_pretrain_updates":\s*2000,\s*$', block)
        require(anchor is not None, "Campaign patch: PickLift bc_pretrain_updates field was not found.")
        indent = anchor.group(1)
        insertion = (
            anchor.group(0)
            + "\n"
            + f'{indent}"train_eval_freq": 50,\n'
            + f'{indent}"train_eval_episodes": 10,\n'
            + f"{indent}# {CAMPAIGN_MARKER}"
        )
        block = block[:anchor.start()] + insertion + block[anchor.end():]
        text = text[:start] + block + text[end:]

    # 2) Training command: task-specific eval settings instead of hard-coded zero.
    if 'r.get("train_eval_freq", 0)' not in text:
        hardcoded = '"--eval-freq", "0",'
        require(hardcoded in text, "Campaign patch: hard-coded --eval-freq 0 was not found.")
        text = text.replace(
            hardcoded,
            '"--eval-freq", str(r.get("train_eval_freq", 0)),\n'
            '        "--eval-episodes", str(r.get("train_eval_episodes", 5)),',
            1,
        )

    # 3) Final independent test prefers validation-selected checkpoint.
    if '"best_eval_agent.pt", "best_agent.pt", "agent.pt"' not in text:
        old_ckpt = '''        ckpt_path = run / "best_agent.pt"
        if not ckpt_path.exists():
            ckpt_path = run / "agent.pt"
        if not ckpt_path.exists():
            continue
'''
        require(old_ckpt in text, "Campaign patch: checkpoint-selection block was not found.")
        new_ckpt = '''        ckpt_path = None
        for checkpoint_name in ("best_eval_agent.pt", "best_agent.pt", "agent.pt"):
            candidate = run / checkpoint_name
            if candidate.exists():
                ckpt_path = candidate
                break
        if ckpt_path is None:
            continue
'''
        text = text.replace(old_ckpt, new_ckpt, 1)

    # 4) Preserve validation metadata in final evaluation CSV.
    if '"checkpoint_validation_success"' not in text:
        token = (
            '            "training_checkpoint_success": '
            'float(ckpt.get("success", math.nan)),\n'
        )
        require(token in text, "Campaign patch: evaluation result row anchor was not found.")
        extra = (
            token
            + '            "checkpoint_kind": str(ckpt.get("checkpoint_kind", "legacy")),\n'
            + '            "checkpoint_validation_success": float(ckpt.get("eval_success", math.nan)),\n'
            + '            "checkpoint_validation_return": float(ckpt.get("eval_return", math.nan)),\n'
        )
        text = text.replace(token, extra, 1)

    # 5) Read periodic validation metrics from TensorBoard.
    if '"eval/success_rate"' not in text:
        tag_anchor = '    "pretrain/bc_loss",\n'
        require(tag_anchor in text, "Campaign patch: TensorBoard scalar tag anchor was not found.")
        text = text.replace(
            tag_anchor,
            tag_anchor
            + '    "eval/success_rate",\n'
            + '    "eval/return",\n'
            + '    "eval/ep_len",\n',
            1,
        )

    # 6) Add plots for validation curves.
    if "mujoco_validation_success.png" not in text:
        pattern = re.compile(
            r'(?m)^(\s*)specs\["losses/bc_loss"\]\s*=\s*'
            r'\("BC loss".*?"bc_loss\.png"\)\s*$'
        )
        m = pattern.search(text)
        require(m is not None, "Campaign patch: BC-loss plotting line was not found.")
        indent = m.group(1)
        addition = (
            m.group(0)
            + "\n"
            + f'{indent}specs["eval/success_rate"] = (\n'
            + f'{indent}    "Validation success",\n'
            + f'{indent}    f"{{env_id}}: deterministic MuJoCo validation success",\n'
            + f'{indent}    True,\n'
            + f'{indent}    "mujoco_validation_success.png",\n'
            + f'{indent})\n'
            + f'{indent}specs["eval/return"] = (\n'
            + f'{indent}    "Validation return",\n'
            + f'{indent}    f"{{env_id}}: deterministic MuJoCo validation return",\n'
            + f'{indent}    False,\n'
            + f'{indent}    "mujoco_validation_return.png",\n'
            + f'{indent})'
        )
        text = text[:m.start()] + addition + text[m.end():]

    return text


def main() -> None:
    print("SO101-Nexus best-eval checkpoint patch v2")
    print("-----------------------------------------")

    require(TRAINER.exists(), f"Missing {TRAINER}")
    require(CAMPAIGN.exists(), f"Missing {CAMPAIGN}")

    trainer_original = TRAINER.read_text(encoding="utf-8")
    campaign_original = CAMPAIGN.read_text(encoding="utf-8")

    trainer_new = patch_trainer_text(trainer_original)
    campaign_new = patch_campaign_text(campaign_original)

    # Safety: syntax-check BOTH patched texts before writing EITHER source file.
    compile(trainer_new, str(TRAINER), "exec")
    compile(campaign_new, str(CAMPAIGN), "exec")

    for token in (
        TRAINER_MARKER,
        "best_eval_agent.pt",
        "best_eval_success",
        "capture_video=capture_video",
    ):
        require(token in trainer_new, f"Trainer verification failed: {token}")

    for token in (
        CAMPAIGN_MARKER,
        '"train_eval_freq": 50',
        '"train_eval_episodes": 10',
        '"best_eval_agent.pt"',
        "mujoco_validation_success.png",
    ):
        require(token in campaign_new, f"Campaign verification failed: {token}")

    backup_once(TRAINER, ".before_best_eval_patch_v2")
    backup_once(CAMPAIGN, ".before_best_eval_patch_v2")

    TRAINER.write_text(trainer_new, encoding="utf-8")
    CAMPAIGN.write_text(campaign_new, encoding="utf-8")

    import py_compile
    py_compile.compile(str(TRAINER), doraise=True)
    py_compile.compile(str(CAMPAIGN), doraise=True)

    print(f"[patched] {TRAINER}")
    print(f"[patched] {CAMPAIGN}")
    print()
    print("SUCCESS")
    print("  PickLift validation frequency: every 50 PPO updates")
    print("  Validation episodes/checkpoint: 10 deterministic MuJoCo episodes")
    print("  --no-capture-video disables rendering, NOT validation")
    print("  New checkpoint: best_eval_agent.pt")
    print("  Final test priority: best_eval_agent.pt -> best_agent.pt -> agent.pt")


if __name__ == "__main__":
    main()
