from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import thesis_campaign as tc


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else math.nan


def main():
    parser = argparse.ArgumentParser(
        description="Compare PickLift best_agent.pt vs final agent.pt using identical deterministic MuJoCo episodes."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    manifest_path = root / "thesis_campaign_results" / "PickLift" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = tc.load_json(manifest_path)
    module = tc.import_training_module(root, "bc_ppo")
    episode_length = int(manifest["recipe"]["episode_length"])

    rows = []
    for seed_text, rec in sorted(manifest["runs"].items(), key=lambda x: int(x[0])):
        seed = int(seed_text)
        run_dir = Path(rec["run_dir"])
        if not run_dir.is_absolute():
            run_dir = root / run_dir

        best_path = run_dir / "best_agent.pt"
        final_path = run_dir / "agent.pt"

        if not best_path.exists() or not final_path.exists():
            print(f"[skip] seed {seed}: missing best or final checkpoint")
            continue

        # Exactly the same reset-seed range for best and final checkpoints,
        # making this a paired, apples-to-apples transfer comparison.
        eval_seed = 200_000 + seed * 10_000

        best_metrics, _, best_ckpt = tc.eval_checkpoint(
            module,
            best_path,
            "WarpPickLift-v1",
            episode_length,
            args.eval_episodes,
            eval_seed,
            False,
        )

        final_metrics, _, final_ckpt = tc.eval_checkpoint(
            module,
            final_path,
            "WarpPickLift-v1",
            episode_length,
            args.eval_episodes,
            eval_seed,
            False,
        )

        best_success = float(best_metrics["eval/success_rate"])
        final_success = float(final_metrics["eval/success_rate"])

        winner = "best_agent.pt" if best_success > final_success else (
            "agent.pt" if final_success > best_success else "tie"
        )

        row = {
            "seed": seed,
            "eval_episodes": args.eval_episodes,
            "best_training_success": float(best_ckpt.get("success", math.nan)),
            "best_mujoco_success": best_success,
            "best_mujoco_return": float(best_metrics["eval/return"]),
            "final_training_success": float(final_ckpt.get("success", math.nan)),
            "final_mujoco_success": final_success,
            "final_mujoco_return": float(final_metrics["eval/return"]),
            "success_difference_final_minus_best": final_success - best_success,
            "winner": winner,
        }
        rows.append(row)

        print(
            f"[seed {seed}] best={best_success:.3f} | final={final_success:.3f} | "
            f"delta={final_success-best_success:+.3f} | winner={winner}"
        )

    if not rows:
        raise RuntimeError("No comparable PickLift checkpoints found.")

    out_dir = root / "thesis_campaign_results" / "PickLift"
    csv_path = out_dir / "checkpoint_transfer_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_mean, best_sd = mean_sd([r["best_mujoco_success"] for r in rows])
    final_mean, final_sd = mean_sd([r["final_mujoco_success"] for r in rows])

    report = [
        "# PickLift Checkpoint Transfer Diagnostic",
        "",
        f"Deterministic MuJoCo episodes per checkpoint: {args.eval_episodes}",
        "",
        "| Seed | Best checkpoint | Final checkpoint | Final - Best | Winner |",
        "|---:|---:|---:|---:|---|",
    ]

    for r in rows:
        report.append(
            f"| {r['seed']} | {100*r['best_mujoco_success']:.1f}% | "
            f"{100*r['final_mujoco_success']:.1f}% | "
            f"{100*r['success_difference_final_minus_best']:+.1f} pp | {r['winner']} |"
        )

    report += [
        "",
        "## Aggregate",
        "",
        f"- Best-checkpoint mean: **{100*best_mean:.1f}%** (SD {100*best_sd:.1f}%)",
        f"- Final-checkpoint mean: **{100*final_mean:.1f}%** (SD {100*final_sd:.1f}%)",
        "",
    ]

    if final_mean >= best_mean + 0.05:
        report.append(
            "**Interpretation:** final checkpoints transfer materially better on average. "
            "Checkpoint selection based only on Warp training success is likely part of the problem."
        )
    elif best_mean >= final_mean + 0.05:
        report.append(
            "**Interpretation:** best training checkpoints transfer materially better on average. "
            "The main limitation is more likely policy robustness / Warp-to-MuJoCo transfer than checkpoint selection."
        )
    else:
        report.append(
            "**Interpretation:** best and final checkpoints transfer similarly on average. "
            "Checkpoint selection alone is unlikely to explain the PickLift gap."
        )

    report_path = out_dir / "checkpoint_transfer_comparison.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print()
    print(f"[aggregate] best mean={best_mean:.3f} SD={best_sd:.3f}")
    print(f"[aggregate] final mean={final_mean:.3f} SD={final_sd:.3f}")
    print(f"[csv] {csv_path}")
    print(f"[report] {report_path}")


if __name__ == "__main__":
    main()
