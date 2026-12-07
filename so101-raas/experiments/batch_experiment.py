from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible sequential SO101 RaaS batch experiment.")
    parser.add_argument("--capability", default="pick_and_place")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--poll", type=float, default=0.25)
    parser.add_argument("--priority", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / "data" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"{args.capability}_{args.start_seed}_{args.count}_{stamp}"

    rows: list[dict] = []
    print(f"[experiment] capability={args.capability} count={args.count} start_seed={args.start_seed}")

    for index in range(args.count):
        seed = args.start_seed + index
        payload = {
            "task_type": args.capability,
            "controller": "rl",
            "priority": args.priority,
            "parameters": {"seed": seed, "frame_every": 4},
        }
        response = requests.post(args.api + "/tasks", json=payload, timeout=10)
        response.raise_for_status()
        task = response.json()
        task_id = task["id"]
        print(f"[{index+1:04d}/{args.count:04d}] seed={seed} task={task_id}", end="", flush=True)

        while True:
            time.sleep(args.poll)
            response = requests.get(args.api + f"/tasks/{task_id}", timeout=10)
            response.raise_for_status()
            task = response.json()
            if task["status"] in TERMINAL:
                break

        result = task.get("result") or {}
        metrics = result.get("metrics") or {}
        row = {
            "task_id": task_id,
            "seed": seed,
            "status": task["status"],
            "success": bool(result.get("success", False)),
            "execution_time": result.get("execution_time"),
            "steps": result.get("steps"),
            "episode_return": result.get("episode_return"),
            "position_error": result.get("position_error"),
            "failure_reason": result.get("failure_reason"),
            "policy_version": metrics.get("policy_version"),
            "deployment_environment": metrics.get("deployment_environment"),
            "checkpoint_step": metrics.get("checkpoint_step"),
            "video_url": metrics.get("video_url"),
        }
        rows.append(row)
        print(f" status={row['status']} success={row['success']} steps={row['steps']} return={row['episode_return']}")

    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    successes = sum(1 for r in rows if r["success"])
    times = [float(r["execution_time"]) for r in rows if r["execution_time"] is not None]
    returns = [float(r["episode_return"]) for r in rows if r["episode_return"] is not None]
    summary = {
        "capability": args.capability,
        "count": len(rows),
        "start_seed": args.start_seed,
        "successes": successes,
        "success_rate": successes / len(rows) if rows else 0.0,
        "mean_execution_time": statistics.fmean(times) if times else None,
        "mean_episode_return": statistics.fmean(returns) if returns else None,
        "csv": str(base.with_suffix(".csv")),
    }
    base.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("\n[experiment] complete")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
