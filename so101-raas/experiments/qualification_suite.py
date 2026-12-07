from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
DEFAULT_CAPABILITIES = ["touch", "look_at", "move", "pick_lift", "pick_and_place"]


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def fmean(values):
    vals = [float(v) for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def median(values):
    vals = [float(v) for v in values if v is not None]
    return statistics.median(vals) if vals else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualify deployed SO101 RaaS capabilities across reproducible seeds.")
    parser.add_argument("--capabilities", default=",".join(DEFAULT_CAPABILITIES), help="Comma-separated capability ids")
    parser.add_argument("--count", type=int, default=20, help="Trials per capability")
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--poll", type=float, default=0.25)
    parser.add_argument("--frame-every", type=int, default=8, help="Render every Nth frame to reduce experiment overhead")
    args = parser.parse_args()

    capabilities = [c.strip() for c in args.capabilities.split(",") if c.strip()]
    if not capabilities:
        raise SystemExit("No capabilities selected")
    if args.count < 1:
        raise SystemExit("--count must be >= 1")

    # Verify API and capability IDs up front.
    health = requests.get(args.api + "/health", timeout=10)
    health.raise_for_status()
    cap_resp = requests.get(args.api + "/capabilities", timeout=10)
    cap_resp.raise_for_status()
    available = {c["id"]: c for c in cap_resp.json()}
    unknown = [c for c in capabilities if c not in available]
    if unknown:
        raise SystemExit(f"Unknown capabilities: {unknown}; available={sorted(available)}")

    out_dir = Path(__file__).resolve().parents[1] / "data" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"qualification_{args.start_seed}_{args.count}_{stamp}"

    rows: list[dict] = []
    print(f"[qualification] capabilities={capabilities} trials_per_capability={args.count} seeds={args.start_seed}..{args.start_seed + args.count - 1}")

    total = len(capabilities) * args.count
    trial_no = 0
    for capability in capabilities:
        cap_meta = available[capability]
        print(f"\n[qualification] {capability} ({cap_meta.get('name')}) policy={cap_meta.get('policy_version')}")
        for offset in range(args.count):
            trial_no += 1
            seed = args.start_seed + offset
            payload = {
                "task_type": capability,
                "controller": "rl",
                "priority": 0,
                "parameters": {"seed": seed, "frame_every": args.frame_every},
            }
            response = requests.post(args.api + "/tasks", json=payload, timeout=10)
            response.raise_for_status()
            task = response.json()
            task_id = task["id"]
            print(f"[{trial_no:04d}/{total:04d}] {capability:14s} seed={seed:<6d} task={task_id}", end="", flush=True)

            while True:
                time.sleep(args.poll)
                response = requests.get(args.api + f"/tasks/{task_id}", timeout=10)
                response.raise_for_status()
                task = response.json()
                if task["status"] in TERMINAL:
                    break

            result = task.get("result") or {}
            metrics = result.get("metrics") or {}
            final_info = metrics.get("final_info") or {}
            row = {
                "capability": capability,
                "capability_name": cap_meta.get("name"),
                "policy_version": metrics.get("policy_version") or cap_meta.get("policy_version"),
                "task_id": task_id,
                "seed": seed,
                "status": task["status"],
                "success": bool(result.get("success", False)),
                "execution_time": result.get("execution_time"),
                "steps": result.get("steps"),
                "episode_return": result.get("episode_return"),
                "position_error": result.get("position_error"),
                "failure_reason": result.get("failure_reason"),
                "deployment_environment": metrics.get("deployment_environment"),
                "checkpoint_step": metrics.get("checkpoint_step"),
                "checkpoint_saved_success": metrics.get("checkpoint_saved_success"),
                "final_success": metrics.get("final_success"),
                "video_url": metrics.get("video_url"),
                "is_grasped": final_info.get("is_grasped"),
                "lift_height": final_info.get("lift_height"),
                "tcp_to_obj_dist": final_info.get("tcp_to_obj_dist"),
                "obj_to_target_dist": final_info.get("obj_to_target_dist"),
            }
            rows.append(row)
            print(f" status={row['status']} success={row['success']} steps={row['steps']} return={row['episode_return']}")

    detail_csv = base.with_suffix(".csv")
    with detail_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summaries: list[dict] = []
    for capability in capabilities:
        subset = [r for r in rows if r["capability"] == capability]
        successes = sum(1 for r in subset if r["success"])
        n = len(subset)
        lo, hi = wilson_interval(successes, n)
        failed = n - successes
        summary = {
            "capability": capability,
            "capability_name": available[capability].get("name"),
            "policy_version": available[capability].get("policy_version"),
            "trials": n,
            "successes": successes,
            "failures": failed,
            "success_rate": successes / n if n else 0.0,
            "ci95_low": lo,
            "ci95_high": hi,
            "mean_execution_time": fmean(r["execution_time"] for r in subset),
            "median_execution_time": median(r["execution_time"] for r in subset),
            "mean_steps": fmean(r["steps"] for r in subset),
            "median_steps": median(r["steps"] for r in subset),
            "mean_episode_return": fmean(r["episode_return"] for r in subset),
            "failure_seeds": ",".join(str(r["seed"]) for r in subset if not r["success"]),
        }
        summaries.append(summary)

    summary_csv = Path(str(base) + ".summary.csv")
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    payload = {
        "experiment": "capability_qualification",
        "created_at": datetime.now().isoformat(),
        "api": args.api,
        "start_seed": args.start_seed,
        "count_per_capability": args.count,
        "capabilities": capabilities,
        "summary": summaries,
        "rows": rows,
        "detail_csv": str(detail_csv),
        "summary_csv": str(summary_csv),
    }
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n[qualification] complete")
    for s in summaries:
        print(
            f"{s['capability']:14s} {s['successes']:>3}/{s['trials']:<3} "
            f"success={s['success_rate']*100:5.1f}% "
            f"95%CI=[{s['ci95_low']*100:5.1f}, {s['ci95_high']*100:5.1f}] "
            f"mean_time={s['mean_execution_time']} failure_seeds={s['failure_seeds'] or '-'}"
        )
    print(f"detail_csv={detail_csv}")
    print(f"summary_csv={summary_csv}")
    print(f"json={json_path}")


if __name__ == "__main__":
    main()
