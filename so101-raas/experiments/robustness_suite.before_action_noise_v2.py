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

FAMILIES = {
    "latency": [
        ("delay_1", {"action_delay_steps": 1}),
        ("delay_2", {"action_delay_steps": 2}),
        ("delay_4", {"action_delay_steps": 4}),
    ],
    # All SO101 MuJoCo action dimensions are [-1, 1]. A std of 0.01 equals
    # 0.5% of the full two-unit action span; 0.02 = 1%; 0.04 = 2%.
    "action_noise": [
        ("action_noise_0p5pct", {"action_noise_std": 0.01}),
        ("action_noise_1pct", {"action_noise_std": 0.02}),
        ("action_noise_2pct", {"action_noise_std": 0.04}),
    ],
    "dropout": [
        ("dropout_1pct", {"command_dropout_prob": 0.01}),
        ("dropout_5pct", {"command_dropout_prob": 0.05}),
        ("dropout_10pct", {"command_dropout_prob": 0.10}),
    ],
    # Added after observation normalization, so sigma is comparable across
    # heterogeneous observation components.
    "obs_noise": [
        ("obs_noise_0p01", {"obs_noise_std": 0.01}),
        ("obs_noise_0p03", {"obs_noise_std": 0.03}),
        ("obs_noise_0p05", {"obs_noise_std": 0.05}),
    ],
}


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


def load_baseline(path: Path | None, capabilities: list[str], start_seed: int, count: int):
    if path is None or not path.exists():
        return {}
    wanted = set(range(start_seed, start_seed + count))
    mapping = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            capability = row.get("capability")
            try:
                seed = int(row.get("seed", ""))
            except ValueError:
                continue
            if capability in capabilities and seed in wanted:
                mapping[(capability, seed)] = str(row.get("success", "")).strip().lower() in {"true", "1", "yes"}
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible SO101 RaaS deployment robustness experiments.")
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--capabilities", default=",".join(DEFAULT_CAPABILITIES))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--poll", type=float, default=0.25)
    parser.add_argument("--frame-every", type=int, default=16)
    parser.add_argument("--baseline-csv", default="")
    args = parser.parse_args()

    capabilities = [x.strip() for x in args.capabilities.split(",") if x.strip()]
    if not capabilities:
        raise SystemExit("No capabilities selected")
    if args.count < 1:
        raise SystemExit("--count must be >= 1")

    health = requests.get(args.api + "/health", timeout=10)
    health.raise_for_status()
    cap_resp = requests.get(args.api + "/capabilities", timeout=10)
    cap_resp.raise_for_status()
    available = {c["id"]: c for c in cap_resp.json()}
    unknown = [c for c in capabilities if c not in available]
    if unknown:
        raise SystemExit(f"Unknown capabilities: {unknown}; available={sorted(available)}")

    project_root = Path(__file__).resolve().parents[1]
    default_baseline = project_root / "data" / "baselines" / "nominal_v1" / "qualification_1_100_20260921_233415.csv"
    baseline_path = Path(args.baseline_csv) if args.baseline_csv else default_baseline
    baseline = load_baseline(baseline_path, capabilities, args.start_seed, args.count)

    conditions = FAMILIES[args.family]
    out_dir = project_root / "data" / "experiments" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"robustness_{args.family}_{args.start_seed}_{args.count}_{stamp}"

    rows: list[dict] = []
    total = len(conditions) * len(capabilities) * args.count
    trial_no = 0
    print(f"[robustness] family={args.family} conditions={[c[0] for c in conditions]}")
    print(f"[robustness] capabilities={capabilities} trials_per_condition={args.count} seeds={args.start_seed}..{args.start_seed + args.count - 1}")
    print(f"[robustness] baseline={baseline_path if baseline else 'not loaded'}")

    for condition_name, perturbation in conditions:
        print(f"\n[condition] {condition_name} parameters={perturbation}")
        for capability in capabilities:
            cap_meta = available[capability]
            for offset in range(args.count):
                trial_no += 1
                seed = args.start_seed + offset
                parameters = {
                    "seed": seed,
                    "frame_every": args.frame_every,
                    "experiment_label": f"{args.family}:{condition_name}",
                    # Same perturbation RNG seed for the same environment seed across
                    # condition magnitudes. This supports paired, reproducible comparisons.
                    "perturbation_seed": seed + 1_000_003,
                    **perturbation,
                }
                payload = {"task_type": capability, "controller": "rl", "priority": 0, "parameters": parameters}
                response = requests.post(args.api + "/tasks", json=payload, timeout=10)
                response.raise_for_status()
                task_id = response.json()["id"]
                print(f"[{trial_no:04d}/{total:04d}] {condition_name:22s} {capability:14s} seed={seed:<5d} task={task_id}", end="", flush=True)

                while True:
                    time.sleep(args.poll)
                    response = requests.get(args.api + f"/tasks/{task_id}", timeout=10)
                    response.raise_for_status()
                    task = response.json()
                    if task["status"] in TERMINAL:
                        break

                result = task.get("result") or {}
                metrics = result.get("metrics") or {}
                pert = metrics.get("perturbation") or parameters
                success = bool(result.get("success", False))
                baseline_success = baseline.get((capability, seed))
                row = {
                    "family": args.family,
                    "condition": condition_name,
                    "capability": capability,
                    "capability_name": cap_meta.get("name"),
                    "policy_version": metrics.get("policy_version") or cap_meta.get("policy_version"),
                    "task_id": task_id,
                    "seed": seed,
                    "status": task["status"],
                    "success": success,
                    "baseline_success": baseline_success,
                    "success_changed_vs_baseline": None if baseline_success is None else success != baseline_success,
                    "execution_time": result.get("execution_time"),
                    "steps": result.get("steps"),
                    "episode_return": result.get("episode_return"),
                    "failure_reason": result.get("failure_reason"),
                    "action_delay_steps": pert.get("action_delay_steps", 0),
                    "action_noise_std": pert.get("action_noise_std", 0.0),
                    "command_dropout_prob": pert.get("command_dropout_prob", 0.0),
                    "obs_noise_std": pert.get("obs_noise_std", 0.0),
                    "perturbation_seed": pert.get("perturbation_seed"),
                    "video_url": metrics.get("video_url"),
                }
                rows.append(row)
                print(f" status={row['status']} success={success} steps={row['steps']} baseline={baseline_success}")

    detail_csv = base.with_suffix(".csv")
    with detail_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summaries: list[dict] = []
    for condition_name, perturbation in conditions:
        for capability in capabilities:
            subset = [r for r in rows if r["condition"] == condition_name and r["capability"] == capability]
            successes = sum(1 for r in subset if r["success"])
            n = len(subset)
            lo, hi = wilson_interval(successes, n)
            baseline_subset = [baseline[(capability, r["seed"])] for r in subset if (capability, r["seed"]) in baseline]
            baseline_rate = (sum(baseline_subset) / len(baseline_subset)) if baseline_subset else None
            success_rate = successes / n if n else 0.0
            summaries.append({
                "family": args.family,
                "condition": condition_name,
                "capability": capability,
                "capability_name": available[capability].get("name"),
                "policy_version": available[capability].get("policy_version"),
                "trials": n,
                "successes": successes,
                "failures": n - successes,
                "success_rate": success_rate,
                "ci95_low": lo,
                "ci95_high": hi,
                "paired_baseline_success_rate": baseline_rate,
                "success_rate_delta_vs_baseline": None if baseline_rate is None else success_rate - baseline_rate,
                "mean_execution_time": fmean(r["execution_time"] for r in subset),
                "median_execution_time": median(r["execution_time"] for r in subset),
                "mean_steps": fmean(r["steps"] for r in subset),
                "median_steps": median(r["steps"] for r in subset),
                "mean_episode_return": fmean(r["episode_return"] for r in subset),
                "failure_seeds": ",".join(str(r["seed"]) for r in subset if not r["success"]),
                **perturbation,
            })

    summary_csv = Path(str(base) + ".summary.csv")
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps({
        "experiment": "deployment_robustness",
        "created_at": datetime.now().isoformat(),
        "family": args.family,
        "conditions": [{"name": n, **p} for n, p in conditions],
        "start_seed": args.start_seed,
        "count_per_condition_per_capability": args.count,
        "capabilities": capabilities,
        "baseline_csv": str(baseline_path) if baseline else None,
        "summary": summaries,
        "rows": rows,
        "detail_csv": str(detail_csv),
        "summary_csv": str(summary_csv),
    }, indent=2), encoding="utf-8")

    print("\n[robustness] complete")
    for s in summaries:
        delta = "n/a" if s["success_rate_delta_vs_baseline"] is None else f"{s['success_rate_delta_vs_baseline']*100:+.1f}pp"
        print(
            f"{s['condition']:22s} {s['capability']:14s} "
            f"{s['successes']:>3}/{s['trials']:<3} success={s['success_rate']*100:5.1f}% "
            f"95%CI=[{s['ci95_low']*100:5.1f}, {s['ci95_high']*100:5.1f}] delta={delta}"
        )
    print(f"detail_csv={detail_csv}")
    print(f"summary_csv={summary_csv}")
    print(f"json={json_path}")


if __name__ == "__main__":
    main()
