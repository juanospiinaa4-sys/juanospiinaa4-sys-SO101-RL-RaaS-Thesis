from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBUST_DIR = PROJECT_ROOT / "data" / "final" / "heldout_robustness_v1"
NOMINAL_DIR = PROJECT_ROOT / "data" / "final" / "heldout_nominal_v1"
OUT_DIR = PROJECT_ROOT / "data" / "final" / "thesis_analysis_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAPABILITIES = ["touch", "look_at", "move", "pick_lift", "pick_and_place"]
CAPABILITY_LABELS = {
    "touch": "Touch",
    "look_at": "LookAt",
    "move": "Move",
    "pick_lift": "PickLift",
    "pick_and_place": "PickAndPlace",
}

FAMILY_FILES = {
    "latency": "robustness_latency_101_100_20260929_210715.csv",
    "action_noise": "robustness_action_noise_101_100_20260929_220517.csv",
    "dropout": "robustness_dropout_101_100_20260929_231115.csv",
    "obs_noise": "robustness_obs_noise_101_100_20260930_001734.csv",
}

CONDITION_ORDER = {
    "latency": ["delay_1", "delay_2", "delay_4"],
    "action_noise": ["action_noise_6pct", "action_noise_10pct", "action_noise_15pct"],
    "dropout": ["dropout_10pct", "dropout_20pct", "dropout_30pct"],
    "obs_noise": ["obs_noise_0p05", "obs_noise_0p10", "obs_noise_0p20"],
}

CONDITION_LABELS = {
    "delay_1": "Delay 1 step",
    "delay_2": "Delay 2 steps",
    "delay_4": "Delay 4 steps",
    "action_noise_6pct": "Action noise σ=0.12",
    "action_noise_10pct": "Action noise σ=0.20",
    "action_noise_15pct": "Action noise σ=0.30",
    "dropout_10pct": "Dropout 10%",
    "dropout_20pct": "Dropout 20%",
    "dropout_30pct": "Dropout 30%",
    "obs_noise_0p05": "Obs. noise σ=0.05",
    "obs_noise_0p10": "Obs. noise σ=0.10",
    "obs_noise_0p20": "Obs. noise σ=0.20",
}

TRUE_VALUES = {"true", "1", "yes", "y", "t"}
FALSE_VALUES = {"false", "0", "no", "n", "f", ""}


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in TRUE_VALUES:
        return True
    if s in FALSE_VALUES:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def parse_float(value):
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_int(value):
    v = parse_float(value)
    return None if v is None else int(v)


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def pick_column(rows: list[dict], candidates: list[str], required=True):
    if not rows:
        raise RuntimeError("CSV contains no rows.")
    keys = set(rows[0].keys())
    for c in candidates:
        if c in keys:
            return c
    if required:
        raise KeyError(f"None of these columns exist: {candidates}. Available: {sorted(keys)}")
    return None


def wilson(successes: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (None, None)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (
        z
        * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
        / denom
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar/binomial p-value from discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def validate_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


# ---------------------------------------------------------------------
# Load nominal baseline
# ---------------------------------------------------------------------
baseline_path = ROBUST_DIR / "nominal_policy_baseline.csv"
validate_file(baseline_path)
baseline_rows = read_csv(baseline_path)

base_cap_col = pick_column(baseline_rows, ["capability", "task_type"])
base_seed_col = pick_column(baseline_rows, ["seed"])
base_success_col = pick_column(baseline_rows, ["success", "policy_success"])
base_steps_col = pick_column(baseline_rows, ["steps"], required=False)
base_time_col = pick_column(baseline_rows, ["execution_time"], required=False)

if len(baseline_rows) != 500:
    raise RuntimeError(f"Expected 500 nominal policy rows, found {len(baseline_rows)}.")

baseline_lookup = {}
for r in baseline_rows:
    cap = r[base_cap_col]
    seed = int(r[base_seed_col])
    baseline_lookup[(cap, seed)] = parse_bool(r[base_success_col])

expected_seeds = set(range(101, 201))
for cap in CAPABILITIES:
    seeds = {int(r[base_seed_col]) for r in baseline_rows if r[base_cap_col] == cap}
    if seeds != expected_seeds:
        raise RuntimeError(
            f"Nominal baseline for {cap} does not contain exactly seeds 101..200."
        )

nominal_summary = []
for cap in CAPABILITIES:
    rows = [r for r in baseline_rows if r[base_cap_col] == cap]
    successes = sum(parse_bool(r[base_success_col]) for r in rows)
    n = len(rows)
    lo, hi = wilson(successes, n)
    steps = [parse_float(r.get(base_steps_col)) for r in rows] if base_steps_col else []
    steps = [x for x in steps if x is not None]
    success_steps = [
        parse_float(r.get(base_steps_col))
        for r in rows
        if base_steps_col and parse_bool(r[base_success_col])
    ]
    success_steps = [x for x in success_steps if x is not None]
    times = [parse_float(r.get(base_time_col)) for r in rows] if base_time_col else []
    times = [x for x in times if x is not None]

    nominal_summary.append(
        {
            "capability": cap,
            "capability_label": CAPABILITY_LABELS[cap],
            "trials": n,
            "successes": successes,
            "success_rate": successes / n,
            "success_rate_pct": 100 * successes / n,
            "wilson_95_lower": lo,
            "wilson_95_upper": hi,
            "wilson_95_lower_pct": 100 * lo,
            "wilson_95_upper_pct": 100 * hi,
            "mean_steps_all": mean(steps) if steps else "",
            "median_steps_all": median(steps) if steps else "",
            "mean_steps_success": mean(success_steps) if success_steps else "",
            "mean_execution_time": mean(times) if times else "",
        }
    )

write_csv(OUT_DIR / "table_nominal_summary.csv", nominal_summary)

# ---------------------------------------------------------------------
# Load and summarize robustness detail CSVs
# ---------------------------------------------------------------------
robustness_master = []
paired_rows = []
all_robust_rows = []

for family, filename in FAMILY_FILES.items():
    path = ROBUST_DIR / filename
    validate_file(path)
    rows = read_csv(path)

    if len(rows) != 1500:
        raise RuntimeError(f"{filename}: expected 1500 rows, found {len(rows)}.")

    cap_col = pick_column(rows, ["capability", "task_type"])
    seed_col = pick_column(rows, ["seed"])
    success_col = pick_column(rows, ["success", "policy_success"])
    status_col = pick_column(rows, ["status"], required=False)
    steps_col = pick_column(rows, ["steps"], required=False)
    time_col = pick_column(rows, ["execution_time"], required=False)
    return_col = pick_column(rows, ["episode_return", "return"], required=False)
    condition_col = pick_column(
        rows, ["condition", "condition_id", "scenario", "perturbation", "label"]
    )

    for r in rows:
        r["_family"] = family
        r["_capability"] = r[cap_col]
        r["_seed"] = int(r[seed_col])
        r["_success"] = parse_bool(r[success_col])
        r["_condition"] = r[condition_col]
        r["_status"] = r.get(status_col, "") if status_col else ""
        r["_steps"] = parse_float(r.get(steps_col)) if steps_col else None
        r["_execution_time"] = parse_float(r.get(time_col)) if time_col else None
        r["_episode_return"] = parse_float(r.get(return_col)) if return_col else None
        key = (r["_capability"], r["_seed"])
        if key not in baseline_lookup:
            raise RuntimeError(f"No nominal baseline for {key}.")
        r["_baseline_success"] = baseline_lookup[key]
        all_robust_rows.append(r)

    observed_conditions = {r["_condition"] for r in rows}
    expected_conditions = set(CONDITION_ORDER[family])
    if observed_conditions != expected_conditions:
        raise RuntimeError(
            f"{family}: condition mismatch. Expected {expected_conditions}, "
            f"observed {observed_conditions}"
        )

    for condition in CONDITION_ORDER[family]:
        for cap in CAPABILITIES:
            group = [
                r
                for r in rows
                if r["_condition"] == condition and r["_capability"] == cap
            ]
            if len(group) != 100:
                raise RuntimeError(
                    f"{family}/{condition}/{cap}: expected 100 rows, found {len(group)}."
                )
            seeds = {r["_seed"] for r in group}
            if seeds != expected_seeds:
                raise RuntimeError(
                    f"{family}/{condition}/{cap}: seeds are not exactly 101..200."
                )

            successes = sum(r["_success"] for r in group)
            n = len(group)
            lo, hi = wilson(successes, n)
            base_rate = sum(r["_baseline_success"] for r in group) / n

            steps = [r["_steps"] for r in group if r["_steps"] is not None]
            success_steps = [
                r["_steps"]
                for r in group
                if r["_success"] and r["_steps"] is not None
            ]
            times = [
                r["_execution_time"]
                for r in group
                if r["_execution_time"] is not None
            ]

            baseline_success_perturbed_success = sum(
                r["_baseline_success"] and r["_success"] for r in group
            )
            baseline_success_perturbed_fail = sum(
                r["_baseline_success"] and not r["_success"] for r in group
            )
            baseline_fail_perturbed_success = sum(
                (not r["_baseline_success"]) and r["_success"] for r in group
            )
            baseline_fail_perturbed_fail = sum(
                (not r["_baseline_success"]) and (not r["_success"]) for r in group
            )

            p = exact_mcnemar_p(
                baseline_success_perturbed_fail,
                baseline_fail_perturbed_success,
            )

            robustness_master.append(
                {
                    "family": family,
                    "condition": condition,
                    "condition_label": CONDITION_LABELS.get(condition, condition),
                    "capability": cap,
                    "capability_label": CAPABILITY_LABELS[cap],
                    "trials": n,
                    "successes": successes,
                    "success_rate": successes / n,
                    "success_rate_pct": 100 * successes / n,
                    "wilson_95_lower": lo,
                    "wilson_95_upper": hi,
                    "wilson_95_lower_pct": 100 * lo,
                    "wilson_95_upper_pct": 100 * hi,
                    "nominal_success_rate": base_rate,
                    "nominal_success_rate_pct": 100 * base_rate,
                    "delta_percentage_points": 100 * ((successes / n) - base_rate),
                    "mean_steps_all": mean(steps) if steps else "",
                    "median_steps_all": median(steps) if steps else "",
                    "mean_steps_success": mean(success_steps) if success_steps else "",
                    "mean_execution_time": mean(times) if times else "",
                }
            )

            paired_rows.append(
                {
                    "family": family,
                    "condition": condition,
                    "condition_label": CONDITION_LABELS.get(condition, condition),
                    "capability": cap,
                    "capability_label": CAPABILITY_LABELS[cap],
                    "n": n,
                    "baseline_success_perturbed_success": baseline_success_perturbed_success,
                    "baseline_success_perturbed_fail": baseline_success_perturbed_fail,
                    "baseline_fail_perturbed_success": baseline_fail_perturbed_success,
                    "baseline_fail_perturbed_fail": baseline_fail_perturbed_fail,
                    "discordant_pairs": baseline_success_perturbed_fail
                    + baseline_fail_perturbed_success,
                    "exact_mcnemar_p": p,
                }
            )

# Holm correction over all planned paired comparisons.
adjusted = holm_adjust([float(r["exact_mcnemar_p"]) for r in paired_rows])
for r, p_adj in zip(paired_rows, adjusted):
    r["holm_adjusted_p"] = p_adj
    r["holm_significant_0p05"] = p_adj < 0.05

write_csv(OUT_DIR / "table_robustness_master.csv", robustness_master)
write_csv(OUT_DIR / "table_paired_mcnemar.csv", paired_rows)

# ---------------------------------------------------------------------
# Service reliability from counter deltas
# ---------------------------------------------------------------------
metric_boundaries = [
    ("latency", "metrics_before.json", "metrics_after_latency.json"),
    ("action_noise", "metrics_after_latency.json", "metrics_after_action_noise.json"),
    ("dropout", "metrics_after_action_noise.json", "metrics_after_dropout.json"),
    ("obs_noise", "metrics_after_dropout.json", "metrics_after_all_robustness.json"),
]

service_rows = []
for family, before_name, after_name in metric_boundaries:
    before_path = ROBUST_DIR / before_name
    after_path = ROBUST_DIR / after_name
    validate_file(before_path)
    validate_file(after_path)
    before = json.loads(before_path.read_text(encoding="utf-8-sig"))
    after = json.loads(after_path.read_text(encoding="utf-8-sig"))

    dc = int(after["completed_tasks"]) - int(before["completed_tasks"])
    df = int(after["failed_tasks"]) - int(before["failed_tasks"])
    dt = int(after["total_tasks"]) - int(before["total_tasks"])
    terminal = dc + df
    reliability = dc / terminal if terminal else float("nan")

    service_rows.append(
        {
            "interval": family,
            "total_task_delta": dt,
            "completed_delta": dc,
            "failed_delta": df,
            "terminal_delta": terminal,
            "service_reliability": reliability,
            "service_reliability_pct": 100 * reliability,
            "expected_experiment_jobs": 1500,
            "matches_expected_job_count": terminal == 1500,
        }
    )

# Overall robustness interval
before = json.loads((ROBUST_DIR / "metrics_before.json").read_text(encoding="utf-8-sig"))
after = json.loads(
    (ROBUST_DIR / "metrics_after_all_robustness.json").read_text(encoding="utf-8-sig")
)
dc = int(after["completed_tasks"]) - int(before["completed_tasks"])
df = int(after["failed_tasks"]) - int(before["failed_tasks"])
dt = int(after["total_tasks"]) - int(before["total_tasks"])
terminal = dc + df
service_rows.append(
    {
        "interval": "all_robustness",
        "total_task_delta": dt,
        "completed_delta": dc,
        "failed_delta": df,
        "terminal_delta": terminal,
        "service_reliability": dc / terminal if terminal else float("nan"),
        "service_reliability_pct": 100 * dc / terminal if terminal else float("nan"),
        "expected_experiment_jobs": 6000,
        "matches_expected_job_count": terminal == 6000,
    }
)

write_csv(OUT_DIR / "table_service_reliability.csv", service_rows)

# ---------------------------------------------------------------------
# Publication-ready figures
# ---------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "The statistical CSVs were created, but matplotlib is not installed.\n"
        "Install it with:\n"
        "  .\\.venv\\Scripts\\python.exe -m pip install matplotlib\n"
        "Then rerun this script."
    ) from exc

# Nominal figure
fig = plt.figure(figsize=(8.5, 5.2))
ax = fig.add_subplot(111)
labels = [r["capability_label"] for r in nominal_summary]
values = [r["success_rate_pct"] for r in nominal_summary]
lower = [
    r["success_rate_pct"] - r["wilson_95_lower_pct"] for r in nominal_summary
]
upper = [
    r["wilson_95_upper_pct"] - r["success_rate_pct"] for r in nominal_summary
]
ax.bar(labels, values)
ax.errorbar(
    range(len(labels)),
    values,
    yerr=[lower, upper],
    fmt="none",
    capsize=4,
)
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 105)
ax.set_title("Held-out nominal policy success (seeds 101–200)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "figure_nominal_success.png", dpi=300)
plt.close(fig)

for family in FAMILY_FILES:
    fig = plt.figure(figsize=(9.5, 5.8))
    ax = fig.add_subplot(111)
    conditions = CONDITION_ORDER[family]
    xlabels = ["Nominal"] + [CONDITION_LABELS[c] for c in conditions]
    xs = list(range(len(xlabels)))

    for cap in CAPABILITIES:
        nominal = next(r for r in nominal_summary if r["capability"] == cap)
        vals = [nominal["success_rate_pct"]]
        for cond in conditions:
            item = next(
                r
                for r in robustness_master
                if r["family"] == family
                and r["condition"] == cond
                and r["capability"] == cap
            )
            vals.append(item["success_rate_pct"])
        ax.plot(xs, vals, marker="o", label=CAPABILITY_LABELS[cap])

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Robustness: {family.replace('_', ' ').title()}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_{family}_success.png", dpi=300)
    plt.close(fig)

# PickAndPlace-only robustness overview
fig = plt.figure(figsize=(11, 6))
ax = fig.add_subplot(111)
x = 0
xticks = []
xlabels = []
for family in FAMILY_FILES:
    nominal = next(
        r for r in nominal_summary if r["capability"] == "pick_and_place"
    )
    if x == 0:
        ax.bar(x, nominal["success_rate_pct"])
        xticks.append(x)
        xlabels.append("Nominal")
        x += 1
    for cond in CONDITION_ORDER[family]:
        item = next(
            r
            for r in robustness_master
            if r["family"] == family
            and r["condition"] == cond
            and r["capability"] == "pick_and_place"
        )
        ax.bar(x, item["success_rate_pct"])
        xticks.append(x)
        xlabels.append(CONDITION_LABELS[cond])
        x += 1

ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, rotation=45, ha="right")
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 105)
ax.set_title("PickAndPlace robustness across deployment perturbations")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "figure_pickandplace_robustness.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------
# Markdown summary for thesis drafting
# ---------------------------------------------------------------------
nominal_lookup = {r["capability"]: r for r in nominal_summary}
pp_rows = [
    r for r in robustness_master if r["capability"] == "pick_and_place"
]

summary_lines = [
    "# Final Thesis Experimental Summary",
    "",
    "## Dataset",
    "",
    "- Held-out nominal policy evaluation: 500 valid policy observations "
    "(5 capabilities × 100 seeds, seeds 101–200).",
    "- Robustness evaluation: 6,000 executions "
    "(4 perturbation families × 3 levels × 5 capabilities × 100 seeds).",
    "- Nominal and perturbed trials are paired by capability and seed.",
    "",
    "## Nominal success",
    "",
    "| Capability | Success | 95% Wilson CI |",
    "|---|---:|---:|",
]
for cap in CAPABILITIES:
    r = nominal_lookup[cap]
    summary_lines.append(
        f"| {r['capability_label']} | {r['success_rate_pct']:.1f}% "
        f"| [{r['wilson_95_lower_pct']:.1f}%, {r['wilson_95_upper_pct']:.1f}%] |"
    )

summary_lines += [
    "",
    "## PickAndPlace robustness",
    "",
    "| Family | Condition | Success | Δ vs nominal |",
    "|---|---|---:|---:|",
]
for family in FAMILY_FILES:
    for cond in CONDITION_ORDER[family]:
        r = next(
            x
            for x in pp_rows
            if x["family"] == family and x["condition"] == cond
        )
        summary_lines.append(
            f"| {family.replace('_', ' ').title()} | "
            f"{CONDITION_LABELS[cond]} | "
            f"{r['success_rate_pct']:.1f}% | "
            f"{r['delta_percentage_points']:+.1f} pp |"
        )

summary_lines += [
    "",
    "## Interpretation guardrails",
    "",
    "- Treat latency in control steps unless the effective control timestep is "
    "separately verified.",
    "- Do not interpret small increases under zero-mean action or observation "
    "noise as evidence that noise improves the policy.",
    "- Report policy outcome separately from RaaS service reliability.",
    "- Execution time includes simulation/rendering/video overhead and should "
    "not be described as pure policy inference latency.",
    "",
    "## Service reliability",
    "",
    "| Interval | Completed | Failed | Reliability | Count check |",
    "|---|---:|---:|---:|---|",
]
for r in service_rows:
    summary_lines.append(
        f"| {r['interval']} | {r['completed_delta']} | {r['failed_delta']} | "
        f"{r['service_reliability_pct']:.3f}% | "
        f"{r['matches_expected_job_count']} |"
    )

summary_lines += [
    "",
    "## Statistical outputs",
    "",
    "- `table_nominal_summary.csv`: nominal success, Wilson intervals, and step/time summaries.",
    "- `table_robustness_master.csv`: all 60 capability-condition robustness summaries.",
    "- `table_paired_mcnemar.csv`: paired nominal-vs-perturbed transitions, exact McNemar p-values, and Holm-adjusted p-values.",
    "- `table_service_reliability.csv`: post-fix RaaS reliability from counter deltas.",
    "- PNG figures are 300 DPI and ready for thesis insertion.",
]

(OUT_DIR / "THESIS_RESULTS_SUMMARY.md").write_text(
    "\n".join(summary_lines), encoding="utf-8"
)

print("\nFinal thesis analysis completed successfully.")
print(f"Output directory: {OUT_DIR}")
print("\nGenerated:")
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name}")
