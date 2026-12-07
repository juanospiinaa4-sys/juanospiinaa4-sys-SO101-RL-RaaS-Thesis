from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMPORTANT_TAGS = [
    "charts/success_rate",
    "charts/best_success",
    "charts/episodic_return",
    "charts/episodic_length",
    "charts/SPS",
    "charts/learning_rate",
    "charts/entropy_coef",
    "charts/bc_coef",
    "charts/hold_frac",
    "losses/policy_loss",
    "losses/value_loss",
    "losses/entropy",
    "losses/bc_loss",
    "losses/approx_kl",
    "losses/clipfrac",
    "charts/nonfinite_updates",
    "pretrain/bc_loss",
    "eval/success_rate",
    "eval/return",
    "eval/ep_len",
]

PLOT_SPECS = {
    "charts/success_rate": ("01_training_success_rate.png", "Training success rate", "Success rate", True),
    "charts/episodic_return": ("02_episodic_return.png", "Episodic return", "Episodic return", False),
    "eval/success_rate": ("03_mujoco_validation_success.png", "Deterministic MuJoCo validation success", "Validation success rate", True),
    "eval/return": ("04_mujoco_validation_return.png", "Deterministic MuJoCo validation return", "Validation return", False),
    "losses/bc_loss": ("05_bc_loss.png", "Behavior-cloning loss during PPO", "BC loss", False),
    "pretrain/bc_loss": ("06_bc_pretraining_loss.png", "Behavior-cloning pretraining loss", "BC pretraining loss", False),
    "losses/policy_loss": ("07_policy_loss.png", "PPO policy loss", "Policy loss", False),
    "losses/value_loss": ("08_value_loss.png", "PPO value loss", "Value loss", False),
    "charts/entropy_coef": ("09_entropy_coefficient.png", "Entropy coefficient", "Entropy coefficient", False),
    "charts/learning_rate": ("10_learning_rate.png", "Learning-rate schedule", "Learning rate", False),
    "charts/SPS": ("11_training_throughput.png", "GPU training throughput", "Steps per second", False),
    "charts/bc_coef": ("12_bc_coefficient.png", "BC regularization coefficient", "BC coefficient", False),
}

THRESHOLDS = [0.50, 0.80, 0.90, 0.95]


@dataclass
class RunInfo:
    path: Path
    env_id: str
    method: str
    seed: int
    token: str
    max_step: int
    budget_m: int
    modified: float


def parse_run_name(name: str):
    parts = name.split("__")
    if len(parts) < 4:
        return None
    try:
        seed = int(parts[2])
    except ValueError:
        return None
    return parts[0], parts[1], seed, "__".join(parts[3:])


def load_ea(run_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def max_tb_step(run_dir: Path) -> int:
    try:
        ea = load_ea(run_dir)
    except Exception:
        return 0
    tags = ea.Tags().get("scalars", [])
    preferred = [
        "charts/success_rate",
        "charts/learning_rate",
        "charts/SPS",
        "charts/episodic_return",
        "losses/policy_loss",
    ]
    max_step = 0
    for tag in preferred + [t for t in tags if t not in preferred]:
        if tag not in tags:
            continue
        events = ea.Scalars(tag)
        if events:
            max_step = max(max_step, max(int(e.step) for e in events))
    return max_step


def nominal_budget_m(step: int) -> int:
    return max(1, int(round(step / 1_000_000)))


def discover_runs(runs_dir: Path, min_steps: int, envs, methods):
    result = []
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or not list(d.glob("events.out.tfevents.*")):
            continue
        parsed = parse_run_name(d.name)
        if parsed is None:
            continue
        env_id, method, seed, token = parsed
        if envs and env_id not in envs:
            continue
        if methods and method not in methods:
            continue
        step = max_tb_step(d)
        if step < min_steps:
            continue
        result.append(
            RunInfo(d, env_id, method, seed, token, step, nominal_budget_m(step), d.stat().st_mtime)
        )
    return result


def select_groups(runs, min_seeds: int, budget_mode: str):
    grouped = {}
    for r in runs:
        grouped.setdefault((r.env_id, r.method, r.budget_m), []).append(r)

    selected = {}
    for key, candidates in grouped.items():
        per_seed = {}
        for r in candidates:
            old = per_seed.get(r.seed)
            if old is None or (r.max_step, r.modified) > (old.max_step, old.modified):
                per_seed[r.seed] = r
        group = sorted(per_seed.values(), key=lambda x: x.seed)
        if len(group) >= min_seeds:
            selected[key] = group

    if budget_mode == "latest":
        newest = {}
        for (env, method, budget), group in selected.items():
            k = (env, method)
            if k not in newest or budget > newest[k][0]:
                newest[k] = (budget, group)
        selected = {(env, method, b): g for (env, method), (b, g) in newest.items()}

    return dict(sorted(selected.items()))


def scalar_series(run_dir: Path):
    ea = load_ea(run_dir)
    tags = set(ea.Tags().get("scalars", []))
    out = {}
    for tag in IMPORTANT_TAGS:
        if tag not in tags:
            continue
        events = ea.Scalars(tag)
        if not events:
            continue
        unique = {}
        for e in events:
            if math.isfinite(float(e.value)):
                unique[float(e.step)] = float(e.value)
        if not unique:
            continue
        xs = np.asarray(sorted(unique), dtype=float)
        ys = np.asarray([unique[x] for x in xs], dtype=float)
        out[tag] = (xs, ys)
    return out


def first_step(series, threshold):
    if series is None:
        return math.nan
    x, y = series
    idx = np.flatnonzero(y >= threshold)
    return float(x[idx[0]]) if idx.size else math.nan


def last(series):
    return float(series[1][-1]) if series is not None and len(series[1]) else math.nan


def maximum(series):
    return float(np.max(series[1])) if series is not None and len(series[1]) else math.nan


def tail_mean(series, fraction=0.10):
    if series is None or not len(series[1]):
        return math.nan
    y = series[1]
    n = max(1, int(math.ceil(len(y) * fraction)))
    return float(np.mean(y[-n:]))


def normalized_auc(series):
    if series is None or len(series[0]) < 2:
        return math.nan
    x, y = series
    span = x[-1] - x[0]
    if span <= 0:
        return math.nan
    return float(np.trapezoid(y, x) / span)


def stats(values):
    a = np.asarray([float(v) for v in values if np.isfinite(float(v))], dtype=float)
    if not len(a):
        return {k: math.nan for k in ["mean", "sd", "median", "min", "max", "ci95_low", "ci95_high"]} | {"n": 0}
    mean = float(a.mean())
    result = {
        "n": len(a),
        "mean": mean,
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }
    if len(a) > 1:
        sd = float(a.std(ddof=1))
        try:
            from scipy.stats import t
            crit = float(t.ppf(0.975, len(a) - 1))
        except Exception:
            crit = 1.96
        half = crit * sd / math.sqrt(len(a))
        result.update(sd=sd, ci95_low=mean-half, ci95_high=mean+half)
    else:
        result.update(sd=math.nan, ci95_low=math.nan, ci95_high=math.nan)
    return result


def aggregate_curve(seed_curves, points: int, band: str):
    if not seed_curves:
        return None
    curves = list(seed_curves.values())
    start = max(float(x[0]) for x, _ in curves)
    end = min(float(x[-1]) for x, _ in curves)
    if end <= start:
        return None
    grid = np.linspace(start, end, points)
    mat = np.vstack([np.interp(grid, x, y) for x, y in curves])
    mean = mat.mean(axis=0)
    if len(mat) > 1:
        sd = mat.std(axis=0, ddof=1)
        if band == "sd":
            low, high = mean - sd, mean + sd
        else:
            try:
                from scipy.stats import t
                crit = float(t.ppf(0.975, len(mat)-1))
            except Exception:
                crit = 1.96
            half = crit * sd / math.sqrt(len(mat))
            low, high = mean-half, mean+half
    else:
        sd = np.zeros_like(mean)
        low = high = mean.copy()
    return {"step": grid, "mean": mean, "sd": sd, "low": low, "high": high, "n": len(mat)}


def save_plot(agg, path, title, ylabel, percent, band, seed_curves, show_seeds):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    if show_seeds:
        for seed, (x, y) in sorted(seed_curves.items()):
            ax.plot(x, y, linewidth=0.8, alpha=0.20, label=f"Seed {seed}")
    ax.plot(agg["step"], agg["mean"], linewidth=2.2, label="Mean")
    ax.fill_between(
        agg["step"], agg["low"], agg["high"], alpha=0.22,
        label="95% CI" if band == "ci95" else "±1 SD"
    )
    ax.set_title(title)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_curve_csv(path, agg):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "mean", "sd", "band_low", "band_high", "n_seeds"])
        for i in range(len(agg["step"])):
            w.writerow([
                agg["step"][i], agg["mean"][i], agg["sd"][i],
                agg["low"][i], agg["high"][i], agg["n"]
            ])


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def pct(v):
    return "—" if not np.isfinite(v) else f"{100*v:.2f}%"


def stepfmt(v):
    return "—" if not np.isfinite(v) else f"{int(round(v)):,}"


def num(v, d=2):
    return "—" if not np.isfinite(v) else f"{v:.{d}f}"


def interpretation(rows, tags):
    notes = []
    final = stats([r["final_training_success"] for r in rows])
    best = stats([r["best_training_success"] for r in rows])
    n = len(rows)
    reach90 = sum(np.isfinite(r["best_training_success"]) and r["best_training_success"] >= 0.90 for r in rows)
    reach95 = sum(np.isfinite(r["best_training_success"]) and r["best_training_success"] >= 0.95 for r in rows)
    notes.append(f"{reach90}/{n} seeds reached at least 90% training success; {reach95}/{n} reached at least 95%.")
    if np.isfinite(final["sd"]):
        if final["sd"] >= 0.15:
            notes.append("Across-seed variability is high (final-success SD ≥ 15 percentage points), indicating seed-sensitive convergence.")
        elif final["sd"] <= 0.05 and final["mean"] >= 0.90:
            notes.append("Final training success is high and highly consistent across seeds (SD ≤ 5 percentage points).")
    drops = [r["best_training_success"] - r["final_training_success"] for r in rows if np.isfinite(r["best_training_success"]) and np.isfinite(r["final_training_success"])]
    if drops and np.mean(drops) >= 0.08:
        notes.append("There is a notable average drop from peak to final success, suggesting late-training instability or checkpoint-selection sensitivity.")
    s90 = [r["step_to_90pct"] for r in rows if np.isfinite(r["step_to_90pct"])]
    if s90:
        notes.append(f"Median step to 90% success among converged seeds: {int(np.median(s90)):,}.")
    if "eval/success_rate" in tags:
        v = stats([r["best_validation_success"] for r in rows])
        if v["n"]:
            notes.append(f"Mean per-seed maximum deterministic MuJoCo validation success: {100*v['mean']:.1f}%.")
    if best["mean"] < 0.50:
        notes.append("The task was not reliably solved in training, so simulator transfer should not be treated as the primary bottleneck for this group.")
    return notes


def analyze_group(key, runs, out_root, points, band, show_seeds):
    env, method, budget = key
    name = safe(f"{env}__{method}__{budget}M")
    root = out_root / name
    plots = root / "plots"
    curves = root / "curve_data"
    plots.mkdir(parents=True, exist_ok=True)
    curves.mkdir(parents=True, exist_ok=True)

    print(f"[analyze] {env} | {method} | {budget}M | seeds={[r.seed for r in runs]}")
    all_series = {}
    rows = []

    for r in runs:
        s = scalar_series(r.path)
        all_series[r.seed] = s
        success = s.get("charts/success_rate")
        best_series = s.get("charts/best_success")
        eval_success = s.get("eval/success_rate")
        best_train = maximum(best_series)
        if not np.isfinite(best_train):
            best_train = maximum(success)
        rows.append({
            "environment": env,
            "method": method,
            "budget_m": budget,
            "seed": r.seed,
            "run_directory": r.path.name,
            "max_tensorboard_step": r.max_step,
            "best_training_success": best_train,
            "final_training_success": last(success),
            "late_training_success": tail_mean(success, 0.10),
            "training_success_auc": normalized_auc(success),
            "step_to_50pct": first_step(success, 0.50),
            "step_to_80pct": first_step(success, 0.80),
            "step_to_90pct": first_step(success, 0.90),
            "step_to_95pct": first_step(success, 0.95),
            "final_episodic_return": last(s.get("charts/episodic_return")),
            "late_mean_sps": tail_mean(s.get("charts/SPS"), 0.25),
            "final_learning_rate": last(s.get("charts/learning_rate")),
            "final_entropy_coef": last(s.get("charts/entropy_coef")),
            "final_bc_coef": last(s.get("charts/bc_coef")),
            "final_policy_loss": last(s.get("losses/policy_loss")),
            "final_value_loss": last(s.get("losses/value_loss")),
            "final_bc_loss": last(s.get("losses/bc_loss")),
            "final_pretrain_bc_loss": last(s.get("pretrain/bc_loss")),
            "best_validation_success": maximum(eval_success),
            "final_validation_success": last(eval_success),
            "final_validation_return": last(s.get("eval/return")),
            "max_nonfinite_updates": maximum(s.get("charts/nonfinite_updates")),
        })

    with (root / "per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    available = set()
    for tag, (filename, title, ylabel, percent) in PLOT_SPECS.items():
        seed_curves = {seed: ss[tag] for seed, ss in all_series.items() if tag in ss}
        if not seed_curves:
            continue
        agg = aggregate_curve(seed_curves, points, band)
        if agg is None:
            continue
        available.add(tag)
        save_plot(
            agg, plots / filename,
            f"{env} — {method} — {budget}M — {title}",
            ylabel, percent, band, seed_curves, show_seeds
        )
        write_curve_csv(curves / f"{Path(filename).stem}.csv", agg)

    fields = [
        "best_training_success", "final_training_success", "late_training_success",
        "training_success_auc", "step_to_50pct", "step_to_80pct", "step_to_90pct",
        "step_to_95pct", "final_episodic_return", "late_mean_sps",
        "best_validation_success", "final_validation_success", "final_validation_return",
    ]
    aggstats = {field: stats([r[field] for r in rows]) for field in fields}

    summary = {
        "environment": env,
        "method": method,
        "budget_m": budget,
        "n_seeds": len(rows),
        "seeds": ",".join(str(r["seed"]) for r in rows),
        "mean_best_training_success": aggstats["best_training_success"]["mean"],
        "sd_best_training_success": aggstats["best_training_success"]["sd"],
        "mean_final_training_success": aggstats["final_training_success"]["mean"],
        "sd_final_training_success": aggstats["final_training_success"]["sd"],
        "ci95_low_final_training_success": aggstats["final_training_success"]["ci95_low"],
        "ci95_high_final_training_success": aggstats["final_training_success"]["ci95_high"],
        "median_step_to_90pct": aggstats["step_to_90pct"]["median"],
        "median_step_to_95pct": aggstats["step_to_95pct"]["median"],
        "mean_final_return": aggstats["final_episodic_return"]["mean"],
        "mean_sps": aggstats["late_mean_sps"]["mean"],
        "mean_best_validation_success": aggstats["best_validation_success"]["mean"],
        "sd_best_validation_success": aggstats["best_validation_success"]["sd"],
    }

    lines = [
        f"# {env} — {method} — {budget}M", "",
        f"Seeds analyzed: **{', '.join(str(r['seed']) for r in rows)}**", "",
        "## Core statistics", "",
        "| Metric | Mean | SD | 95% CI / median |",
        "|---|---:|---:|---:|",
        f"| Best training success | {pct(aggstats['best_training_success']['mean'])} | {pct(aggstats['best_training_success']['sd'])} | {pct(aggstats['best_training_success']['ci95_low'])} – {pct(aggstats['best_training_success']['ci95_high'])} |",
        f"| Final training success | {pct(aggstats['final_training_success']['mean'])} | {pct(aggstats['final_training_success']['sd'])} | {pct(aggstats['final_training_success']['ci95_low'])} – {pct(aggstats['final_training_success']['ci95_high'])} |",
        f"| Final episodic return | {num(aggstats['final_episodic_return']['mean'])} | {num(aggstats['final_episodic_return']['sd'])} | — |",
        f"| Late throughput (SPS) | {num(aggstats['late_mean_sps']['mean'],0)} | {num(aggstats['late_mean_sps']['sd'],0)} | — |",
        f"| Step to 90% | — | — | median {stepfmt(aggstats['step_to_90pct']['median'])} |",
        f"| Step to 95% | — | — | median {stepfmt(aggstats['step_to_95pct']['median'])} |",
        "", "## Per-seed results", "",
        "| Seed | Best success | Final success | 50% step | 80% step | 90% step | 95% step | Best MuJoCo validation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {pct(r['best_training_success'])} | {pct(r['final_training_success'])} | "
            f"{stepfmt(r['step_to_50pct'])} | {stepfmt(r['step_to_80pct'])} | {stepfmt(r['step_to_90pct'])} | "
            f"{stepfmt(r['step_to_95pct'])} | {pct(r['best_validation_success'])} |"
        )
    lines += ["", "## Automated interpretation", ""]
    for note in interpretation(rows, available):
        lines.append(f"- {note}")
    lines += [
        "", "## Figures", "",
        f"All learning-curve figures show the **mean across seeds** with a shaded **{'95% confidence interval' if band == 'ci95' else '±1 standard deviation'}** region.", ""
    ]
    for tag, (filename, title, _, _) in PLOT_SPECS.items():
        if tag in available:
            lines.append(f"- `{filename}` — {title}")
    lines += ["", "Exact plotted values are stored under `curve_data/`."]
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def cross_plot(rows, out):
    if not rows:
        return
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    labels = [f"{r['environment']}\n{r['method']} {r['budget_m']}M" for r in rows]
    means = np.asarray([r["mean_final_training_success"] for r in rows], dtype=float)
    sds = np.asarray([r["sd_final_training_success"] if np.isfinite(r["sd_final_training_success"]) else 0.0 for r in rows])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, 1.5*len(labels)), 5.3))
    ax.bar(x, means, yerr=sds, capsize=4)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Final training success")
    ax.set_title("Cross-environment final training success (mean ± SD)")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "cross_environment_final_success.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_master(out, rows, band):
    lines = [
        "# SO101-Nexus TensorBoard Thesis Analysis", "",
        "Generated directly from TensorBoard scalar event files.", "",
        f"Shaded learning-curve regions: **{'95% confidence interval of the seed mean' if band == 'ci95' else '±1 standard deviation'}**.", "",
        "## Cross-environment / cross-budget summary", "",
        "| Environment | Method | Budget | Seeds | Best train mean | Final train mean | SD final | Median step to 90% | Best MuJoCo val mean |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['environment']} | {r['method']} | {r['budget_m']}M | {r['n_seeds']} | "
            f"{pct(r['mean_best_training_success'])} | {pct(r['mean_final_training_success'])} | "
            f"{pct(r['sd_final_training_success'])} | {stepfmt(r['median_step_to_90pct'])} | "
            f"{pct(r['mean_best_validation_success'])} |"
        )
    lines += [
        "", "## Interpretation guide", "",
        "- Solid line: mean across independent seeds.",
        "- Shaded region: uncertainty across seeds.",
        "- Narrow shadow: reproducible learning trajectories.",
        "- Wide shadow: seed-sensitive optimization or different convergence times.",
        "- Training success and MuJoCo validation are kept separate.",
        "", "## Detailed experiment reports", ""
    ]
    for r in rows:
        group = safe(f"{r['environment']}__{r['method']}__{r['budget_m']}M")
        lines.append(f"- `{group}/analysis.md`")
    (out / "THESIS_TENSORBOARD_ANALYSIS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="SO101-Nexus multi-seed TensorBoard thesis analyzer")
    p.add_argument("--runs-dir", default="./runs")
    p.add_argument("--output-dir", default="./tensorboard_thesis_analysis")
    p.add_argument("--envs", nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--min-steps", type=int, default=1_000_000)
    p.add_argument("--min-seeds", type=int, default=2)
    p.add_argument("--budget-mode", choices=["all", "latest"], default="all")
    p.add_argument("--band", choices=["ci95", "sd"], default="ci95")
    p.add_argument("--points", type=int, default=400)
    p.add_argument("--show-seeds", action="store_true")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(
        runs_dir, args.min_steps,
        set(args.envs) if args.envs else None,
        set(args.methods) if args.methods else None,
    )
    print(f"[scan] {len(runs)} candidate runs after filters")
    groups = select_groups(runs, args.min_seeds, args.budget_mode)
    if not groups:
        raise RuntimeError("No qualifying multi-seed groups found. Check --runs-dir, --min-steps, or --min-seeds.")

    print("[groups]")
    for (env, method, budget), group in groups.items():
        print(f"  {env:24s} {method:8s} {budget:>3}M seeds={[r.seed for r in group]}")

    summaries = []
    for key, group in groups.items():
        summaries.append(analyze_group(key, group, out, args.points, args.band, args.show_seeds))

    with (out / "cross_environment_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader(); w.writerows(summaries)

    cross_plot(summaries, out)
    write_master(out, summaries, args.band)

    print("\n[DONE]")
    print(f"Master report: {out / 'THESIS_TENSORBOARD_ANALYSIS.md'}")
    print(f"Summary CSV:   {out / 'cross_environment_summary.csv'}")
    print(f"Results:       {out}")


if __name__ == "__main__":
    main()
