from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Task recipes
# ---------------------------------------------------------------------------
# These recipes intentionally differ by environment.
# - Touch / LookAt / Move: solved PPO baselines in SO101-Nexus README.
# - PickLift: BC+PPO at 5M is the thesis-efficient configuration used here.
# - PickAndPlace: validated upstream BC+PPO recipe.
# - StackCube: registered in the repo but has no validated upstream baseline.
#
# "default_enabled" controls the recommended "core" campaign.
# "validated_enabled" adds the long validated PickAndPlace experiment.
# "experimental_enabled" additionally attempts StackCube with PPO.

RECIPES: dict[str, dict[str, Any]] = {
    "WarpTouch-v1": {
        "trainer": "ppo",
        "exp_name": "ppo",
        "total_timesteps": 5_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3, 4, 5],
        "default_enabled": True,
        "validated_enabled": True,
        "experimental_enabled": True,
        "status": "upstream-solved",
    },
    "WarpLookAt-v1": {
        "trainer": "ppo",
        "exp_name": "ppo",
        "total_timesteps": 5_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3, 4, 5],
        "default_enabled": True,
        "validated_enabled": True,
        "experimental_enabled": True,
        "status": "upstream-solved",
    },
    "WarpMove-v1": {
        "trainer": "ppo",
        "exp_name": "ppo",
        "total_timesteps": 5_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3, 4, 5],
        "default_enabled": True,
        "validated_enabled": True,
        "experimental_enabled": True,
        "status": "upstream-solved",
    },
    "WarpPickLift-v1": {
        "trainer": "bc_ppo",
        "exp_name": "bc_ppo",
        "total_timesteps": 5_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3, 4, 5],
        "demo_repo": "johnsutor/MuJoCoPickLift-v1",
        "bc_coef": 0.1,
        "bc_pretrain_updates": 2000,
        "train_eval_freq": 50,
        "train_eval_episodes": 20,
        # SO101_BEST_EVAL_CAMPAIGN_V2
        "default_enabled": True,
        "validated_enabled": True,
        "experimental_enabled": True,
        "status": "thesis-efficient-bc-ppo",
    },
    "WarpPickAndPlace-v1": {
        "trainer": "bc_ppo",
        "exp_name": "bc_ppo",
        "total_timesteps": 160_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3],
        "demo_repo": "johnsutor/MuJoCoPickAndPlace-v1",
        "bc_coef": 0.1,
        "bc_pretrain_updates": 2000,
        "success_bonus": 50.0,
        "anneal_timesteps": 80_000_000,
        "lr_min_frac": 0.1,
        "default_enabled": False,
        "validated_enabled": True,
        "experimental_enabled": True,
        "status": "upstream-validated-long",
    },
    "WarpStackCube-v1": {
        "trainer": "ppo",
        "exp_name": "ppo",
        "total_timesteps": 5_000_000,
        "num_envs": 1024,
        "num_steps": 16,
        "episode_length": 512,
        "default_seeds": [1, 2, 3],
        "default_enabled": False,
        "validated_enabled": False,
        "experimental_enabled": True,
        "status": "experimental-no-upstream-baseline",
    },
}

SCALAR_TAGS = [
    "charts/success_rate",
    "charts/best_success",
    "charts/episodic_return",
    "charts/episodic_length",
    "charts/SPS",
    "charts/learning_rate",
    "charts/entropy_coef",
    "charts/bc_coef",
    "charts/nonfinite_updates",
    "losses/policy_loss",
    "losses/value_loss",
    "losses/entropy",
    "losses/bc_loss",
    "losses/approx_kl",
    "losses/clipfrac",
    "pretrain/bc_loss",
]

THRESHOLDS = (0.50, 0.80, 0.90, 0.95)


def root_path(value: str | Path) -> Path:
    root = Path(value).expanduser().resolve()
    needed = [
        root / "examples" / "ppo_warp.py",
        root / "examples" / "bc_ppo_warp.py",
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError("SO101-Nexus repository files missing:\n" + "\n".join(missing))
    return root


def campaign_root(root: Path) -> Path:
    p = root / "thesis_campaign_results"
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_slug(env_id: str) -> str:
    return env_id.replace("Warp", "").replace("-v1", "")


def env_out(root: Path, env_id: str) -> Path:
    p = campaign_root(root) / env_slug(env_id)
    for sub in ("", "logs", "plots", "videos"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def expected_step(total_timesteps: int, num_envs: int, num_steps: int) -> int:
    batch = num_envs * num_steps
    return (total_timesteps // batch) * batch


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None


def checkpoint_info(run_dir: Path) -> dict[str, Any]:
    out = {
        "final_step": None,
        "final_success": None,
        "best_step": None,
        "best_success": None,
    }
    for filename, prefix in (("agent.pt", "final"), ("best_agent.pt", "best")):
        p = run_dir / filename
        if not p.exists():
            continue
        ckpt = load_checkpoint(p)
        if ckpt is None:
            continue
        out[f"{prefix}_step"] = int(ckpt.get("step", 0))
        out[f"{prefix}_success"] = float(ckpt.get("success", float("nan")))
    return out


def run_candidates(root: Path, env_id: str, exp_name: str, seed: int) -> list[Path]:
    p = root / "runs"
    if not p.exists():
        return []
    prefix = f"{env_id}__{exp_name}__{seed}__"
    return sorted(
        [x for x in p.iterdir() if x.is_dir() and x.name.startswith(prefix)],
        key=lambda x: x.stat().st_mtime,
    )


def find_complete_run(
    root: Path,
    env_id: str,
    exp_name: str,
    seed: int,
    target_step: int,
) -> tuple[Path, dict[str, Any]] | None:
    valid = []
    for p in run_candidates(root, env_id, exp_name, seed):
        info = checkpoint_info(p)
        if info["final_step"] is not None and int(info["final_step"]) >= target_step:
            valid.append((p, info))
    return valid[-1] if valid else None


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def dump_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_file(root: Path, env_id: str) -> Path:
    return env_out(root, env_id) / "manifest.json"


def tee_process(cmd: list[str], cwd: Path, log_file: Path) -> int:
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "wgl" if os.name == "nt" else "egl")
    with log_file.open("w", encoding="utf-8", errors="replace") as log:
        text = subprocess.list2cmdline(cmd)
        print(f"[command] {text}")
        log.write("COMMAND:\n" + text + "\n\n")
        log.flush()
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            process.terminate()
            raise
        return process.wait()


def selected_envs(profile: str, explicit: list[str] | None) -> list[str]:
    if explicit:
        bad = [e for e in explicit if e not in RECIPES]
        if bad:
            raise ValueError(f"Unknown environment(s): {bad}. Available: {list(RECIPES)}")
        return explicit
    key = {
        "core": "default_enabled",
        "validated": "validated_enabled",
        "experimental": "experimental_enabled",
    }[profile]
    return [env for env, r in RECIPES.items() if r.get(key, False)]


def parse_overrides(items: list[str] | None) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override must be ENV=INTEGER, got {item!r}")
        env, raw = item.split("=", 1)
        if env not in RECIPES:
            raise ValueError(f"Unknown environment in override: {env}")
        result[env] = int(raw.replace("_", ""))
    return result


def effective_recipe(
    env_id: str,
    global_seeds: list[int] | None,
    steps_overrides: dict[str, int],
    envs_override: int | None,
) -> dict[str, Any]:
    r = dict(RECIPES[env_id])
    r["seeds"] = list(global_seeds) if global_seeds else list(r["default_seeds"])
    if env_id in steps_overrides:
        r["total_timesteps"] = steps_overrides[env_id]
    if envs_override is not None:
        r["num_envs"] = envs_override
    return r


def make_train_command(root: Path, env_id: str, seed: int, r: dict[str, Any]) -> list[str]:
    trainer_script = "bc_ppo_warp.py" if r["trainer"] == "bc_ppo" else "ppo_warp.py"
    cmd = [
        sys.executable,
        str(root / "examples" / trainer_script),
        "--env-id", env_id,
        "--exp-name", r["exp_name"],
        "--seed", str(seed),
        "--num-envs", str(r["num_envs"]),
        "--num-steps", str(r["num_steps"]),
        "--total-timesteps", str(r["total_timesteps"]),
        "--episode-length", str(r["episode_length"]),
        "--no-capture-video",
        "--eval-freq", str(r.get("train_eval_freq", 0)),
        "--eval-episodes", str(r.get("train_eval_episodes", 5)),
    ]
    if r["trainer"] == "bc_ppo":
        cmd += [
            "--demo-repo", r["demo_repo"],
            "--bc-coef", str(r.get("bc_coef", 0.1)),
            "--bc-pretrain-updates", str(r.get("bc_pretrain_updates", 2000)),
        ]
        if r.get("success_bonus", 0):
            cmd += ["--success-bonus", str(r["success_bonus"])]
        if r.get("anneal_timesteps", 0):
            cmd += ["--anneal-timesteps", str(r["anneal_timesteps"])]
        if r.get("lr_min_frac", 0):
            cmd += ["--lr-min-frac", str(r["lr_min_frac"])]
    return cmd


def run_environment(
    root: Path,
    env_id: str,
    recipe: dict[str, Any],
    force: bool,
    stop_on_error: bool,
) -> None:
    output = env_out(root, env_id)
    mp = manifest_file(root, env_id)
    target = expected_step(recipe["total_timesteps"], recipe["num_envs"], recipe["num_steps"])
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env_id": env_id,
        "recipe": recipe,
        "target_step": target,
        "runs": {},
    }
    if mp.exists():
        try:
            old = load_json(mp)
            manifest["created_at"] = old.get("created_at", manifest["created_at"])
            manifest["runs"].update(old.get("runs", {}))
        except Exception:
            pass

    print("\n" + "=" * 86)
    print(f"ENVIRONMENT: {env_id}")
    print(f"METHOD: {recipe['trainer']} | STATUS: {recipe['status']}")
    print(
        f"SEEDS: {recipe['seeds']} | NUM_ENVS: {recipe['num_envs']} | "
        f"TIMESTEPS/SEED: {recipe['total_timesteps']:,}"
    )
    print("=" * 86)

    for seed in recipe["seeds"]:
        print(f"\n--- {env_id} / seed {seed} ---")
        if not force:
            complete = find_complete_run(
                root, env_id, recipe["exp_name"], seed, target
            )
            if complete is not None:
                run_dir, info = complete
                print(
                    f"[reuse] {run_dir.name} | step={info['final_step']:,} | "
                    f"best={info['best_success']:.3f} | final={info['final_success']:.3f}"
                )
                manifest["runs"][str(seed)] = {
                    "status": "reused",
                    "run_dir": rel(run_dir, root),
                    **info,
                }
                dump_json(mp, manifest)
                continue

        before = {
            p.resolve() for p in run_candidates(root, env_id, recipe["exp_name"], seed)
        }
        log = output / "logs" / f"seed_{seed}.log"
        cmd = make_train_command(root, env_id, seed, recipe)
        rc = tee_process(cmd, root, log)
        after = run_candidates(root, env_id, recipe["exp_name"], seed)
        new = [p for p in after if p.resolve() not in before]
        run_dir = new[-1] if new else (after[-1] if after else None)

        record: dict[str, Any] = {
            "status": "completed" if rc == 0 else "failed",
            "return_code": rc,
            "log_path": rel(log, root),
            "run_dir": rel(run_dir, root) if run_dir else None,
        }
        if run_dir:
            record.update(checkpoint_info(run_dir))
        manifest["runs"][str(seed)] = record
        dump_json(mp, manifest)

        if rc != 0:
            print(f"[failure] {env_id} seed {seed} returned {rc}")
            if stop_on_error:
                raise RuntimeError(f"{env_id} seed {seed} failed")


def train_campaign(args: argparse.Namespace) -> None:
    root = root_path(args.repo_root)
    environments = selected_envs(args.profile, args.envs)
    steps_overrides = parse_overrides(args.steps)
    print_campaign_plan(args, environments, steps_overrides)
    for env_id in environments:
        recipe = effective_recipe(env_id, args.seeds, steps_overrides, args.num_envs)
        run_environment(root, env_id, recipe, args.force, args.stop_on_error)


# ---------------------------------------------------------------------------
# TensorBoard analysis
# ---------------------------------------------------------------------------

def read_scalars(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    present = set(ea.Tags().get("scalars", []))
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag in SCALAR_TAGS:
        if tag not in present:
            continue
        events = ea.Scalars(tag)
        if not events:
            continue
        x = np.asarray([e.step for e in events], dtype=float)
        y = np.asarray([e.value for e in events], dtype=float)
        good = np.isfinite(x) & np.isfinite(y)
        if good.any():
            result[tag] = (x[good], y[good])
    return result


def last(series) -> float:
    return float(series[1][-1]) if series is not None and len(series[1]) else math.nan


def maximum(series) -> float:
    return float(np.max(series[1])) if series is not None and len(series[1]) else math.nan


def first_threshold(series, threshold: float) -> float:
    if series is None:
        return math.nan
    idx = np.flatnonzero(series[1] >= threshold)
    return float(series[0][idx[0]]) if idx.size else math.nan


def late_mean(series, fraction: float = 0.25) -> float:
    if series is None or not len(series[1]):
        return math.nan
    y = series[1]
    start = max(0, int(len(y) * (1 - fraction)))
    return float(np.mean(y[start:]))


def summary_stats(values: list[float]) -> dict[str, float]:
    a = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if not len(a):
        return {"n": 0, "mean": math.nan, "sd": math.nan, "low": math.nan, "high": math.nan}
    mean = float(a.mean())
    if len(a) == 1:
        return {"n": 1, "mean": mean, "sd": math.nan, "low": math.nan, "high": math.nan}
    sd = float(a.std(ddof=1))
    try:
        from scipy.stats import t
        critical = float(t.ppf(0.975, len(a) - 1))
    except Exception:
        critical = 1.96
    half = critical * sd / math.sqrt(len(a))
    return {"n": len(a), "mean": mean, "sd": sd, "low": mean-half, "high": mean+half}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def aggregate_curves(series_by_seed, tag: str, points: int = 300):
    curves = [d[tag] for d in series_by_seed.values() if tag in d]
    if not curves:
        return None
    start = max(float(x[0][0]) for x in curves)
    end = min(float(x[0][-1]) for x in curves)
    if end <= start:
        return None
    grid = np.linspace(start, end, points)
    mat = np.vstack([np.interp(grid, x, y) for x, y in curves])
    mean = mat.mean(axis=0)
    if len(curves) > 1:
        sd = mat.std(axis=0, ddof=1)
        try:
            from scipy.stats import t
            critical = float(t.ppf(0.975, len(curves)-1))
        except Exception:
            critical = 1.96
        half = critical * sd / math.sqrt(len(curves))
    else:
        sd = np.full_like(mean, np.nan)
        half = np.full_like(mean, np.nan)
    return grid, mean, sd, mean-half, mean+half


def save_plot(path: Path, aggregate, title: str, ylabel: str, percent: bool = False):
    import matplotlib.pyplot as plt
    x, mean, sd, low, high = aggregate
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(x, mean, linewidth=2, label="Mean across seeds")
    if np.isfinite(low).any():
        ax.fill_between(x, low, high, alpha=0.2, label="95% CI")
    ax.set_title(title)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if percent:
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_environment(root: Path, env_id: str) -> dict[str, Any] | None:
    mp = manifest_file(root, env_id)
    if not mp.exists():
        print(f"[analysis] no manifest for {env_id}; skipping")
        return None
    manifest = load_json(mp)
    output = env_out(root, env_id)
    rows: list[dict[str, Any]] = []
    series_by_seed = {}

    for seed_text, rec in sorted(manifest["runs"].items(), key=lambda x: int(x[0])):
        if not rec.get("run_dir"):
            continue
        seed = int(seed_text)
        run_dir = Path(rec["run_dir"])
        if not run_dir.is_absolute():
            run_dir = root / run_dir
        if not run_dir.exists():
            continue
        s = read_scalars(run_dir)
        series_by_seed[seed] = s
        ck = checkpoint_info(run_dir)
        success = s.get("charts/success_rate")
        row = {
            "environment": env_id,
            "method": manifest["recipe"]["trainer"],
            "seed": seed,
            "run": run_dir.name,
            "best_training_success": (
                ck["best_success"] if ck["best_success"] is not None
                else maximum(s.get("charts/best_success") or success)
            ),
            "final_training_success": (
                ck["final_success"] if ck["final_success"] is not None
                else last(success)
            ),
            "step_to_50pct": first_threshold(success, 0.50),
            "step_to_80pct": first_threshold(success, 0.80),
            "step_to_90pct": first_threshold(success, 0.90),
            "step_to_95pct": first_threshold(success, 0.95),
            "final_return": last(s.get("charts/episodic_return")),
            "late_mean_sps": late_mean(s.get("charts/SPS")),
            "final_entropy_coef": last(s.get("charts/entropy_coef")),
            "final_bc_coef": last(s.get("charts/bc_coef")),
        }
        rows.append(row)

    if not rows:
        return None

    write_csv(output / "training_seed_summary.csv", rows)

    specs = {
        "charts/success_rate": ("Success rate", f"{env_id}: training success across seeds", True, "success_rate.png"),
        "charts/episodic_return": ("Episodic return", f"{env_id}: episodic return across seeds", False, "episodic_return.png"),
        "charts/SPS": ("Steps per second", f"{env_id}: GPU throughput across seeds", False, "throughput_sps.png"),
        "losses/policy_loss": ("Policy loss", f"{env_id}: PPO policy loss", False, "policy_loss.png"),
        "losses/value_loss": ("Value loss", f"{env_id}: PPO value loss", False, "value_loss.png"),
    }
    if manifest["recipe"]["trainer"] == "bc_ppo":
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
    for tag, (ylabel, title, pct, filename) in specs.items():
        agg = aggregate_curves(series_by_seed, tag)
        if agg is not None:
            save_plot(output / "plots" / filename, agg, title, ylabel, pct)

    best = summary_stats([r["best_training_success"] for r in rows])
    final = summary_stats([r["final_training_success"] for r in rows])
    sps = summary_stats([r["late_mean_sps"] for r in rows])

    lines = [
        f"# {env_id} Multi-Seed Training Analysis",
        "",
        f"- Method: **{manifest['recipe']['trainer']}**",
        f"- Recipe status: **{manifest['recipe']['status']}**",
        f"- Seeds analyzed: **{len(rows)}**",
        f"- Timesteps per seed: **{manifest['recipe']['total_timesteps']:,}**",
        f"- Parallel environments: **{manifest['recipe']['num_envs']}**",
        "",
        "| Seed | Best success | Final success | Steps to 90% | Final return | SPS |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s90 = "—" if not np.isfinite(r["step_to_90pct"]) else f"{int(r['step_to_90pct']):,}"
        lines.append(
            f"| {r['seed']} | {100*r['best_training_success']:.1f}% | "
            f"{100*r['final_training_success']:.1f}% | {s90} | "
            f"{r['final_return']:.2f} | {r['late_mean_sps']:.0f} |"
        )
    lines += [
        "",
        "## Aggregate training metrics",
        "",
        f"- Mean best training success: **{100*best['mean']:.2f}%**"
        + (f" (SD {100*best['sd']:.2f}%)" if np.isfinite(best["sd"]) else ""),
        f"- Mean final training success: **{100*final['mean']:.2f}%**"
        + (f" (SD {100*final['sd']:.2f}%)" if np.isfinite(final["sd"]) else ""),
        f"- Mean late-run throughput: **{sps['mean']:.0f} SPS**",
        "",
        "Training success is a rolling online statistic. Use the deterministic inference/evaluation section as the final policy-performance result in the thesis.",
    ]
    report = output / "training_analysis.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "environment": env_id,
        "method": manifest["recipe"]["trainer"],
        "recipe_status": manifest["recipe"]["status"],
        "seeds": len(rows),
        "timesteps_per_seed": manifest["recipe"]["total_timesteps"],
        "mean_best_training_success": best["mean"],
        "sd_best_training_success": best["sd"],
        "mean_final_training_success": final["mean"],
        "sd_final_training_success": final["sd"],
        "mean_sps": sps["mean"],
    }


def analyze_campaign(args: argparse.Namespace) -> None:
    root = root_path(args.repo_root)
    environments = selected_envs(args.profile, args.envs)
    summaries = []
    for env_id in environments:
        result = analyze_environment(root, env_id)
        if result:
            summaries.append(result)
    write_csv(campaign_root(root) / "cross_environment_training_summary.csv", summaries)
    build_combined_report(root, environments)


# ---------------------------------------------------------------------------
# Deterministic MuJoCo evaluation + videos
# ---------------------------------------------------------------------------

def import_training_module(root: Path, trainer: str):
    os.environ.setdefault("MUJOCO_GL", "wgl" if os.name == "nt" else "egl")
    filename = "bc_ppo_warp.py" if trainer == "bc_ppo" else "ppo_warp.py"
    path = root / "examples" / filename
    module_name = f"_so101_campaign_{trainer}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def eval_checkpoint(
    module,
    checkpoint: Path,
    env_id: str,
    episode_length: int,
    eval_episodes: int,
    seed: int,
    capture_video: bool = False,
):
    import gymnasium as gym
    import torch
    import so101_nexus.mujoco  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    names = ckpt.get("env_state_names")
    observations = None
    if names:
        observations = module.observations_from_feature_names(names)

    mujoco_id = env_id.replace("Warp", "MuJoCo")
    kwargs = {} if observations is None else {
        "config": module._mujoco_config(mujoco_id, observations)
    }
    probe = gym.make(
        mujoco_id,
        control_mode="pd_joint_delta_pos",
        max_episode_steps=episode_length,
        **kwargs,
    )
    obs_dim = int(np.prod(probe.observation_space.shape))
    act_dim = int(np.prod(probe.action_space.shape))
    probe.close()

    agent = module.Agent(obs_dim, act_dim, 256).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()

    norm = module.ObsNormalizer(obs_dim, device, enabled=True)
    norm.rms.mean = ckpt["obs_mean"].to(device).double()
    norm.rms.var = ckpt["obs_var"].to(device).double()

    metrics, frames = module.evaluate_mujoco(
        agent,
        norm,
        device,
        env_id=env_id,
        control_mode="pd_joint_delta_pos",
        episode_length=episode_length,
        eval_episodes=eval_episodes,
        seed=seed,
        capture_video=capture_video,
        observations=observations,
    )
    return metrics, frames, ckpt


def wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z * math.sqrt((p*(1-p)+z*z/(4*n))/n) / den
    return max(0, center-half), min(1, center+half)


def evaluate_environment(root: Path, env_id: str, eval_episodes: int, video_search: int, fps: int, min_video_seconds: float):
    mp = manifest_file(root, env_id)
    if not mp.exists():
        return None
    manifest = load_json(mp)
    output = env_out(root, env_id)
    trainer = manifest["recipe"]["trainer"]
    module = import_training_module(root, trainer)
    rows = []
    checkpoints = {}

    for seed_text, rec in sorted(manifest["runs"].items(), key=lambda x: int(x[0])):
        if not rec.get("run_dir"):
            continue
        seed = int(seed_text)
        run = Path(rec["run_dir"])
        if not run.is_absolute():
            run = root / run
        ckpt_path = None
        for checkpoint_name in ("best_eval_agent.pt", "best_agent.pt", "agent.pt"):
            candidate = run / checkpoint_name
            if candidate.exists():
                ckpt_path = candidate
                break
        if ckpt_path is None:
            continue

        metrics, _, ckpt = eval_checkpoint(
            module,
            ckpt_path,
            env_id,
            manifest["recipe"]["episode_length"],
            eval_episodes,
            50_000 + seed * 10_000,
            False,
        )
        rate = float(metrics["eval/success_rate"])
        successes = int(round(rate * eval_episodes))
        low, high = wilson(successes, eval_episodes)
        rows.append({
            "environment": env_id,
            "method": trainer,
            "seed": seed,
            "checkpoint": rel(ckpt_path, root),
            "training_checkpoint_success": float(ckpt.get("success", math.nan)),
            "checkpoint_kind": str(ckpt.get("checkpoint_kind", "legacy")),
            "checkpoint_validation_success": float(ckpt.get("eval_success", math.nan)),
            "checkpoint_validation_return": float(ckpt.get("eval_return", math.nan)),
            "eval_episodes": eval_episodes,
            "eval_successes": successes,
            "eval_success_rate": rate,
            "eval_success_ci95_low": low,
            "eval_success_ci95_high": high,
            "eval_mean_return": float(metrics["eval/return"]),
            "eval_mean_episode_length": float(metrics["eval/ep_len"]),
        })
        checkpoints[seed] = ckpt_path
        print(f"[eval] {env_id} seed {seed}: {rate:.3f} ({successes}/{eval_episodes})")

    if not rows:
        return None

    write_csv(output / "evaluation_seed_summary.csv", rows)
    best = max(rows, key=lambda r: (r["eval_success_rate"], r["eval_mean_return"]))
    best_seed = int(best["seed"])
    best_ckpt = checkpoints[best_seed]

    video_path = output / "videos" / f"{env_slug(env_id)}_best_seed_{best_seed}.mp4"
    min_video_frames = max(1, int(math.ceil(float(min_video_seconds) * fps)))
    showcase_frames = []
    video_seeds = []

    # Normal deterministic evaluation terminates as soon as the task succeeds,
    # so simple tasks may yield only about one second of video. For the thesis
    # showcase, concatenate multiple SUCCESSFUL deterministic rollouts using
    # different reset seeds until the requested minimum duration is reached.
    for i in range(video_search):
        candidate_seed = 90_000 + best_seed * 10_000 + i
        metrics, frames, _ = eval_checkpoint(
            module,
            best_ckpt,
            env_id,
            manifest["recipe"]["episode_length"],
            1,
            candidate_seed,
            True,
        )

        if float(metrics["eval/success_rate"]) < 1.0 or not frames:
            continue

        # Brief visual hold between rollouts so the reset is easy to understand.
        if showcase_frames:
            separator_frames = max(1, int(round(0.20 * fps)))
            showcase_frames.extend([showcase_frames[-1]] * separator_frames)

        showcase_frames.extend(frames)
        video_seeds.append(candidate_seed)

        if len(showcase_frames) >= min_video_frames:
            break

    video_duration_seconds = 0.0
    if showcase_frames:
        # Guarantee at least the requested duration. Usually several successful
        # rollouts provide enough real motion; this final-state hold is only a
        # fallback when all successes are exceptionally short.
        if len(showcase_frames) < min_video_frames:
            showcase_frames.extend(
                [showcase_frames[-1]] * (min_video_frames - len(showcase_frames))
            )

        module.write_video(showcase_frames, str(video_path), fps=fps)
        video_duration_seconds = len(showcase_frames) / float(fps)
        print(
            f"[video] {env_id}: wrote {video_duration_seconds:.1f}s showcase "
            f"from {len(video_seeds)} successful deterministic rollout(s): {video_path}"
        )
    else:
        print(
            f"[video] {env_id}: no successful deterministic rollout found "
            f"within {video_search} attempts."
        )

    stat = summary_stats([r["eval_success_rate"] for r in rows])
    lines = [
        f"# {env_id} Deterministic Inference Evaluation",
        "",
        f"Each seed was evaluated for **{eval_episodes} deterministic MuJoCo episodes** using the saved best checkpoint.",
        "",
        "| Seed | Eval success | Successes | Mean return | Training checkpoint success |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {100*r['eval_success_rate']:.1f}% | "
            f"{r['eval_successes']}/{r['eval_episodes']} | {r['eval_mean_return']:.2f} | "
            f"{100*r['training_checkpoint_success']:.1f}% |"
        )
    lines += [
        "",
        f"- Mean deterministic success across seeds: **{100*stat['mean']:.2f}%**"
        + (f" (SD {100*stat['sd']:.2f}%)" if np.isfinite(stat["sd"]) else ""),
        f"- Best evaluated seed: **{best_seed}** with **{100*best['eval_success_rate']:.1f}%** success.",
    ]
    if video_seeds:
        lines.append(
            f"- Inference showcase video: `{rel(video_path, root)}` "
            f"(**{video_duration_seconds:.1f} seconds**, {len(video_seeds)} successful "
            f"deterministic rollout(s), reset seeds {video_seeds})."
        )
    else:
        lines.append(f"- No successful rollout video found within {video_search} search episodes.")

    (output / "evaluation_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "environment": env_id,
        "method": trainer,
        "evaluated_seeds": len(rows),
        "mean_eval_success": stat["mean"],
        "sd_eval_success": stat["sd"],
        "best_eval_success": best["eval_success_rate"],
        "best_seed": best_seed,
        "video": rel(video_path, root) if video_seeds else "",
        "video_duration_seconds": video_duration_seconds if video_seeds else 0.0,
    }


def evaluate_campaign(args: argparse.Namespace) -> None:
    root = root_path(args.repo_root)
    environments = selected_envs(args.profile, args.envs)
    summaries = []
    for env_id in environments:
        print(f"\n=== EVALUATING {env_id} ===")
        r = evaluate_environment(
            root,
            env_id,
            args.eval_episodes,
            args.video_search_episodes,
            args.video_fps,
            args.video_min_seconds,
        )
        if r:
            summaries.append(r)
    write_csv(campaign_root(root) / "cross_environment_evaluation_summary.csv", summaries)
    build_combined_report(root, environments)


# ---------------------------------------------------------------------------
# Combined thesis report
# ---------------------------------------------------------------------------

def build_combined_report(root: Path, environments: list[str]) -> Path:
    base = campaign_root(root)
    lines = [
        "# SO101-Nexus Multi-Environment Reinforcement-Learning Thesis Results",
        "",
        "This report combines the available training and deterministic inference results for the continuous multi-environment seed campaign.",
        "",
    ]

    training_summary = base / "cross_environment_training_summary.csv"
    evaluation_summary = base / "cross_environment_evaluation_summary.csv"

    if training_summary.exists() and training_summary.stat().st_size:
        with training_summary.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        lines += [
            "## Cross-environment training summary",
            "",
            "| Environment | Method | Seeds | Mean best training success | Mean final training success | Mean SPS |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['environment']} | {r['method']} | {r['seeds']} | "
                f"{100*float(r['mean_best_training_success']):.1f}% | "
                f"{100*float(r['mean_final_training_success']):.1f}% | "
                f"{float(r['mean_sps']):.0f} |"
            )
        lines.append("")

    if evaluation_summary.exists() and evaluation_summary.stat().st_size:
        with evaluation_summary.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        lines += [
            "## Cross-environment deterministic evaluation",
            "",
            "| Environment | Method | Seeds | Mean evaluation success | Best evaluation success | Best seed | Video |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            video = r["video"] or "—"
            lines.append(
                f"| {r['environment']} | {r['method']} | {r['evaluated_seeds']} | "
                f"{100*float(r['mean_eval_success']):.1f}% | "
                f"{100*float(r['best_eval_success']):.1f}% | "
                f"{r['best_seed']} | {video} |"
            )
        lines.append("")

    lines += [
        "## Interpretation guidance",
        "",
        "- Report deterministic MuJoCo evaluation success as the primary final-policy performance metric.",
        "- Use TensorBoard training success/return curves to explain convergence and sample efficiency.",
        "- Report mean ± standard deviation across seeds to quantify repeatability.",
        "- Do not treat StackCube as a validated baseline unless the experimental campaign actually produces reproducible learning; the upstream repository currently reports no established baseline for that task.",
        "- PickAndPlace should be discussed separately because its validated recipe is substantially longer and uses task-specific reward/schedule settings.",
        "",
    ]

    for env_id in environments:
        output = env_out(root, env_id)
        train_report = output / "training_analysis.md"
        eval_report = output / "evaluation_analysis.md"
        if train_report.exists() or eval_report.exists():
            lines += [f"---", "", f"## Detailed results: {env_id}", ""]
        if train_report.exists():
            lines.append(train_report.read_text(encoding="utf-8"))
        if eval_report.exists():
            lines.append(eval_report.read_text(encoding="utf-8"))

    path = base / "THESIS_MULTI_ENV_RESULTS_READY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {path}")
    return path


# ---------------------------------------------------------------------------
# Planning / CLI
# ---------------------------------------------------------------------------

def estimate_hours(steps: int, assumed_sps: float) -> float:
    return steps / assumed_sps / 3600.0


def print_campaign_plan(args, environments: list[str], overrides: dict[str, int]) -> None:
    assumed_sps = args.assumed_sps
    print("\n" + "=" * 94)
    print("SO101-NEXUS CONTINUOUS MULTI-ENVIRONMENT CAMPAIGN")
    print("=" * 94)
    total_hours = 0.0
    for env_id in environments:
        r = effective_recipe(env_id, args.seeds, overrides, args.num_envs)
        per_seed = estimate_hours(r["total_timesteps"], assumed_sps)
        hours = per_seed * len(r["seeds"])
        total_hours += hours
        marker = "EXPERIMENTAL" if "experimental" in r["status"] else r["status"]
        print(
            f"{env_id:24s} | {r['trainer']:6s} | seeds={r['seeds']} | "
            f"steps={r['total_timesteps']:,}/seed | ~{hours:.1f} h @ {assumed_sps:.0f} SPS | {marker}"
        )
    print("-" * 94)
    print(f"Approximate campaign training time: {total_hours:.1f} h @ {assumed_sps:.0f} SPS")
    print("This estimate excludes initialization, BC pretraining, evaluation, and video rendering.")
    print("=" * 94 + "\n")


def plan(args):
    envs = selected_envs(args.profile, args.envs)
    overrides = parse_overrides(args.steps)
    print_campaign_plan(args, envs, overrides)


def add_common(p):
    p.add_argument("--repo-root", default=".")
    p.add_argument(
        "--profile",
        choices=["core", "validated", "experimental"],
        default="core",
        help=(
            "core=Touch/LookAt/Move/PickLift; "
            "validated=core+PickAndPlace; "
            "experimental=validated+StackCube"
        ),
    )
    p.add_argument("--envs", nargs="+", default=None, help="Explicit Warp environment IDs.")
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override per-task default seeds and use these seeds for every selected environment.",
    )
    p.add_argument(
        "--steps",
        nargs="*",
        default=None,
        help="Per-environment step overrides, e.g. WarpTouch-v1=5000000",
    )
    p.add_argument("--num-envs", type=int, default=None, help="Override num_envs for every task.")
    p.add_argument("--assumed-sps", type=float, default=3000.0)


def parser():
    p = argparse.ArgumentParser(
        description=(
            "Continuous SO101-Nexus multi-environment thesis campaign: "
            "train all selected tasks across seeds, analyze TensorBoard, "
            "evaluate checkpoints, and produce inference videos."
        )
    )
    sub = p.add_subparsers(dest="command", required=True)

    pp = sub.add_parser("plan", help="Print environments, recipes, seeds and time estimate.")
    add_common(pp)

    tr = sub.add_parser("train", help="Train/reuse every environment and seed continuously.")
    add_common(tr)
    tr.add_argument("--force", action="store_true")
    tr.add_argument("--stop-on-error", action="store_true")

    an = sub.add_parser("analyze", help="Analyze all available TensorBoard runs.")
    add_common(an)

    ev = sub.add_parser("evaluate", help="Evaluate all available best checkpoints and create videos.")
    add_common(ev)
    ev.add_argument("--eval-episodes", type=int, default=100)
    ev.add_argument("--video-search-episodes", type=int, default=50)
    ev.add_argument("--video-fps", type=int, default=30)
    ev.add_argument(
        "--video-min-seconds",
        type=float,
        default=10.0,
        help="Minimum inference showcase duration; successful rollouts are concatenated.",
    )

    allp = sub.add_parser("all", help="Train -> analyze -> deterministic evaluation -> videos.")
    add_common(allp)
    allp.add_argument("--force", action="store_true")
    allp.add_argument("--stop-on-error", action="store_true")
    allp.add_argument("--eval-episodes", type=int, default=100)
    allp.add_argument("--video-search-episodes", type=int, default=50)
    allp.add_argument("--video-fps", type=int, default=30)
    allp.add_argument(
        "--video-min-seconds",
        type=float,
        default=10.0,
        help="Minimum inference showcase duration; successful rollouts are concatenated.",
    )

    return p


def main():
    args = parser().parse_args()
    if args.command == "plan":
        plan(args)
    elif args.command == "train":
        train_campaign(args)
    elif args.command == "analyze":
        analyze_campaign(args)
    elif args.command == "evaluate":
        evaluate_campaign(args)
    elif args.command == "all":
        train_campaign(args)
        analyze_campaign(args)
        evaluate_campaign(args)


if __name__ == "__main__":
    main()


