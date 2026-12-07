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

TAGS = [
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


def get_root(value: str | Path) -> Path:
    root = Path(value).expanduser().resolve()
    if not (root / "examples" / "bc_ppo_warp.py").exists():
        raise FileNotFoundError(
            f"{root} is not the SO101-Nexus repository root: examples/bc_ppo_warp.py not found"
        )
    return root


def get_out(root: Path) -> Path:
    out = root / "thesis_results"
    for sub in ("", "training_logs", "plots", "videos"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out


def expected_step(total_timesteps: int, num_envs: int, num_steps: int) -> int:
    batch = num_envs * num_steps
    return (total_timesteps // batch) * batch


def torch_load(path: Path) -> dict[str, Any] | None:
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None


def checkpoint_info(run_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "final_step": None,
        "final_success": None,
        "best_step": None,
        "best_success": None,
    }
    for name, prefix in (("agent.pt", "final"), ("best_agent.pt", "best")):
        path = run_dir / name
        if not path.exists():
            continue
        ckpt = torch_load(path)
        if ckpt is None:
            continue
        result[f"{prefix}_step"] = int(ckpt.get("step", 0))
        result[f"{prefix}_success"] = float(ckpt.get("success", float("nan")))
    return result


def candidates(root: Path, env_id: str, exp_name: str, seed: int) -> list[Path]:
    runs = root / "runs"
    if not runs.exists():
        return []
    prefix = f"{env_id}__{exp_name}__{seed}__"
    return sorted(
        [p for p in runs.iterdir() if p.is_dir() and p.name.startswith(prefix)],
        key=lambda p: p.stat().st_mtime,
    )


def find_completed(root: Path, env_id: str, exp_name: str, seed: int, target: int):
    found = []
    for run in candidates(root, env_id, exp_name, seed):
        info = checkpoint_info(run)
        if info["final_step"] is not None and int(info["final_step"]) >= target:
            found.append((run, info))
    return found[-1] if found else None


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def manifest_path(root: Path, supplied: str | None) -> Path:
    if supplied:
        p = Path(supplied)
        return p if p.is_absolute() else root / p
    return get_out(root) / "seed_sweep_manifest.json"


def save_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}. Run the train command first.")
    return json.loads(path.read_text(encoding="utf-8"))


def tee(cmd: list[str], cwd: Path, log_path: Path) -> int:
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "wgl" if os.name == "nt" else "egl")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("COMMAND:\n" + subprocess.list2cmdline(cmd) + "\n\n")
        proc = subprocess.Popen(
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
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            proc.terminate()
            raise
        return proc.wait()


def train(args: argparse.Namespace) -> Path:
    root = get_root(args.repo_root)
    out = get_out(root)
    mp = manifest_path(root, args.manifest)
    seeds = [int(s) for s in args.seeds]
    target = expected_step(args.total_timesteps, args.num_envs, args.num_steps)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repo_root": str(root),
        "config": {
            "env_id": args.env_id,
            "exp_name": args.exp_name,
            "seeds": seeds,
            "num_envs": args.num_envs,
            "num_steps": args.num_steps,
            "total_timesteps": args.total_timesteps,
            "target_global_step": target,
            "episode_length": args.episode_length,
            "bc_coef": args.bc_coef,
            "bc_pretrain_updates": args.bc_pretrain_updates,
            "demo_repo": args.demo_repo,
        },
        "runs": {},
    }
    if mp.exists():
        try:
            old = load_json(mp)
            manifest["created_at"] = old.get("created_at", manifest["created_at"])
            manifest["runs"].update(old.get("runs", {}))
        except Exception:
            pass

    print("=" * 76)
    print("SO101 THESIS MULTI-SEED TRAINING")
    print("=" * 76)
    print(f"Seeds: {seeds}")
    print(f"Environment: {args.env_id} | num_envs={args.num_envs} | timesteps={args.total_timesteps:,}")
    print(f"Effective checkpoint target: {target:,} environment steps")

    failed = []
    for seed in seeds:
        key = str(seed)
        print(f"\n{'='*76}\nSEED {seed}\n{'='*76}")
        if not args.force:
            existing = find_completed(root, args.env_id, args.exp_name, seed, target)
            if existing:
                run_dir, info = existing
                print(
                    f"[seed {seed}] reusing {run_dir.name}: "
                    f"step={info['final_step']:,}, final_success={info['final_success']:.3f}"
                )
                manifest["runs"][key] = {
                    "status": "reused",
                    "run_dir": rel(run_dir, root),
                    **info,
                }
                save_json(mp, manifest)
                continue

        before = {p.resolve() for p in candidates(root, args.env_id, args.exp_name, seed)}
        log_path = out / "training_logs" / f"seed_{seed}.log"
        cmd = [
            sys.executable,
            str(root / "examples" / "bc_ppo_warp.py"),
            "--env-id", args.env_id,
            "--exp-name", args.exp_name,
            "--seed", str(seed),
            "--num-envs", str(args.num_envs),
            "--num-steps", str(args.num_steps),
            "--total-timesteps", str(args.total_timesteps),
            "--episode-length", str(args.episode_length),
            "--bc-coef", str(args.bc_coef),
            "--bc-pretrain-updates", str(args.bc_pretrain_updates),
            "--demo-repo", args.demo_repo,
            "--no-capture-video",
            "--eval-freq", "0",
        ]
        rc = tee(cmd, root, log_path)
        after = candidates(root, args.env_id, args.exp_name, seed)
        new_runs = [p for p in after if p.resolve() not in before]
        run_dir = new_runs[-1] if new_runs else (after[-1] if after else None)
        rec: dict[str, Any] = {
            "status": "completed" if rc == 0 else "failed",
            "return_code": rc,
            "log_path": rel(log_path, root),
        }
        if run_dir:
            rec["run_dir"] = rel(run_dir, root)
            rec.update(checkpoint_info(run_dir))
        else:
            rec["run_dir"] = None
        manifest["runs"][key] = rec
        save_json(mp, manifest)
        if rc != 0:
            failed.append(seed)
            if args.stop_on_error:
                break

    print(f"\nManifest: {mp}")
    print("Completed/reused seeds:" if not failed else f"Failed seeds: {failed}")
    return mp


def read_scalars(run_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    available = set(ea.Tags().get("scalars", []))
    out = {}
    for tag in TAGS:
        if tag not in available:
            continue
        events = ea.Scalars(tag)
        if not events:
            continue
        steps = np.asarray([e.step for e in events], dtype=float)
        vals = np.asarray([e.value for e in events], dtype=float)
        good = np.isfinite(steps) & np.isfinite(vals)
        if good.any():
            out[tag] = (steps[good], vals[good])
    return out


def last(series):
    return float(series[1][-1]) if series and len(series[1]) else math.nan


def maximum(series):
    return float(np.max(series[1])) if series and len(series[1]) else math.nan


def late_mean(series, fraction=0.25):
    if not series or not len(series[1]):
        return math.nan
    vals = series[1]
    start = max(0, int(len(vals) * (1 - fraction)))
    return float(np.mean(vals[start:]))


def first_at(series, threshold):
    if not series:
        return math.nan
    idx = np.flatnonzero(series[1] >= threshold)
    return float(series[0][idx[0]]) if idx.size else math.nan


def stats(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not arr.size:
        return dict(n=0, mean=math.nan, sd=math.nan, low=math.nan, high=math.nan)
    mean = float(arr.mean())
    if arr.size == 1:
        return dict(n=1, mean=mean, sd=math.nan, low=math.nan, high=math.nan)
    sd = float(arr.std(ddof=1))
    try:
        from scipy.stats import t
        crit = float(t.ppf(0.975, df=arr.size - 1))
    except Exception:
        crit = 1.96
    half = crit * sd / math.sqrt(arr.size)
    return dict(n=int(arr.size), mean=mean, sd=sd, low=mean-half, high=mean+half)


def write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(all_series, tag, points=300):
    selected = [d[tag] for d in all_series.values() if tag in d]
    if not selected:
        return None
    start = max(float(x[0][0]) for x in selected)
    end = min(float(x[0][-1]) for x in selected)
    if end <= start:
        return None
    grid = np.linspace(start, end, points)
    mat = np.vstack([np.interp(grid, steps, vals) for steps, vals in selected])
    mean = mat.mean(axis=0)
    if len(selected) > 1:
        sd = mat.std(axis=0, ddof=1)
        try:
            from scipy.stats import t
            crit = float(t.ppf(0.975, df=len(selected)-1))
        except Exception:
            crit = 1.96
        half = crit * sd / math.sqrt(len(selected))
    else:
        sd = np.full_like(mean, np.nan)
        half = np.full_like(mean, np.nan)
    return grid, mean, sd, mean-half, mean+half


def plot_metric(path: Path, agg, ylabel: str, title: str, percent=False):
    import matplotlib.pyplot as plt
    steps, mean, sd, low, high = agg
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(steps, mean, linewidth=2, label="Mean across seeds")
    if np.isfinite(low).any():
        ax.fill_between(steps, low, high, alpha=0.2, label="95% CI")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    if percent:
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def md_table(rows):
    lines = [
        "| Seed | Best success | Final success | Steps to 90% | Final return | Late SPS |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s90 = "—" if not np.isfinite(r["step_to_90pct"]) else f"{int(r['step_to_90pct']):,}"
        lines.append(
            f"| {r['seed']} | {100*r['best_training_success']:.1f}% | "
            f"{100*r['final_training_success']:.1f}% | {s90} | "
            f"{r['final_return']:.2f} | {r['late_mean_sps']:.0f} |"
        )
    return "\n".join(lines)


def analyze(args: argparse.Namespace) -> Path:
    root = get_root(args.repo_root)
    out = get_out(root)
    mp = manifest_path(root, args.manifest)
    man = load_json(mp)
    rows = []
    all_series = {}

    for seed_s, rec in sorted(man.get("runs", {}).items(), key=lambda kv: int(kv[0])):
        if not rec.get("run_dir"):
            continue
        seed = int(seed_s)
        run = Path(rec["run_dir"])
        if not run.is_absolute():
            run = root / run
        if not run.exists():
            continue
        series = read_scalars(run)
        all_series[seed] = series
        ck = checkpoint_info(run)
        success = series.get("charts/success_rate")
        rows.append({
            "seed": seed,
            "run": run.name,
            "final_step": ck["final_step"] or (int(success[0][-1]) if success else math.nan),
            "best_training_success": ck["best_success"] if ck["best_success"] is not None else maximum(series.get("charts/best_success") or success),
            "final_training_success": ck["final_success"] if ck["final_success"] is not None else last(success),
            "step_to_50pct": first_at(success, 0.50),
            "step_to_80pct": first_at(success, 0.80),
            "step_to_90pct": first_at(success, 0.90),
            "step_to_95pct": first_at(success, 0.95),
            "final_return": last(series.get("charts/episodic_return")),
            "late_mean_sps": late_mean(series.get("charts/SPS")),
            "final_entropy_coef": last(series.get("charts/entropy_coef")),
            "final_bc_coef": last(series.get("charts/bc_coef")),
            "max_nonfinite_updates": maximum(series.get("charts/nonfinite_updates")),
        })

    if not rows:
        raise RuntimeError("No usable TensorBoard runs found in the manifest.")
    write_csv(out / "training_seed_summary.csv", rows)

    specs = {
        "charts/success_rate": ("Training success rate", "BC+PPO PickLift success across seeds", True, "success_rate.png"),
        "charts/episodic_return": ("Episodic return", "BC+PPO episodic return across seeds", False, "episodic_return.png"),
        "charts/SPS": ("Steps per second", "GPU throughput across seeds", False, "throughput_sps.png"),
        "losses/policy_loss": ("Policy loss", "PPO policy loss across seeds", False, "policy_loss.png"),
        "losses/value_loss": ("Value loss", "PPO value loss across seeds", False, "value_loss.png"),
        "losses/bc_loss": ("BC loss", "Persistent behavior-cloning loss", False, "bc_loss.png"),
    }
    curve_rows = []
    for tag, spec in specs.items():
        agg = aggregate(all_series, tag, args.curve_points)
        if agg is None:
            continue
        plot_metric(out / "plots" / spec[3], agg, spec[0], spec[1], spec[2])
        steps, mean, sd, low, high = agg
        for a, b, c, d, e in zip(steps, mean, sd, low, high):
            curve_rows.append({
                "metric": tag, "step": int(round(a)), "mean": float(b),
                "sd": "" if not np.isfinite(c) else float(c),
                "ci95_low": "" if not np.isfinite(d) else float(d),
                "ci95_high": "" if not np.isfinite(e) else float(e),
                "n_seeds": len(all_series),
            })
    write_csv(out / "aggregate_curves.csv", curve_rows)

    best = stats([r["best_training_success"] for r in rows])
    final = stats([r["final_training_success"] for r in rows])
    sps = stats([r["late_mean_sps"] for r in rows])

    def fmt(s, pct=False):
        scale = 100 if pct else 1
        suffix = "%" if pct else ""
        if s["n"] == 1:
            return f"{scale*s['mean']:.2f}{suffix}"
        return (
            f"{scale*s['mean']:.2f}{suffix} ± {scale*s['sd']:.2f}{suffix} SD "
            f"(95% CI {scale*s['low']:.2f}{suffix}–{scale*s['high']:.2f}{suffix})"
        )

    report = f"""# SO101-Nexus BC+PPO Multi-Seed Training Analysis

## Experimental basis

This analysis aggregates **{len(rows)} independent seeds** from `{mp.name}`.
`charts/success_rate` is the rolling training success metric from `bc_ppo_warp.py`;
it should not be reported as an independent evaluation result. The deterministic
MuJoCo evaluation generated by the `evaluate` command is the primary final policy metric.

## Seed-level results

{md_table(rows)}

## Aggregate training results

- Mean best training success: **{fmt(best, True)}**
- Mean final training success: **{fmt(final, True)}**
- Mean late-run throughput: **{fmt(sps)} SPS**
"""
    for threshold in THRESHOLDS:
        key = f"step_to_{int(threshold*100)}pct"
        s = stats([r[key] for r in rows])
        if s["n"]:
            report += f"- Seeds reaching {int(threshold*100)}%: **{s['n']}/{len(rows)}**; mean first crossing **{s['mean']:,.0f} steps**"
            if np.isfinite(s["sd"]):
                report += f" (SD {s['sd']:,.0f})"
            report += ".\n"
        else:
            report += f"- Seeds reaching {int(threshold*100)}%: **0/{len(rows)}**.\n"

    report += """
## Thesis interpretation

Use the across-seed mean and standard deviation to discuss repeatability and seed sensitivity.
The shaded region in the primary learning curves is the 95% confidence interval of the
across-seed mean. A failed or slow seed should not be discarded; it is evidence about the
variance of the reinforcement-learning method.

### Generated figures

- `plots/success_rate.png` — primary learning curve.
- `plots/episodic_return.png` — reward progression.
- `plots/throughput_sps.png` — computational throughput.
- `plots/policy_loss.png`, `plots/value_loss.png`, `plots/bc_loss.png` — optimization diagnostics.

The underlying values are in `training_seed_summary.csv` and `aggregate_curves.csv`.
"""
    rp = out / "training_analysis.md"
    rp.write_text(report, encoding="utf-8")

    tex = [r"\begin{tabular}{rrrrr}", r"\hline", r"Seed & Best & Final & Steps to 90\% & SPS \\", r"\hline"]
    for r in rows:
        s90 = "--" if not np.isfinite(r["step_to_90pct"]) else f"{int(r['step_to_90pct']):,}"
        tex.append(
            f"{r['seed']} & {100*r['best_training_success']:.1f}\\% & "
            f"{100*r['final_training_success']:.1f}\\% & {s90} & {r['late_mean_sps']:.0f} \\\\" 
        )
    tex += [r"\hline", r"\end{tabular}"]
    (out / "training_table.tex").write_text("\n".join(tex), encoding="utf-8")

    print(f"[analysis] {rp}")
    return rp


def import_bc(root: Path):
    os.environ.setdefault("MUJOCO_GL", "wgl" if os.name == "nt" else "egl")
    path = root / "examples" / "bc_ppo_warp.py"
    name = "_so101_local_bc_ppo"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_policy(bc, checkpoint: Path, env_id: str, control_mode: str, episode_length: int, hidden_dim: int):
    import gymnasium as gym
    import torch
    import so101_nexus.mujoco  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    names = ckpt.get("env_state_names")
    observations = None if not names else bc.observations_from_feature_names(names)
    mujoco_id = env_id.replace("Warp", "MuJoCo")
    kwargs = {} if observations is None else {"config": bc._mujoco_config(mujoco_id, observations)}
    probe = gym.make(mujoco_id, control_mode=control_mode, max_episode_steps=episode_length, **kwargs)
    obs_dim = int(np.prod(probe.observation_space.shape))
    act_dim = int(np.prod(probe.action_space.shape))
    probe.close()
    agent = bc.Agent(obs_dim, act_dim, hidden_dim).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    obs_norm = bc.ObsNormalizer(obs_dim, device, enabled=True)
    obs_norm.rms.mean = ckpt["obs_mean"].to(device).double()
    obs_norm.rms.var = ckpt["obs_var"].to(device).double()
    return agent, obs_norm, device, observations, ckpt


def wilson(k: int, n: int, z=1.96):
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z * math.sqrt((p*(1-p)+z*z/(4*n))/n) / den
    return max(0.0, center-half), min(1.0, center+half)


def evaluate(args: argparse.Namespace) -> Path:
    root = get_root(args.repo_root)
    out = get_out(root)
    mp = manifest_path(root, args.manifest)
    man = load_json(mp)
    env_id = args.env_id or man.get("config", {}).get("env_id", "WarpPickLift-v1")
    bc = import_bc(root)
    rows = []
    loaded = {}

    for seed_s, rec in sorted(man.get("runs", {}).items(), key=lambda kv: int(kv[0])):
        if not rec.get("run_dir"):
            continue
        seed = int(seed_s)
        run = Path(rec["run_dir"])
        if not run.is_absolute():
            run = root / run
        checkpoint = run / args.checkpoint_name
        if not checkpoint.exists():
            checkpoint = run / "agent.pt"
        if not checkpoint.exists():
            print(f"[eval seed {seed}] no checkpoint; skipping")
            continue
        agent, obs_norm, device, observations, ckpt = load_policy(
            bc, checkpoint, env_id, args.control_mode, args.episode_length, args.hidden_dim
        )
        metrics, _ = bc.evaluate_mujoco(
            agent, obs_norm, device,
            env_id=env_id,
            control_mode=args.control_mode,
            episode_length=args.episode_length,
            eval_episodes=args.eval_episodes,
            seed=args.eval_seed_base + seed*10000,
            capture_video=False,
            observations=observations,
        )
        rate = float(metrics["eval/success_rate"])
        successes = int(round(rate * args.eval_episodes))
        low, high = wilson(successes, args.eval_episodes)
        row = {
            "seed": seed,
            "checkpoint": rel(checkpoint, root),
            "training_checkpoint_step": int(ckpt.get("step", 0)),
            "training_checkpoint_success": float(ckpt.get("success", math.nan)),
            "eval_episodes": args.eval_episodes,
            "eval_successes": successes,
            "eval_success_rate": rate,
            "eval_success_ci95_low": low,
            "eval_success_ci95_high": high,
            "eval_mean_return": float(metrics["eval/return"]),
            "eval_mean_episode_length": float(metrics["eval/ep_len"]),
        }
        rows.append(row)
        loaded[seed] = (agent, obs_norm, device, observations, checkpoint)
        print(f"[eval seed {seed}] success={rate:.3f} ({successes}/{args.eval_episodes}) return={metrics['eval/return']:.1f}")

    if not rows:
        raise RuntimeError("No seed checkpoints available for evaluation.")
    write_csv(out / "evaluation_seed_summary.csv", rows)
    best = max(rows, key=lambda r: (r["eval_success_rate"], r["eval_mean_return"]))
    best_seed = int(best["seed"])
    agent, obs_norm, device, observations, _ = loaded[best_seed]
    video_path = out / "videos" / f"best_seed_{best_seed}_successful_inference.mp4"
    chosen = None

    if args.make_video:
        for i in range(args.video_search_episodes):
            candidate = args.video_seed_base + best_seed*10000 + i
            probe, _ = bc.evaluate_mujoco(
                agent, obs_norm, device,
                env_id=env_id,
                control_mode=args.control_mode,
                episode_length=args.episode_length,
                eval_episodes=1,
                seed=candidate,
                capture_video=False,
                observations=observations,
            )
            if float(probe["eval/success_rate"]) >= 1.0:
                chosen = candidate
                _, frames = bc.evaluate_mujoco(
                    agent, obs_norm, device,
                    env_id=env_id,
                    control_mode=args.control_mode,
                    episode_length=args.episode_length,
                    eval_episodes=1,
                    seed=candidate,
                    capture_video=True,
                    observations=observations,
                )
                if frames:
                    written = bc.write_video(frames, str(video_path), fps=args.video_fps)
                    if written is None:
                        raise RuntimeError("MP4 encoding failed. Install imageio and imageio-ffmpeg.")
                break

    eval_stats = stats([r["eval_success_rate"] for r in rows])
    ret_stats = stats([r["eval_mean_return"] for r in rows])
    lines = [
        "# Deterministic Inference / Evaluation Results",
        "",
        "## Protocol",
        "",
        f"Each seed's `{args.checkpoint_name}` was evaluated deterministically for **{args.eval_episodes} MuJoCo episodes** using reset seeds separated from training.",
        "The actor mean is used directly, so inference contains no exploration noise.",
        "",
        "| Seed | Eval success | Successes | Mean return | Training checkpoint success |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {100*r['eval_success_rate']:.1f}% | {r['eval_successes']}/{r['eval_episodes']} | "
            f"{r['eval_mean_return']:.2f} | {100*r['training_checkpoint_success']:.1f}% |"
        )
    lines += ["", "## Aggregate evaluation", ""]
    if eval_stats["n"] > 1:
        lines.append(
            f"- Mean deterministic success: **{100*eval_stats['mean']:.1f}% ± {100*eval_stats['sd']:.1f}% SD** "
            f"(95% CI of seed mean {100*eval_stats['low']:.1f}%–{100*eval_stats['high']:.1f}%)."
        )
    else:
        lines.append(f"- Deterministic success: **{100*eval_stats['mean']:.1f}%**.")
    lines.append(f"- Mean evaluation return across seeds: **{ret_stats['mean']:.2f}**.")
    lines.append(
        f"- Best independently evaluated seed: **seed {best_seed}**, {100*best['eval_success_rate']:.1f}% success ({best['eval_successes']}/{best['eval_episodes']})."
    )
    lines += ["", "## Inference video", ""]
    if chosen is not None:
        lines.append(f"Successful deterministic rollout saved to `{rel(video_path, root)}` (reproducible rollout seed {chosen}).")
    else:
        lines.append(f"No successful video was found in {args.video_search_episodes} attempts; increase `--video-search-episodes` and rerun evaluation.")
    lines += [
        "",
        "## Thesis reporting note",
        "",
        "Use deterministic evaluation success as the main final-policy metric. Training success is useful for learning curves and convergence analysis, but it is a rolling statistic from training episodes. The MuJoCo evaluation also serves as a transfer check because training occurred in the Warp backend.",
    ]
    report = "\n".join(lines) + "\n"
    eval_report = out / "evaluation_analysis.md"
    eval_report.write_text(report, encoding="utf-8")

    combined = "# SO101 Reinforcement-Learning Thesis Results\n\n"
    tr = out / "training_analysis.md"
    if tr.exists():
        combined += tr.read_text(encoding="utf-8") + "\n\n"
    combined += report
    combined_path = out / "THESIS_RESULTS_READY.md"
    combined_path.write_text(combined, encoding="utf-8")
    print(f"[eval] combined thesis report: {combined_path}")
    return combined_path


def add_train(p):
    p.add_argument("--repo-root", default=".")
    p.add_argument("--manifest", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[1,2,3,4,5])
    p.add_argument("--env-id", default="WarpPickLift-v1")
    p.add_argument("--exp-name", default="bc_ppo")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=16)
    p.add_argument("--total-timesteps", type=int, default=5_000_000)
    p.add_argument("--episode-length", type=int, default=512)
    p.add_argument("--bc-coef", type=float, default=0.1)
    p.add_argument("--bc-pretrain-updates", type=int, default=2000)
    p.add_argument("--demo-repo", default="johnsutor/MuJoCoPickLift-v1")
    p.add_argument("--force", action="store_true")
    p.add_argument("--stop-on-error", action="store_true")


def add_analysis(p):
    p.add_argument("--repo-root", default=".")
    p.add_argument("--manifest", default=None)
    p.add_argument("--curve-points", type=int, default=300)


def add_eval(p):
    p.add_argument("--repo-root", default=".")
    p.add_argument("--manifest", default=None)
    p.add_argument("--env-id", default=None)
    p.add_argument("--checkpoint-name", default="best_agent.pt")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-seed-base", type=int, default=50000)
    p.add_argument("--control-mode", default="pd_joint_delta_pos")
    p.add_argument("--episode-length", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--make-video", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--video-search-episodes", type=int, default=25)
    p.add_argument("--video-seed-base", type=int, default=90000)
    p.add_argument("--video-fps", type=int, default=30)


def parse():
    p = argparse.ArgumentParser(description="SO101 thesis seed sweep, TensorBoard analysis, evaluation and inference video")
    sp = p.add_subparsers(dest="command", required=True)
    add_train(sp.add_parser("train", help="Run/reuse seeds sequentially"))
    add_analysis(sp.add_parser("analyze", help="Aggregate TensorBoard metrics"))
    add_eval(sp.add_parser("evaluate", help="Evaluate best checkpoints and write video"))
    allp = sp.add_parser("all", help="Train -> analyze -> evaluate")
    add_train(allp)
    allp.add_argument("--curve-points", type=int, default=300)
    allp.add_argument("--checkpoint-name", default="best_agent.pt")
    allp.add_argument("--eval-episodes", type=int, default=100)
    allp.add_argument("--eval-seed-base", type=int, default=50000)
    allp.add_argument("--control-mode", default="pd_joint_delta_pos")
    allp.add_argument("--hidden-dim", type=int, default=256)
    allp.add_argument("--make-video", action=argparse.BooleanOptionalAction, default=True)
    allp.add_argument("--video-search-episodes", type=int, default=25)
    allp.add_argument("--video-seed-base", type=int, default=90000)
    allp.add_argument("--video-fps", type=int, default=30)
    return p.parse_args()


def main():
    args = parse()
    if args.command == "train":
        train(args)
    elif args.command == "analyze":
        analyze(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "all":
        mp = train(args)
        args.manifest = str(mp)
        analyze(args)
        evaluate(args)


if __name__ == "__main__":
    main()
