import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API = os.getenv("RAAS_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="SO101 RaaS", page_icon="ðŸ¤–", layout="wide")
st.title("SO101 Robotics-as-a-Service Control Center")
st.caption("RL capabilities deployed as queued, traceable MuJoCo robot services with a live digital twin.")


def get(path, timeout=5):
    response = requests.get(API + path, timeout=timeout)
    response.raise_for_status()
    return response.json()


def status_badge(value: str) -> str:
    return {
        "AVAILABLE": "ðŸŸ¢ AVAILABLE",
        "BUSY": "ðŸŸ  BUSY",
        "ERROR": "ðŸ”´ ERROR",
        "OFFLINE": "âš« OFFLINE",
    }.get(value, value)


def analytics_frame(tasks, cap_names):
    rows = []
    for task in tasks:
        result = task.get("result") or {}
        if not result:
            continue
        rows.append({
            "capability": cap_names.get(task.get("task_type"), task.get("task_type")),
            "success": bool(result.get("success", False)),
            "execution_time": result.get("execution_time"),
            "steps": result.get("steps"),
            "episode_return": result.get("episode_return"),
        })
    return pd.DataFrame(rows)


try:
    metrics = get("/metrics")
    capabilities = get("/capabilities")
    robots = get("/robots")
    tasks = get("/tasks?limit=1000")
    cap_names = {c["id"]: c["name"] for c in capabilities}

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Jobs", metrics["total_tasks"])
    c2.metric("Policy success", f"{metrics['policy_success_rate']*100:.1f}%")
    c3.metric("Service reliability", f"{metrics['service_reliability']*100:.1f}%")
    c4.metric("Avg time", "â€”" if metrics["avg_execution_time"] is None else f"{metrics['avg_execution_time']:.2f}s")
    c5.metric("Queued", metrics["queued_tasks"])
    c6.metric("Running", metrics["running_tasks"])
    c7.metric("Robots", f"{metrics['robots_online']}/{metrics['robots_total']}")

    control_tab, capabilities_tab, analytics_tab, research_tab = st.tabs(["ðŸŽ® Control Center", "ðŸ§  Capabilities", "ðŸ“Š Analytics", "ðŸ”¬ Research"])

    with control_tab:
        left, right = st.columns([0.92, 1.7], gap="large")
        with left:
            st.subheader("New robot job")
            ready = [c for c in capabilities if c["status"] == "READY"]
            by_label = {f"{c['name']} Â· {c['policy_version']}": c for c in ready}
            if not ready:
                st.warning("No capability is READY. Check config/capabilities.yaml.")
            else:
                with st.form("task"):
                    selected_label = st.selectbox("Capability", list(by_label.keys()))
                    selected = by_label[selected_label]
                    st.text_input("Deployment environment", value=selected["deployment_environment"], disabled=True)
                    st.text_input("Algorithm", value=selected["algorithm"], disabled=True)
                    seed = st.number_input("Seed", min_value=0, value=12345, step=1)
                    priority = st.selectbox("Priority", [0, 1, 2], format_func=lambda x: {0: "Normal", 1: "High", 2: "Critical"}[x])
                    submitted = st.form_submit_button("Execute task", width="stretch")
                    if submitted:
                        payload = {
                            "task_type": selected["id"],
                            "controller": "rl",
                            "priority": int(priority),
                            "parameters": {"seed": int(seed), "frame_every": 2},
                        }
                        response = requests.post(API + "/tasks", json=payload, timeout=5)
                        response.raise_for_status()
                        job = response.json()
                        st.session_state["selected_job"] = job["id"]
                        st.success(f"Queued {job['id']} Â· {selected['name']}")

            st.markdown("#### Reproducible batch experiments")
            st.caption("Run batches from PowerShell so long experiments do not block the dashboard.")
            st.code("powershell -ExecutionPolicy Bypass -File .\\scripts\\run_batch_experiment.ps1 -Capability pick_and_place -Count 100 -StartSeed 1", language="powershell")

        with right:
            st.subheader("Live digital twin")
            online = [r for r in robots if r.get("status") != "OFFLINE"]
            if online:
                robot = online[0]
                st.caption(f"{robot['id']} Â· {status_badge(robot['status'])} Â· executor={robot.get('executor')} Â· policy={robot.get('policy_version')}")
                stream_url = f"{API}/robots/{robot['id']}/stream.mjpg"
                st.markdown(
                    f'''<div style="width:100%;background:#111;border-radius:12px;padding:8px;text-align:center;">
                    <img src="{stream_url}" style="width:100%;max-height:520px;object-fit:contain;border-radius:8px;" alt="SO101 MuJoCo digital twin" />
                    </div>''',
                    unsafe_allow_html=True,
                )
                try:
                    telemetry = get(f"/robots/{robot['id']}/telemetry", timeout=2)
                    progress = float(telemetry.get("progress", 0.0))
                    st.progress(max(0.0, min(1.0, progress)), text=f"{telemetry.get('status')} Â· step {telemetry.get('step')}/{telemetry.get('max_steps')}")
                    t1, t2, t3, t4 = st.columns(4)
                    t1.metric("Episode return", f"{float(telemetry.get('episode_return') or 0):.3f}")
                    t2.metric("Elapsed", f"{float(telemetry.get('elapsed_seconds') or 0):.2f}s")
                    t3.metric("Seed", telemetry.get("seed", "â€”"))
                    t4.metric("Success", "YES" if telemetry.get("ever_success") else "NO")
                    st.caption(f"task={telemetry.get('task_id')} Â· capability={telemetry.get('capability_name')} Â· policy={telemetry.get('policy_version')}")
                    perturbation = telemetry.get("perturbation") or {}
                    if perturbation.get("active"):
                        st.warning(
                            "Robustness condition Â· "
                            f"{telemetry.get('experiment_label')} Â· "
                            f"delay={perturbation.get('action_delay_steps', 0)} Â· "
                            f"action_noise={perturbation.get('action_noise_std', 0)} Â· "
                            f"dropout={perturbation.get('command_dropout_prob', 0)} Â· "
                            f"obs_noise={perturbation.get('obs_noise_std', 0)}"
                        )
                except requests.HTTPError:
                    st.info("Telemetry will appear after the first real MuJoCo rollout starts.")
            else:
                st.info("Start a robot worker to enable the live simulation panel.")

        st.divider()
        replay_col, jobs_col = st.columns([1.0, 1.4], gap="large")
        with replay_col:
            st.subheader("Job replay")
            videos = []
            for task in tasks:
                r = task.get("result") or {}
                m = r.get("metrics") or {}
                if m.get("video_url"):
                    videos.append(task)
            if videos:
                labels = {f"{t['id']} Â· {cap_names.get(t['task_type'], t['task_type'])} Â· {t['status']}": t for t in videos}
                chosen = labels[st.selectbox("Recorded rollout", list(labels.keys()))]
                st.video(API + f"/tasks/{chosen['id']}/video")
                r = chosen.get("result") or {}
                m = r.get("metrics") or {}
                st.caption(f"success={r.get('success')} Â· steps={r.get('steps')} Â· return={r.get('episode_return')} Â· seed={m.get('seed')}")
            else:
                st.info("Completed real MuJoCo jobs will appear here.")

        with jobs_col:
            st.subheader("Recent jobs")
            rows = []
            for task in tasks[:30]:
                result = task.get("result") or {}
                rows.append({
                    "id": task.get("id"),
                    "capability": cap_names.get(task.get("task_type"), task.get("task_type")),
                    "status": task.get("status"),
                    "robot": task.get("robot_id"),
                    "success": result.get("success"),
                    "time_s": result.get("execution_time"),
                    "steps": result.get("steps"),
                    "return": result.get("episode_return"),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with capabilities_tab:
        st.subheader("Deployed capability registry")
        capability_rows = [{
            "Capability": c["name"],
            "Status": c["status"],
            "Algorithm": c["algorithm"],
            "Training": c["training_environment"],
            "Deployment": c["deployment_environment"],
            "Policy": c["policy_version"],
            "Horizon": c["episode_length"],
        } for c in capabilities]
        st.dataframe(pd.DataFrame(capability_rows), width="stretch", hide_index=True)
        st.subheader("Robot fleet")
        fleet_rows = []
        for r in robots:
            row = dict(r)
            row["status"] = status_badge(row.get("status", ""))
            fleet_rows.append(row)
        st.dataframe(pd.DataFrame(fleet_rows), width="stretch", hide_index=True)

    with analytics_tab:
        st.subheader("Industrial RL service analytics")
        df = analytics_frame(tasks, cap_names)
        if df.empty:
            st.info("Run completed jobs to populate analytics.")
        else:
            summary = df.groupby("capability", as_index=False).agg(
                trials=("success", "size"),
                success_rate=("success", "mean"),
                mean_time_s=("execution_time", "mean"),
                mean_steps=("steps", "mean"),
                mean_return=("episode_return", "mean"),
            )
            summary["success_rate_pct"] = summary["success_rate"] * 100
            st.dataframe(summary[["capability", "trials", "success_rate_pct", "mean_time_s", "mean_steps", "mean_return"]], width="stretch", hide_index=True)
            chart = summary.set_index("capability")[["success_rate_pct"]]
            st.markdown("#### Success rate by capability")
            st.bar_chart(chart)
            st.markdown("#### Mean execution time")
            st.bar_chart(summary.set_index("capability")[["mean_time_s"]])
            failures = df[~df["success"]]
            st.metric("Recorded failures", len(failures))
            if not failures.empty:
                st.dataframe(failures, width="stretch", hide_index=True)

    with research_tab:
        st.subheader("Capability qualification")
        st.caption("Repeated seeded RaaS rollouts turn the deployment layer into a reproducible thesis experiment.")
        experiment_dir = Path(__file__).resolve().parents[1] / "data" / "experiments"
        summaries = sorted(experiment_dir.glob("qualification_*.summary.csv"), key=lambda x: x.stat().st_mtime, reverse=True) if experiment_dir.exists() else []
        if not summaries:
            st.info("No qualification suite found yet. Run scripts\\run_qualification_suite.ps1 from PowerShell.")
            st.code("powershell -ExecutionPolicy Bypass -File .\\scripts\\run_qualification_suite.ps1 -Count 20 -StartSeed 1", language="powershell")
        else:
            chosen_path = st.selectbox("Qualification result", summaries, format_func=lambda x: x.name)
            qdf = pd.read_csv(chosen_path)
            qshow = qdf.copy()
            for col in ["success_rate", "ci95_low", "ci95_high"]:
                if col in qshow.columns:
                    qshow[col] = qshow[col] * 100.0
            rename = {"success_rate": "success_rate_pct", "ci95_low": "ci95_low_pct", "ci95_high": "ci95_high_pct"}
            qshow = qshow.rename(columns=rename)
            st.dataframe(qshow, width="stretch", hide_index=True)
            if "capability_name" in qdf.columns and "success_rate" in qdf.columns:
                st.markdown("#### Qualified success rate (%)")
                st.bar_chart((qdf.set_index("capability_name")[["success_rate"]] * 100.0))
            if "capability_name" in qdf.columns and "mean_execution_time" in qdf.columns:
                st.markdown("#### Mean execution time (s)")
                st.bar_chart(qdf.set_index("capability_name")[["mean_execution_time"]])
            st.caption(f"Loaded: {chosen_path}")

        st.divider()
        st.subheader("Deployment robustness")
        robustness_dir = experiment_dir / "robustness"
        robustness_summaries = sorted(
            robustness_dir.glob("robustness_*.summary.csv"),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        ) if robustness_dir.exists() else []
        if not robustness_summaries:
            st.info("No Phase 5 robustness experiment yet. Start with the 20-seed latency pilot.")
            st.code(
                "powershell -ExecutionPolicy Bypass -File .\\scripts\\run_robustness_pilot.ps1 -Family latency -Count 20 -StartSeed 1",
                language="powershell",
            )
        else:
            robust_path = st.selectbox("Robustness result", robustness_summaries, format_func=lambda x: x.name)
            rdf = pd.read_csv(robust_path)
            rshow = rdf.copy()
            for col in [
                "success_rate", "ci95_low", "ci95_high",
                "paired_baseline_success_rate", "success_rate_delta_vs_baseline",
            ]:
                if col in rshow.columns:
                    rshow[col] = rshow[col] * 100.0
            st.dataframe(rshow, width="stretch", hide_index=True)
            if {"condition", "capability_name", "success_rate"}.issubset(rdf.columns):
                pivot = rdf.pivot(index="capability_name", columns="condition", values="success_rate") * 100.0
                st.markdown("#### Success rate under deployment perturbations (%)")
                st.bar_chart(pivot)
            st.caption(f"Loaded: {robust_path}")


except requests.RequestException as exc:
    st.error(f"Could not reach RaaS API at {API}: {exc}")
except Exception as exc:
    st.error(f"Dashboard rendering error: {type(exc).__name__}: {exc}")

