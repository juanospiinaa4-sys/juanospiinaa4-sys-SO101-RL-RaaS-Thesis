from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import time

import httpx


def submit(api: str, i: int):
    with httpx.Client(timeout=10) as client:
        r = client.post(f"{api}/tasks", json={"task_type": "pick_and_place", "controller": "ppo", "parameters": {"seed": i}})
        r.raise_for_status()
        return r.json()["id"]


def main():
    parser = argparse.ArgumentParser(description="Submit RaaS jobs and measure end-to-end completion latency")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--jobs", type=int, default=100)
    parser.add_argument("--submit-concurrency", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.submit_concurrency) as pool:
        ids = list(pool.map(lambda i: submit(args.api, i), range(args.jobs)))
    submitted_at = time.perf_counter()
    print(f"submitted {len(ids)} jobs in {submitted_at-t0:.2f}s")

    pending = set(ids)
    latencies = {}
    completed = {}
    with httpx.Client(timeout=10) as client:
        while pending:
            for job_id in list(pending):
                r = client.get(f"{args.api}/tasks/{job_id}")
                r.raise_for_status()
                data = r.json()
                if data["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
                    pending.remove(job_id)
                    completed[job_id] = data
                    latencies[job_id] = time.perf_counter() - t0
            print(f"remaining={len(pending)}", end="\r", flush=True)
            time.sleep(0.25)

    wall = time.perf_counter() - t0
    successes = sum(bool(v.get("result") and v["result"]["success"]) for v in completed.values())
    exec_times = [v["result"]["execution_time"] for v in completed.values() if v.get("result")]
    print()
    print(f"jobs={args.jobs} successes={successes} success_rate={successes/args.jobs:.3f}")
    print(f"wall_time={wall:.2f}s throughput={args.jobs/wall:.2f} jobs/s")
    if exec_times:
        print(f"mean_execution_time={statistics.mean(exec_times):.3f}s")
