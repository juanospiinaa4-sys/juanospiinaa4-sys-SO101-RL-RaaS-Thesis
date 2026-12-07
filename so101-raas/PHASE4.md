# Phase 4 — Capability qualification before robustness testing

Phase 4 turns the working RaaS demo into a repeatable research instrument.

## Why this phase exists

A single successful rollout is a demo, not an estimate of reliability. Qualification runs the same deployed capability across a controlled seed set, preserves every job result, and reports a 95% Wilson confidence interval for success rate.

The Pick & Lift capability should be qualified before changing code. Repeating one failing seed produces the same deterministic failure by design; it does not establish that the policy is broken.

## Pick & Lift diagnostic

With API + worker running:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\diagnose_picklift.ps1 -Count 20 -StartSeed 1
```

The script prints the saved checkpoint's evaluation metadata and then executes 20 distinct RaaS seeds.

Interpretation:
- A meaningful number of successes: keep the current policy and treat the earlier rollout as a hard seed.
- 0/20 or very low transfer success: compare another `best_eval_agent.pt` / `best_agent.pt` candidate before changing the RaaS architecture.
- Software exceptions: fix deployment first; do not mix software failures with policy failures.

## Full five-capability qualification

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_qualification_suite.ps1 -Count 20 -StartSeed 1
```

This creates 100 total jobs (20 per capability) and writes:
- detailed per-seed CSV
- summary CSV
- JSON manifest

under `data\experiments`.

For final thesis tables, increase to at least 50 trials per capability once the workflow is stable. More trials narrow the confidence intervals.

## What to report

For each capability:
- trials
- successes / failures
- success rate
- 95% confidence interval
- mean and median execution time
- mean and median steps
- mean episode return
- failure seeds

These are deployment metrics. Training reward curves remain separate evidence.
