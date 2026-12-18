# Skills map: what each part of the lab demonstrates

The lab is organised around four practices. Each row names the code, the lab exercise and the
finding that show the practice in use.

## 1. AI agent evaluation and benchmarking
Build a benchmark whose numbers you can trust, and check that it keeps earning its place.

| Practice | Code | Lab | Finding |
|---|---|---|---|
| End-state grading of tool-using agents | `env.py`, `grader.py` | 1 | 1 |
| Process grading ("right for the right reason") | `grader.py` (`REQUIRED_BEFORE_PAY`) | 2 | 1, 5 |
| Reliability, not just accuracy (pass^k) | `metrics.pass_hat_k` | 2 | 1 |
| Severity-weighted failures (critical rate) | `grader.CRITICAL` | 2 | 1, 2 |
| One unambiguous answer per task (ambiguity budget) | `tasks.py` | 1 | 4 (the one confound) |
| Evaluate the evaluator (known faults, false failures) | `meta_eval.py` | 7 | 3 |
| Benchmark health: discrimination, saturation, redundancy, coverage | `benchmark_health.py` | 11 | 9 |
| Held-out test split, stratified by category | `tasks.split`, `--split` | 10 | 8 |

## 2. Agent failure analysis and optimisation
Go from "it failed" to "why", then fix the cause where it is cheapest and safest to fix.

| Practice | Code | Lab | Finding |
|---|---|---|---|
| Failure taxonomy (symptoms in the end state) | `grader.TAXONOMY` | 2, 3 | 3 |
| Root-cause attribution from the trajectory | `attribution.py` | 9 | 4 |
| Residual-failure analysis after a fix | `experiment.py`, `attribution.py` | 5 | 2, 3 |
| Tool-layer controls (guard), rule by rule | `guard.py` (`RULES`) | 5, 6 | 2, 7 |
| Failure-driven optimisation loop (fix the top cause, verify, repeat) | `optimize.py` | 10 | 8 |
| Separating tool-layer fixes from agent-side fixes | `optimize.AGENT_FIX` | 10 | 8 |
| Prompt optimisation (variants in `PROMPTS`) | `env.py`, `compare.py` | 4 | live |

## 3. AI evaluation strategy and experimental design
Decide what to measure and how much data it takes before spending money on runs.

| Practice | Code | Lab | Finding |
|---|---|---|---|
| Tasks as the unit of analysis; bootstrap CIs over tasks | `metrics.bootstrap_ci` | 2 | 1 |
| Paired designs with common random numbers | `runner.run_episode` seeding | 5 | 2 |
| Proper p-values (paired sign-flip permutation test) | `metrics.paired_permutation_test` | 12 | 6 |
| Multiple comparisons (Holm-Bonferroni) | `metrics.holm`, `sweep.py` | 12 | 7 |
| Power analysis and minimum detectable effect | `design.py` | 12 | 6 |
| Pre-registration: hypothesis, metric, decision rule, stopping rule | `docs/experiment-design.md` | 12 | - |
| Dev/test discipline: tune on dev, report test once | `tasks.split`, `optimize.py` | 10 | 8 |

## 4. Applied LLM research and experimentation
Run controlled experiments on real models and report what they show, including null results.

| Practice | Code | Lab | Finding |
|---|---|---|---|
| A real tool-use agent with strict schemas and full logging | `agents.ClaudeAgent` | 3 | live |
| Controlled sweeps over model, effort, prompt and guard | `sweep.py` | 8, 11 | 7 |
| Ablation studies (remove one component at a time) | `sweep.py --ablate-guard` | 11 | 7 |
| Cost-quality trade-offs and Pareto fronts | `metrics.cost_per_success`, `sweep.py` | 8 | 7 |
| Testing a simulation's assumption on a real model (guard recovery) | `--guard` live runs | 6 | 2 (caveat) |
| Honest reporting: confounds, power, simulated vs live | `FINDINGS.md` | all | 4, 6, 8 |
