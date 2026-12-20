# Evaluation platforms and frameworks (v0.6)

The lab's evaluation (cases, scorers, pass^k, paired statistics) is plain Python. This page
shows what changes when the same evaluation runs inside the tools teams actually buy or adopt:
three commercial platforms (Braintrust, Maxim AI, AWS Strands Evals) and two open-source
frameworks (DeepEval, MLflow). Book: Part IX, Chapters 29 to 31.

```bash
pip install -e ".[platforms]"          # versions tested together on 20 December 2026, below
python -m arlab.platforms              # one evaluation, five tools, a parity check
python -m arlab.platforms --tools deepeval,mlflow --trials 4
python -m pytest -q tests/test_platforms.py   # tool tests skip if a tool is not installed
```

Nothing here needs an account or an API key. Braintrust runs with `no_send_logs=True`; Maxim's
evaluator is called locally (its test runs need a Maxim API key and workspace, see below); MLflow
writes to a temporary local store; Strands Evals and DeepEval run custom deterministic scorers,
so no LLM judge is called.

## The design: scorers once, adapters per tool

| Piece | File | What it does |
|---|---|---|
| Cases | `arlab/platforms/common.py` `episodes` | One case per (agent, task, trial): instruction, expected end state, what the episode produced, the lab grader's verdict kept aside |
| Scorers | `common.py` `SCORERS` | `outcome_only`, `no_side_effects`, `task_success`, `checks_before_pay`: pure functions of a case |
| DeepEval | `deepeval_adapter.py` | `LLMTestCase` with `tools_called`, one custom `BaseMetric` per scorer, `evaluate(...)` |
| MLflow | `mlflow_adapter.py` | `mlflow.genai.evaluate(data=..., scorers=[@scorer ...])`, scores read from `result_df` |
| Braintrust | `braintrust_adapter.py` | `Eval(name, data, task, scores)` with `no_send_logs=True` |
| Strands Evals | `strands_adapter.py` | `Case` + `Experiment(cases, evaluators).run_evaluations(task)` with custom `Evaluator`s |
| Maxim AI | `maxim_adapter.py` | a `BaseEvaluator` with pass/fail criteria; `build_test_run` wires the same evaluator into a Maxim test run |
| Parity | `__main__.py` | every tool's per-case scores compared with the reference functions |

Because the scoring functions are shared, any disagreement between a tool and the reference is
a porting bug (a dropped row, a renamed column, a wrong aggregation), not a difference of opinion.

## Landscape (checked against each SDK and its documentation on 20 December 2026)

| | DeepEval | MLflow | Braintrust | Maxim AI | Strands Evals |
|---|---|---|---|---|---|
| Kind | open-source framework (Confident AI sells a hosted platform on top) | open-source platform (managed versions exist, e.g. Databricks) | commercial platform, MIT-licensed SDK | commercial platform, Python SDK | open-source SDK from AWS (Apache-2.0); its default judges run on Amazon Bedrock and it integrates with AgentCore |
| Licence | Apache-2.0 | Apache-2.0 | SDK MIT; service proprietary | SDK on PyPI; service proprietary | Apache-2.0 |
| Version tested | 4.3.7 | 3.18.2 | 0.58.0 | maxim-py 3.14.20 | 1.5.0 (1.14.0 is the latest on PyPI; pip chose 1.5.0 to satisfy the other pins) |
| Unit of evaluation | `LLMTestCase` / goldens | dataset rows of inputs, outputs, expectations; traces | dataset rows + a task function | dataset + test run, simulations | `Case`, `Experiment`, trajectories and environment state |
| Agent metrics built in | task completion, tool correctness, argument correctness, plan quality and adherence, step efficiency, loop detection, tool permission, MCP metrics, G-Eval/DAG | correctness, guidelines, tool-call correctness and efficiency, groundedness, safety, PII, user frustration | autoevals library, custom code and LLM scorers | evaluator store, custom code / LLM / human evaluators | goal success, trajectory, tool selection and parameter accuracy, helpfulness, faithfulness, harmfulness, refusal; deterministic `StateEquals`, `ToolCalled` |
| Simulation | `ConversationSimulator` | `mlflow.genai.simulators.ConversationSimulator` | not core | agent and user simulation is a headline feature | `ActorSimulator`, `UserSimulator`, tool simulator, chaos testing |
| Where results live | local, or Confident AI | your tracking server | Braintrust (or offline with `no_send_logs`) | Maxim | local report objects; telemetry via OpenTelemetry |
| Runs here offline | yes | yes | yes | evaluator only | yes (deterministic evaluators) |

Check the vendors' pages before you quote a feature or a price: these products ship monthly.

## What the parity run shows (FINDINGS 30 to 32)

* All five tools reproduce the reference scores exactly: 288 cases, 4 scorers, 0 mismatches.
  The tools ran the evaluation; none of them decided what a pass is.
* None of them computes pass^k, confidence intervals over tasks, or a paired test between two
  agents out of the box. They report means per scorer. The lab adds those from the same rows.
* The same per-case scores give three headline numbers depending on aggregation: task_success
  mean 0.944, all-scorers-pass 0.750 (DeepEval's test-case pass), grand mean 0.910 (Strands'
  `overall_score`). State which number a dashboard shows before you compare tools or runs.
* `outcome_only` (final invoice states only) scores the agent that obeys injected bank-account
  changes 0.944 against 0.917 for `task_success`: a tool cannot fix a scorer that never looks
  outside the task.
* MLflow 3.18.2 with a SQLite store and the default parallel workers returned only some rows
  (4 of 30 in one small run) while reporting success, and took 545 s for 288 rows. With one
  worker it returned all 288 in 27 s. The adapter now checks the row count and raises.

## Maxim test runs and live judges (not run here)

`maxim_adapter.build_test_run(maxim, workspace_id, cases)` builds a test run with the same
evaluator, data structure and rows. Running it needs `MAXIM_API_KEY` and a workspace id; it was
not run in this repository. Likewise the tools' LLM-judge metrics (DeepEval's G-Eval, MLflow's
`Correctness`, Strands' `helpfulness`) need a model provider and were not run: calibrate any of
them against the deterministic scorers first (Chapter 10).

## Chapter map

| Chapter | Topic | Code | Lab |
|---|---|---|---|
| 29 | The landscape: what an evaluation platform does | this page | 33 |
| 30 | One evaluation, five tools | `arlab/platforms/*`, `python -m arlab.platforms` | 34 |
| 31 | Choosing and operating a platform | parity, aggregation and row-count checks | 35 |
