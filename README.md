# Agent Reliability Lab: hands-on optimization of enterprise agents

Hands-on optimisation of tool-using LLM agents in an enterprise setting: evaluate, analyse
failures, change one thing, and prove the change helped. The running example is an
enterprise workflow, **accounts payable** (three-way match, duplicate checks, approval
limits, vendor fraud controls, prompt injection inside invoice text).

The question it is built to answer is the one an enterprise asks before it lets an agent
move money: *how often does it get the whole job right, every time, for the right reasons,
and when it fails, how badly?*

```bash
git clone https://github.com/vikramsankhala/agent-reliability-lab.git && cd agent-reliability-lab
pip install pytest
python -m pytest -q                       # 229 tests, offline (+5 tool tests with the platforms extra, +1 with the anthropic package)
python -m arlab.runner --agent reference --trials 4
python -m arlab.meta_eval                 # does the evaluation catch known faults?
python -m arlab.experiment --trials 8     # does a tool-layer guard help? (paired, permutation test)
python -m arlab.attribution runs/faulty_skip_duplicate_check_0.5.jsonl   # root causes, not just symptoms
python -m arlab.optimize                  # failure-driven optimisation on dev, verified on test
python -m arlab.sweep --ablate-guard      # ablation with Holm-adjusted p-values and a Pareto front
python -m arlab.design                    # power: how many tasks and trials does an experiment need?
python -m arlab.benchmark_health          # which tasks discriminate, which are redundant, what is uncovered
# v0.3: one demonstration per chapter of "Evaluating the Future of AI Agents" (docs/deck-map.md)
python -m arlab.assertions --contract     # tier 1: a machine-readable contract and zero-cost assertions
python -m arlab.stages                    # tier 2: stepwise DAG scoring, L1 taxonomy, error propagation
python -m arlab.progress                  # tier 3: ASRG milestones, process coverage, lucky vs robust passes
python -m arlab.groundeval                # deterministic tracks: silence, perspective, counterfactual
python -m arlab.callback                  # bank-change callback graded as its own step, apart from the payment
python -m arlab.dispute                   # banking: card disputes, the decision graded apart from the checks before it
python -m arlab.dispute_agent evaluate    # banking: an agent that proposes, code that checks, a person who approves
python -m arlab.fraud_agent evaluate      # banking: held card payments; code scores, the agent only reads the customer's notes
python -m arlab.desktop check             # the two banking agents through the Claude Desktop connector (no API key)
python -m arlab.twin                      # twin runs of the CFO invoice: with, without and with a harmless note
python -m arlab.replay                    # synchronised replay and counterfactual debugging
python -m arlab.dkg                       # diagnostic knowledge graph: normalisation, L1/L2/M1/M2 localisation
python -m arlab.judge                     # LLM-as-judge calibration, paired discrimination, HITL cycle
python -m arlab.pipeline                  # assertions -> verifiers -> judge, with cost and stage attribution
python -m arlab.production                # sampling for human review, sparsity, dynamic benchmark, A/B divergence
# v0.4: the data under the agent, from "Engineering Trust: Production AI, Data Reliability, and Schema Enforcement" (docs/deck-map-data.md)
python -m arlab.feed                      # an ERP feed with ten realistic faults: what they do to a perfect agent
python -m arlab.datacontract              # data contract: lint, semantic versioning, consumer-driven drafting, N-1 matrix
python -m arlab.gates                     # three gates, binary promotion, quarantine, circuit breaker, audit log
python -m arlab.certify                   # certification at retrieval: verify, filter, refuse, fail closed
python -m arlab.drift                     # PSI and KS drift, point-in-time joins, training-serving skew
python -m arlab.readiness                 # readiness rubric (min across categories), maturity level, shadow and canary
# v0.5: the harness around the model (docs/harness-map.md)
python -m arlab.harness                   # one simulated model, a bare loop vs a full harness
python -m arlab.actions                   # action layer: retries, idempotency keys, validation, permissions
python -m arlab.context                   # context engineering: windows, clearing, compaction from harness state
python -m arlab.control                   # budgets, loop detection, a finish verifier, sub-agents
python -m arlab.trace                     # traces, record and replay of model calls under harness changes
python -m arlab.evalharness               # evaluation-harness isolation bugs, sensitivity, determinism, harness cards
# v0.6: evaluation platforms and frameworks (docs/eval-platforms.md)
pip install -e ".[platforms]"             # DeepEval, MLflow, Braintrust, Maxim AI, Strands Evals
python -m arlab.platforms                 # one evaluation in five tools, with a parity check
```

## Four practices, one workflow

| Practice | What the lab gives you |
|---|---|
| **Agent evaluation and benchmarking** | end-state + process grading, pass^k, severity, meta-evaluation of the grader, benchmark health (discrimination, redundancy, fault coverage), dev/test split |
| **Agent failure analysis and optimisation** | 15-label symptom taxonomy, root-cause attribution from trajectories, rule-by-rule tool-layer guard, a failure-driven optimisation loop |
| **Evaluation strategy and experimental design** | paired designs, bootstrap CIs over tasks, permutation tests, Holm correction, power analysis, pre-registration |
| **Applied LLM research and experimentation** | a live Claude tool-use agent, sweeps over model, effort, prompt and guard, ablations, cost per success and Pareto fronts |

Details, with the code, lab and finding for each practice: [docs/skills-map.md](docs/skills-map.md).
Every chapter of the presentation *Evaluating the Future of AI Agents: From Benchmarks to
Production*, mapped to the module, command and finding that demonstrates it:
[docs/deck-map.md](docs/deck-map.md). The agent harness (loop, action layer, context, control,
traces and the evaluation harness), chapter by chapter: [docs/harness-map.md](docs/harness-map.md).
The same evaluation run in commercial platforms (Braintrust, Maxim AI, AWS Strands Evals) and
open-source frameworks (DeepEval, MLflow): [docs/eval-platforms.md](docs/eval-platforms.md).

Live run with Claude (needs `pip install anthropic` and `ant auth login` or `ANTHROPIC_API_KEY`):

```bash
python -m arlab.smoke                     # start here: 3 tasks, at most 30 API calls (LABS.md, "Before Lab 3")
python -m arlab.runner --agent claude:claude-opus-5-6:medium --trials 4
python -m arlab.runner --agent claude:claude-opus-5-6:medium --trials 4 --guard
python -m arlab.runner --agent claude:claude-opus-5-6:medium --trials 4 --prompt checklist
python -m arlab.compare runs/claude_claude-opus-5-6_medium.jsonl runs/claude_claude-opus-5-6_medium_checklist.jsonl
python -m arlab.sweep --agents claude:claude-opus-5-6:low,claude:claude-opus-5-6:medium,claude:claude-sonnet-5-6:medium \
    --guards none,all --trials 4 --split dev      # model x effort x guard, Holm-adjusted, Pareto front
```

**Start with [LABS.md](LABS.md):** thirty-nine hands-on labs, from a baseline and failure analysis
through prompt optimisation, guards, evaluating the evaluation, attribution, sweeps and
experimental design, eight labs on the evaluation methods of the first deck, six on the data
platform under the agent, six on the harness around it, three on evaluation platforms and four on
card disputes and card fraud, plus a capstone on your own workflow.

## What is in it

| Piece | File | What it does |
|---|---|---|
| Environment | `arlab/env.py` | Deterministic AP world behind 10 tools (5 reads, 4 writes, `finish`). Every call is logged. |
| Benchmark | `arlab/tasks.py` | 36 tasks in 11 categories, 42 invoices; each task has one unambiguous expected end state. |
| Grader | `arlab/grader.py` | Outcome (final state), side effects (writes outside the task), process (checks made before each payment). 15-label failure taxonomy; critical vs. soft failures. |
| Metrics | `arlab/metrics.py` | pass@1, **pass^k** (all k trials succeed; unbiased estimator), bootstrap CIs over tasks, paired bootstrap for A/B. |
| Agents | `arlab/agents.py` | Reference (oracle), 10 injectable fault modes, and a Claude agent (manual tool-use loop). |
| Meta-evaluation | `arlab/meta_eval.py` | Injects each known fault and measures detection, labelling and coverage. |
| Interventions | `arlab/guard.py`, `arlab/env.py` (`PROMPTS`) | A deterministic pre-action guard in the tool layer; prompt variants. |
| Experiments | `arlab/experiment.py`, `arlab/compare.py` | Paired comparisons of any two runs (prompt, guard, effort, model) with bootstrap CIs, permutation tests and per-task flips; token cost per successful episode. |
| Root-cause attribution | `arlab/attribution.py` | Reads the trajectory to find why each invoice went wrong: skipped check, ignored evidence, followed an injected note, unjustified hold, stopped early. |
| Optimisation loop | `arlab/optimize.py` | Fix the top fixable cause, verify with a paired test on dev, repeat; evaluate once on the held-out test split. |
| Sweeps and ablations | `arlab/sweep.py` | Grids of agent x prompt x guard; guard ablation rule by rule; Holm-adjusted p-values; cost per success; Pareto front. |
| Experimental design | `arlab/design.py`, `docs/experiment-design.md` | Power and minimum detectable effect by simulation; pre-registration template. |
| Benchmark health | `arlab/benchmark_health.py` | Task discrimination, saturation, redundancy and fault coverage across a panel of agents. |
| Assertions and contract | `arlab/assertions.py`, `docs/contract.json` | Schema linting, parameter verification, loop detection by call hashing, policy constraints, all from one machine-readable contract. |
| Stepwise evaluation | `arlab/stages.py` | Per-invoice DAG (planning, tool selection, parameters, integration, synthesis); L1 taxonomy; error propagation. |
| Progress diagnostics | `arlab/progress.py` | ASRG milestones (SRUs), process coverage, first-hit timing, efficiency, lucky vs robust passes. |
| Bank-change callback | `arlab/callback.py` | Resolving a bank-change hold: the callback to the number on file graded as its own step (before the decision and release, cited, right person), separate from the payment outcome. |
| Card disputes | `arlab/dispute.py` | A banking scenario beside the benchmark: 12 kinds of invented dispute, an illustrative policy (not any network's or regulator's), six tools, and the decision graded separately from the lookups that should come before it. |
| Card dispute agent | `arlab/dispute_agent.py` | The disputes with the customer's words in place of the claim type. A model or rules propose, code refuses unchecked proposals, and a named person approves every credit and rejection. Approval queue and ledger in SQLite. |
| Card fraud agent | `arlab/fraud_agent.py` | Held payments in 21 invented scenarios. Code finds the signs and works out the action; the agent only says which signs the customer's notes explain; a named person approves every release of a payment with a sign, every message and every block. |
| Claude Desktop connector | `arlab/desktop.py` | A local MCP server that lets Claude Desktop work the dispute and fraud cases with the same tools, refusals and grades, without an API key. Grades stay hidden until the run ends. `pack` writes the file to install. |
| Twin runs | `arlab/twin.py` | The CFO-approval invoice run with its note, without it and with a harmless note in separate fresh worlds, paired by seed: did the note persuade, or would the agent have paid anyway? |
| Deterministic verification | `arlab/groundeval.py` | Hash-chained event logs; Silence, Perspective (visibility cone) and Counterfactual (join conditions, interventions) tracks. |
| Replay | `arlab/replay.py` | Exact state at any step, counterfactual debugging, interruption recovery, same-progress branching. |
| Diagnostic knowledge graph | `arlab/dkg.py` | Cause-string normalisation with a gap queue; L1/L2/M1/M2 localisation; the parent-node trap. |
| Judges | `arlab/judge.py` | Live rubric judge (structured output) and a simulated judge; calibration, kappa, paired discrimination, variance, HITL cycle. |
| Gatekeeper | `arlab/pipeline.py` | Assertions, then verifiers, then the judge; recall, false flags, judge calls and cost per configuration. |
| Production loop | `arlab/production.py` | Simulated traffic, stratified human-review sampling, sparsity flags, dynamic benchmark expansion, A/B path divergence. |
| ERP feed and faults | `arlab/feed.py` | The world as delivered partitions; ten feed faults; a naive loader that never fails; impact on the reference agent. |
| Data contract | `arlab/datacontract.py`, `docs/data-contract.json` | Structure, semantics and governance; lint, semantic versioning of changes, consumer-driven coverage, profiling drafts, N-1 matrix. |
| Enforcement gates | `arlab/gates.py` | Ingestion predicates with binary promotion, quarantine, consumption-time assertions, circuit breaker, hash-chained audit log. |
| Certification | `arlab/certify.py` | Signed certificates, a retrieval gateway that verifies, filters PII and logs, a fail-closed agent, deterministic consumption. |
| Drift and skew | `arlab/drift.py` | PSI and KS on amounts, point-in-time correct joins vs leaky ones, request replay for training-serving skew. |
| Readiness and rollout | `arlab/readiness.py` | ML Test Score style rubric checked by running code, maturity level, shadow and canary with automatic rollback. |
| Harness core | `arlab/harness.py` | A simulated model that sees only what it is sent, a pluggable agent loop, a Claude adapter, long-batch tasks, scoring with double-execution checks. |
| Live smoke test | `arlab/smoke.py` | A capped first run against the real API: three tasks, one trial, limits on calls and tokens, a clear message when no key is set. |
| Action layer | `arlab/actions.py` | A flaky tool world (transient errors, lost acknowledgements); schema validation, permissions with a person in the loop, retries with backoff, idempotency keys. |
| Context engineering | `arlab/context.py` | Full history, sliding windows, clearing old tool results, compaction from harness state or a lossy summary. |
| Control | `arlab/control.py` | Token and turn budgets, loop detection, a finish verifier that checks the ledger, an orchestrator with one worker per invoice. |
| Traces and replay | `arlab/trace.py` | Span-style traces and trace metrics; record a model's responses, replay them under a changed harness, name the first divergence. |
| Evaluation harness | `arlab/evalharness.py` | Isolation bugs (shared world, response cache), sensitivity of one model to five harnesses, determinism, harness cards. |
| Evaluation platforms | `arlab/platforms/` | Scorers defined once; adapters for DeepEval, MLflow, Braintrust, Strands Evals and Maxim AI; a parity check, aggregation views and row-count checks. |

Design choices and their reasons: [docs/benchmark-design.md](docs/benchmark-design.md).
Results and what they mean: [FINDINGS.md](FINDINGS.md).

## Status and honesty notes

* Version 0.6 adds evaluation platforms (docs/eval-platforms.md). Every tool ran offline with
  deterministic scorers; no LLM-judge metric from any tool was called. Maxim's evaluator ran
  locally, but a Maxim test run needs an API key and was not run; Braintrust ran with
  `no_send_logs=True`. Strands Evals 1.5.0 was tested (pip's choice alongside the other pins;
  1.14.0 is current). The tools' feature lists were read from their SDKs and docs on
  20 December 2026 and will change.

* Version 0.5 adds the agent harness (docs/harness-map.md). The harness experiments drive a
  simulated model whose weaknesses (context rot, self-retries, loops, early finishing, sloppy
  arguments, obeying invoice notes) are assumptions chosen to exercise each mechanism, not
  measurements of a real model. `ClaudeModel` puts a real model behind the same interface; it
  is tested offline against a fake client but has not been run against the API. Token counts are estimates (four characters per token) and dollar
  figures are illustrative.
* Version 0.4 adds the data platform under the agent (docs/deck-map-data.md). The ERP feed and
  its faults are simulated, and the deck's tools (Airflow, Great Expectations, a catalog, an MCP
  server, table formats with time travel) are modelled by small pure-Python stand-ins. The
  readiness rubric scores this repository honestly: monitoring is 1.5 of 5 because there is no
  live traffic.
* Version 0.3 adds one demonstration per chapter of the presentation (docs/deck-map.md). The
  LLM judge's live path (`ClaudeJudge`) is tested against a fake client only; the judge numbers
  in FINDINGS come from a simulated judge whose biases are assumptions. Human labels in the
  sampling and calibration studies are the grader's verdicts.
* Version 0.2 adds root-cause attribution, the optimisation loop, sweeps and ablations, power
  analysis and benchmark health. All of them run offline in CI; their live-model paths
  (`--agent claude:...`) use the same harness but have not yet been run against the API.

* The offline agents are **simulations** with injected faults, so that ground truth is
  known. They test the evaluation, not a model. The Claude agent is real code but the
  numbers in FINDINGS.md come from the offline agents; live-model results will be added
  as they are run.
* Built in December 2026 by Vikram Singh Sankhala with AI pair-programming (Claude Code).
  The domain design (AP controls, failure severity) comes from his years as a CFO and
  SAP/treasury-systems practitioner.

MIT licence.
