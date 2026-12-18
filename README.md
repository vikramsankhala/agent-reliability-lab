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
python -m pytest -q                       # 16 tests, offline
python -m arlab.runner --agent reference --trials 4
python -m arlab.meta_eval                 # does the evaluation catch known faults?
python -m arlab.experiment --trials 8     # does a tool-layer guard help? (paired bootstrap)
```

Live run with Claude (needs `pip install anthropic` and `ant auth login` or `ANTHROPIC_API_KEY`):

```bash
python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4
python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4 --guard
python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4 --prompt checklist
python -m arlab.compare runs/claude_claude-opus-5-5_medium.jsonl runs/claude_claude-opus-5-5_medium_checklist.jsonl
```

**Start with [LABS.md](LABS.md):** eight hands-on labs (baseline, failure analysis, prompt
optimisation, tool-layer guards, guard recovery with a real model, evaluating the evaluation,
cost/effort/model choice) and a capstone on your own workflow.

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
| Experiments | `arlab/experiment.py`, `arlab/compare.py` | Paired comparisons of any two runs (prompt, guard, effort, model) with bootstrap CIs and per-task flips; token cost per successful episode. |

Design choices and their reasons: [docs/benchmark-design.md](docs/benchmark-design.md).
Results and what they mean: [FINDINGS.md](FINDINGS.md).

## Status and honesty notes

* The offline agents are **simulations** with injected faults, so that ground truth is
  known. They test the evaluation, not a model. The Claude agent is real code but the
  numbers in FINDINGS.md come from the offline agents; live-model results will be added
  as they are run.
* Built in December 2026 by Vikram Singh Sankhala with AI pair-programming (Claude Code).
  The domain design (AP controls, failure severity) comes from his years as a CFO and
  SAP/treasury-systems practitioner.

MIT licence.
