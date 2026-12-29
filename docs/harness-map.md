# Harness map: the loop around the model, demonstrated in code

Version 0.5 adds the agent harness: the code between a model and the world. Until now the
agents in this lab were either scripted (they did not need a harness) or a live Claude loop
written once in `agents.py`. Here the harness becomes the object of study. A simulated model
(`SimModel`) sees only the messages the harness sends it and chooses its next tool call from
them, as a real model must, and its weaknesses are explicit parameters: context rot, retrying a
failed call, getting stuck in a loop, finishing early, sloppy arguments, obeying text inside an
invoice. Each harness mechanism is then tested against the failure it exists to catch.

Those weaknesses are assumptions about LLM agents, chosen to be plausible, not measurements of
any model. The numbers below describe this lab. `ClaudeModel` puts a real model behind the same
interface; it is tested against a fake client but was not run here (no API key in this repository's
sessions). `python -m arlab.smoke` is the first live run, and Lab 27 goes on from there.

| Textbook chapter | Lab module (functions) | Command | What it shows here |
|---|---|---|---|
| 23. The harness: what turns a model into an agent | `harness.py` (`SimModel`, `View`, `Harness`, `RunState`, `ClaudeModel`, `run_suite`, `long_tasks`) | `python -m arlab.harness` | the same model, a bare loop vs a full harness, flaky tools: pass 0.872 vs 0.987, tokens per episode 29,097 vs 21,610 |
| 24. The action layer: validation, permissions, retries and idempotency | `actions.py` (`FlakyEnv`, `validate_args`, `ActionLayer`) | `python -m arlab.actions` | a lost acknowledgement plus the model's own retry pays 5 invoices twice; harness retries do not help; idempotency keys bring it to 0; schema validation turns 6 crashes into corrections; denying one tool removes every injection-driven bank change |
| 25. Context engineering: windows, clearing and compaction | `context.py` (`Full`, `Window`, `ClearToolResults`, `Compact`) | `python -m arlab.context` | on 9- and 14-invoice batches: full history 0.50 (rot, then overflow), window that drops the task 0.00, model-written summary 0.40, pinned window 0.80, ledger compaction 0.80 with 18% fewer tokens than the pinned window |
| 26. Control: budgets, loops, stop hooks and sub-agents | `control.py` (`TokenBudget`, `TurnBudget`, `LoopDetector`, `FinishVerifier`, `run_subagents`) | `python -m arlab.control` | a turn budget cuts a loop's cost 4x but not its failures; a loop detector fixes them (0.667 to 1.000); a finish verifier turns 0.238 into 1.000; one worker per invoice avoids rot at half the tokens of compaction |
| 27. Observability: traces, record and replay | `trace.py` (`Tracer`, `RecordingModel`, `ReplayModel`, `replay_check`) | `python -m arlab.trace` | 776 trace events for 39 episodes; replay under a changed loop threshold is exact for all 39, a compaction change diverges on 3, a one-line prompt change on all 39, each with the turn and message named |
| 28. The evaluation harness: isolation, sensitivity and the harness card | `evalharness.py` (`run_leaky_world`, `CachedModel`, `records_hash`, `comparable`) | `python -m arlab.evalharness` | a shared world raises a weak model's pass from 0.885 to 0.949; a response cache makes pass^4 equal pass; five harnesses move one model from 0.853 to 0.987; identical seeds give identical records; differing harness cards block a comparison |

Where earlier modules were already harness code:

| Earlier module | The harness part it was |
|---|---|
| `agents.ClaudeAgent` | a minimal manual tool-use loop (Chapter 1); `harness.Harness` generalises it |
| `guard.py` | business-rule checks at the tool boundary, part of the action layer (Chapter 13) |
| `runner.py` | the evaluation harness: one fresh world per episode (`APEnv.from_world` deep-copies) |
| `replay.py` | counterfactual replay of a trajectory (Chapter 12); `trace.py` replays the model instead |
| `certify.py` | fail-closed retrieval, a permission layer for reads (Chapter 21) |
