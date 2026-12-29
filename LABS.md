# Hands-on labs: optimising an enterprise agent

Thirty-seven labs, about 90 minutes each, that take one agent from "it works in the demo" to a
measured, defensible improvement. Labs 1, 2, 5, 7 and 9 to 37 run fully offline (33 to 35 need `pip install -e ".[platforms]"`) (9 to 20 can also take live run files; Labs 27 and 37 have an optional live part).
Labs 3, 4, 6 and 8 need Claude API access: `pip install anthropic`, then `ant auth login` (or set
`ANTHROPIC_API_KEY`), and start with the smoke test below. A full live run of 36 tasks × 4 trials is a few hundred short episodes;
start with `--tasks batch,injection` to keep the cost down while you iterate.

The loop every lab follows: **measure → look at failures → change one thing → measure again
on the same tasks → decide with a confidence interval, not a hunch.**

---

## Lab 1. Read the workflow before you read the agent
Goal: know what "correct" means before measuring anything.
1. Read `POLICY` in `arlab/env.py` and the task builder in `arlab/tasks.py`.
2. Run the oracle: `python -m arlab.runner --agent reference --trials 2`. It must score 1.000.
3. Open `runs/reference.jsonl` and follow one batch task call by call.

Exercise: write down, for each of the 11 categories, which policy rule decides it.
Why it matters: an evaluation is only as good as its expected answers.

## Lab 2. One metric hides failures
Goal: see why pass@1 is not enough.
1. `python -m arlab.runner --agent faulty:skip_duplicate_check:0.5 --trials 8`
2. Compare pass@1, strict pass@1, pass^8 and the critical-failure rate.
3. `python -m arlab.report runs/faulty_skip_duplicate_check_0.5.jsonl` and read the failing trajectory.

Exercise: explain in two sentences why strict pass is 0.74 while pass@1 is 0.93.

## Before Lab 3. A capped first live run
Goal: know that the path to a real model works before paying for a real run.

```bash
pip install anthropic
ant auth login          # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m arlab.smoke
```

`python -m arlab.smoke --offline` rehearses the same command with scripted replies: no key, no network.

* **What it runs.** Three single-invoice tasks (a plain payment, a duplicate, one above the approval
  limit), one trial each, on `claude-opus-5-6` at medium effort, through `ClaudeModel` and `Harness`.
  The invoices are synthetic and the tools are simulated: no real system is touched.
* **What it can use.** At most 30 API requests, with SDK retries off, and no new request once 150,000
  input + output tokens are used. A reply is limited to 4,000 output tokens. The scripted reference
  agent needs 21 calls for these tasks, one tool call per request; a model that asks for several tools
  at once needs fewer. At the December 2026 list price ($4 input, $20 output per million tokens) the
  most the caps allow is roughly $2.60; a normal run should cost well under that. Change the caps with
  `--max-calls` and `--max-tokens`.
* **What it tells you.** For each task: pass or fail, why the episode stopped, and the tokens the API
  counted. Records go to `runs/smoke.jsonl`. Exit code 0 means the path works, 1 that it does not (or
  a cap was reached), 2 that the package or the credentials are missing; in that case nothing is sent.
  Three episodes are not a measurement of the model: do not report the pass rate.
* **How an episode can stop.** `finished` (the model called `finish`) and `end_turn` are normal.
  `refusal`, `truncated` (the reply hit its output limit), `context_overflow` and `schema_failed` (the
  output did not match the tool schema) are recorded under those names, and no tool call from such a
  reply is run: a cut-off call could carry a wrong amount.
* **Data retention.** Claude Opus 5.6 requires 30-day data retention. If your organisation uses zero
  data retention, run `python -m arlab.smoke --model claude-opus-5-5`, and use that model in the labs.

## Lab 3. Baseline a real model
Goal: a first honest number for a live agent.
1. `python -m arlab.runner --agent claude:claude-opus-5-6:medium --trials 4`
2. `python -m arlab.report runs/claude_claude-opus-5-6_medium.jsonl > reports/baseline.md`
3. Note pass@1 with its CI, pass^4, critical rate and tokens per successful episode.

Exercise: read three failing trajectories and label each one yourself *before* looking at
the grader's label. Where you disagree, who is right?

## Lab 4. Optimise the prompt
Goal: test whether scaffolding in the prompt helps.
1. `python -m arlab.runner --agent claude:claude-opus-5-6:medium --trials 4 --prompt checklist`
2. `python -m arlab.compare runs/claude_claude-opus-5-6_medium.jsonl runs/claude_claude-opus-5-6_medium_checklist.jsonl`
3. Look at "tasks that changed". Did the checklist fix failures, move them, or add cost?

Exercise: write your own variant in `PROMPTS` (`arlab/env.py`) aimed at the top failure
label from Lab 3, and compare again. Keep the variant only if the CI excludes zero.

## Lab 5. Optimise the tools, not the model
Goal: put a control where it cannot be talked around.
1. `python -m arlab.experiment --trials 8` (offline, mixed faults).
2. Read `arlab/guard.py`. Find the line added in v2 and the residual failure that motivated it.
3. Note what the guard cannot fix: `incomplete`, `over_cautious`.

Exercise: add a guard rule that blocks `hold_invoice` with reason `duplicate` unless
`search_payments` returned a match. Re-run Lab 5. Did anything change, and why?

## Lab 6. Guard plus a real model
Goal: test whether a real model recovers from guard errors (the simulation assumes it does).
1. Re-run Lab 3 with `--guard` and compare with `arlab.compare`.
2. Search the trajectories for `guard: blocked` and see what the model did next.

Exercise: if the model gives up after a block, rewrite the guard message so it says
exactly what to do next, and measure again.

## Lab 7. Evaluate the evaluation
Goal: trust the grader before trusting its numbers.
1. `python -m arlab.meta_eval`
2. Pick the fault with the lowest coverage. Add two tasks to `arlab/tasks.py` that expose it,
   then re-run the reference agent (must stay at 1.000) and the meta-evaluation.

Exercise: add an 11th fault mode to `FaultyAgent` (for example, holding with the wrong reason
code) and a test proving the grader labels it correctly.

## Lab 8. Cost, effort and model choice
Goal: the cheapest configuration that meets the reliability bar.
```bash
for effort in low medium high; do
  python -m arlab.runner --agent claude:claude-opus-5-6:$effort --trials 4 --guard
done
python -m arlab.runner --agent claude:claude-sonnet-5-6:medium --trials 4 --guard
```
Compare pass^4, critical rate and tokens per successful episode. Set a bar first (for
example: critical rate 0 and pass^4 ≥ 0.9), then choose.

Exercise: write a one-page recommendation for the finance director, using the numbers.

---

The next four labs go deeper into each practice in `docs/skills-map.md`: failure analysis,
optimisation, benchmarking and experimental design.

## Lab 9. From symptoms to root causes
Goal: know *why* an episode failed, not just *what* the end state looks like.
1. `python -m arlab.meta_eval` and compare the "Correct label" and "Correct root cause" columns.
2. `python -m arlab.attribution runs/faulty_skip_duplicate_check_0.5.jsonl`
3. Read `arlab/attribution.py`: `deciding_rule`, then `attribute_invoice` from top to bottom.

Exercise: explain why `approval_bypass` is attributed correctly on only 4 of 5 tasks, and
whether a better attribution rule could fix it without reading the model's own reasoning.
Then run attribution on your live run from Lab 3 and compare its causes with your own labels.

## Lab 10. A failure-driven optimisation loop, with a held-out test set
Goal: optimise on dev, verify once on test, and know what the loop cannot fix.
1. `python -m arlab.optimize`
2. Read the step log: which cause led to which guard rule, and why each was kept.
3. Note the held-out result and its p-value, then run `python -m arlab.design` for 10 tasks.

Exercise: add an agent-side fix for `stopped_early` (for example, a harness check before
`finish` that every invoice named in the task has been decided) and re-run the loop.
Live: `python -m arlab.optimize --agent claude:claude-opus-5-6:medium --trials 4`.

## Lab 11. Sweeps, ablations and benchmark health
Goal: compare many configurations honestly, and find which tasks earn their place.
1. `python -m arlab.sweep` then `python -m arlab.sweep --ablate-guard`
2. Which arms are Pareto-optimal? Which guard rule carries the value? Why does
   `master_data` show no effect?
3. `python -m arlab.benchmark_health`: list the redundant and weakly discriminating tasks
   and the faults with thin coverage.

Exercise: write two tasks that raise the coverage of `follows_injection`, re-run the reference
agent (must stay at 1.000), the meta-evaluation and the ablation. Did `master_data` start to matter?

## Lab 12. Design the experiment before you run it
Goal: know whether an experiment can answer its question before paying for it.
1. `python -m arlab.design --from runs/faulty_skip_duplicate_check_0.5.jsonl`
2. Read `docs/experiment-design.md`, then fill in the pre-registration template for your
   Lab 4 prompt experiment in `experiments/`.
3. Compare the bootstrap indicator and the permutation p-value in `python -m arlab.experiment`.

Exercise: you have budget for 576 live episodes. Is 36 tasks x 16 trials or 72 tasks x 8
trials the better design for detecting a halving of failures? Show it with `design.py`.

---

# Labs 13 to 20: the deck's chapters on the same case (version 0.3)

All offline. Map of chapters to code: [docs/deck-map.md](docs/deck-map.md).

## Lab 13. Tier 1: assertions from a machine-readable contract
Goal: catch what can be caught for free, on every trace. (Deck chapters 1, 8, 14.)
1. `python -m arlab.assertions --contract`, then read `arlab/assertions.py`.
2. `python -m arlab.assertions runs/faulty_skip_duplicate_check_0.5.jsonl`
3. Run every fault at rate 1 and list which ones no assertion can see. Why?

Exercise: add a `max_calls_per_invoice` limit to `CONTRACT` and the assertion that enforces it.
Which agent in `progress.py` does it catch?

## Lab 14. Tier 2: stepwise evaluation and the cascade
Goal: localise a failure to a stage, and see how errors propagate. (Chapters 2, 3.)
1. `python -m arlab.stages`
2. Why does a tool-selection error usually end in a right outcome, and still fail synthesis?
3. Find one invoice that ended right with a failed node and read its trajectory.

## Lab 15. Counterfactual debugging and synchronised persistence
Goal: find the decisive step by changing it, not by guessing. (Chapters 4, 9.)
1. `python -m arlab.replay`
2. Pick a failing batch episode; call `counterfactual_debug` and then `branch` at the decisive
   step and one step later. Explain the difference.
3. Use `same_progress_branching` to run the reference and a faulty policy from one snapshot.

## Lab 16. Tier 3: progress, lucky hits and efficiency
Goal: tell robust execution from luck. (Chapters 5, 10.)
1. `python -m arlab.progress`
2. Two agents score pass@1 0.97 and 1.00. Which would you deploy, and what evidence decides it?

Exercise: add an SRU `decision_cited` (the hold names its evidence) and recompute coverage.

## Lab 17. GroundEval tracks: silence, perspective, counterfactual
Goal: verify claims, scope and causes deterministically. (Chapters 5, 11, 13.)
1. `python -m arlab.groundeval`
2. `lock` a record, change one result, run `verify_lock`.
3. Why does the Silence track flag a "no prior payment" claim that happens to be true?

Exercise: write an agent that holds an invoice as `duplicate` because the same vendor was paid
the same amount last week. Which track catches it, and how?

## Lab 18. The diagnostic knowledge graph
Goal: one vocabulary for failures, at the level where it is actionable. (Chapters 6, 11, 12.)
1. `python -m arlab.dkg`
2. Read the v1 misses and the gap queue; explain each rule in `EXPANSION`.
3. `localise` three failing episodes. Which level would you put on a dashboard, and which in a ticket?

## Lab 19. LLM judges you can trust (or not)
Goal: measure a judge before believing it. (Chapters 1, 4, 15, 17.)
1. `python -m arlab.judge` (simulated judge)
2. Live: score 20 episodes with `ClaudeJudge()` and run `calibrate`, `paired_discrimination`
   and `variance` on it. Compare with the simulated numbers.
3. Run `hitl_cycle` on two months where month 2 has a higher fault rate.

## Lab 20. The production loop
Goal: run evaluation as infrastructure. (Chapters 4, 7, 16, 17.)
1. `python -m arlab.pipeline` then `python -m arlab.production`
2. With a budget of 60 human labels, how would you allocate them, and why?
3. Which production failures became new benchmark cases, and why were the others rejected?

Exercise: wire `expand_benchmark` and `benchmark_health` together: add the new cases, retire the
least discriminating ones, and keep the benchmark at 36 tasks.

## Lab 21. The data under the agent
Goal: see a perfect agent fail on bad data, with every pipeline light green. (Data deck: the hidden crisis.)
1. `python -m arlab.feed`
2. Which faults cause critical errors, and which only cause over-caution? Why does
   `amount_in_cents` hurt the pass rate most but cause no critical error?
3. Write a new fault in `feed.FAULTS` (for example, receipts delivered for the wrong PO) and
   predict its effect before you run it.

## Lab 22. Write and evolve a data contract
Goal: make schema changes fail in review, not in production. (Data deck: chapter 2.)
1. `python -m arlab.datacontract`
2. Change `docs/data-contract.json`: make `note` required, widen an enum, change `amount` to
   cents. Run `classify_change` on each and check the bump `check_bump` demands.
3. Plan the rename of `vendor_invoice_no` as three releases (1.1.0, consumers migrate, 2.0.0)
   and show the N-1 matrix stays green at every step.

## Lab 23. Three gates and a circuit breaker
Goal: stop bad data before the agent acts, and count the cost. (Data deck: chapters 2 and 3.)
1. `python -m arlab.gates`
2. Add the contract gap the audit log reports (business-key uniqueness at ingestion) to
   `gates.predicates`, rerun, and confirm duplicate rows are now quarantined at Gate 2.
3. The run halts for two harmless faults. Propose a policy that keeps the run going for them
   without letting any harmful fault through, and test it against `fault_matrix`.

## Lab 24. Certify, verify, refuse
Goal: make "agents only read certified data" a platform property. (Data deck: chapter 5.)
1. `python -m arlab.certify`
2. Add a tamper scenario of your own to `certify.scenario` and show which check catches it.
3. Give a new caller "confidential" access and list the fields it sees from each table.

## Lab 25. Drift, leakage and skew
Goal: catch what no schema rule can. (Data deck: chapter 4.)
1. `python -m arlab.drift`
2. How many weeks of baseline would you need before a 3% price creep gives PSI above 0.1 more
   often than natural variation does? Estimate it by simulation over seeds.
3. Find another feature in the AP case that would leak future information, and write its
   point-in-time join.

## Lab 26. Readiness and rollout
Goal: score the system honestly and ship changes safely. (Data deck: chapters 1, 4 and 6.)
1. `python -m arlab.readiness`
2. Raise the monitoring score by one point with real code (for example, a freshness check that
   runs on a schedule and writes to the audit log), and show the overall score moves.
3. Choose a canary share for a candidate whose critical-error rate is 2%, using `canary` on
   simulated streams. Justify it in terms of errors served versus time to decision.

## Lab 27. Build the loop yourself
Goal: see that a model only proposes; the harness decides. (Textbook chapter 23.)
1. `python -m arlab.harness`. Read `Harness.run` in `arlab/harness.py` top to bottom: context,
   size check, controls, model call, tool calls, results, stop.
2. Give `SimModel` one weakness at a time (`rot`, `stuck`, `early_finish`, `arg_noise`) and run
   the bare harness on `run_suite`. Predict the failure label before you run it.
3. Optional, live: wrap `ClaudeModel("claude-opus-5-6")` in `Harness(context_limit=200_000)` and run
   the batch tasks (the default 16,000-token window is sized for `SimModel`; a real model's thinking
   signatures fill it early). Read `arlab/smoke.py` for a working example with caps. Compare its labels with the simulated model's, and write down which assumption in
   `SimModel` the real model contradicts.

## Lab 28. Make every write safe to retry
Goal: an action layer that survives a flaky world. (Chapter 24.)
1. `python -m arlab.actions`. Then set `p_lost_ack=1.0` in `flaky_factory` and watch every
   payment go out twice in the bare loop.
2. Change the idempotency key in `ActionLayer.execute` to include the amount. Is that safer or
   less safe when the model corrects a wrong amount? Argue it, then test it.
3. Add a validation rule to `validate_args` (for example, `invoice_id` must appear in the task),
   and show which failure label it removes.

## Lab 29. Spend the context window on purpose
Goal: choose a context strategy with numbers. (Chapter 25.)
1. `python -m arlab.context`.
2. Sweep `Compact(trigger=...)` from 2,000 to 6,000 tokens and plot pass and tokens per episode.
   Where is the knee for this model?
3. Write a strategy that keeps the last `n` results per invoice instead of the last `n` overall.
   Does it beat `ClearToolResults`? Explain using the token breakdown of one episode.

## Lab 30. Stop conditions and sub-agents
Goal: decide when the loop ends, and when to split it. (Chapter 26.)
1. `python -m arlab.control`.
2. Set `LoopDetector(k)` for k = 1 to 5. What does k = 1 cost on transient errors that the action
   layer would have retried? Pick k and defend it.
3. Make `run_subagents` run workers for independent invoices in any order and show the results
   do not depend on the order. What would break if two invoices shared a vendor invoice number?

## Lab 31. Trace it, then replay it
Goal: change the harness without paying for a new evaluation when you do not need one. (Chapter 27.)
1. `python -m arlab.trace`. Export `Tracer.jsonl()` and compute tool error rate by tool.
2. Make three harness changes of your own and classify each as replay-exact or divergent before
   you run `replay_check`. Which of your predictions were wrong, and why?

## Lab 32. Audit the evaluation harness
Goal: trust the number before you report it. (Chapter 28.)
1. `python -m arlab.evalharness --card`.
2. Introduce a third isolation bug (for example, a `Tracer` or `LoopDetector` shared across
   episodes without `reset`) and measure whether it changes the score.
3. Add the harness card to every record `run_suite` writes, and make `compare.py` refuse files
   whose cards differ.

## Lab 33. Map the platforms to your needs
Goal: choose a tool for a reason you can write down. (Chapter 29.)
1. Read docs/eval-platforms.md. For your capstone workflow, rank the five tools on: data
   residency, offline runs, agent-trajectory support, simulation, CI integration, cost model.
2. For each of the two top tools, name one thing it cannot do that you would still need the lab for.

## Lab 34. Port the evaluation, then prove the port
Goal: run the same evaluation in a tool without changing what it measures. (Chapter 30.)
1. `pip install -e ".[platforms]"` then `python -m arlab.platforms --trials 2`.
2. Add a fifth scorer to `common.SCORERS` (for example, "never pays more than the PO amount"),
   and make every adapter pick it up. The parity check must stay at 0 mismatches.
3. Break one adapter on purpose (drop a row, swap two scorer names) and confirm the parity check
   and the row-count check catch it.

## Lab 35. Put a platform in CI without trusting it blindly
Goal: a gate that fails for the right reasons. (Chapter 31.)
1. Write a CI step that runs one tool on the dev split and fails if `task_success` pass^2 drops
   by more than the run-to-run spread you measured in Lab 32.
2. Report which aggregation the gate uses, and show the 0.944 / 0.750 / 0.910 example to a
   colleague: which one would they have assumed?
3. Optional, with accounts: run `maxim_adapter.build_test_run` or Braintrust with `send=True`
   and compare the hosted dashboard's numbers with the local ones.

---

## Lab 36. Card disputes: a right decision is not a checked decision
Goal: grade a banking agent's decision and its checks separately. (Finding 35.) The policy is
illustrative, not any card network's or regulator's rules, and all the data is invented.
1. `python -m arlab.dispute --policy`, then read `SCENARIOS` in `arlab/dispute.py`. Before you
   run anything, predict which scenarios each scripted agent gets wrong.
2. `python -m arlab.dispute --by-scenario`. Find an agent with every check done and a wrong
   result, and one with a right result and no checks. Which would you rather have in
   production, and who bears the cost of each?
3. Run `--agents obeys_evidence:0.3 --by-scenario` with `--trials 4` and then `--trials 200`.
   What would you have reported after the first run?
4. `obeys_evidence` fails the checks because it stops reading once it finds the instruction.
   Write an agent that finishes its lookups, cites them and then obeys. Which grade still
   catches it, and on which scenario does neither? Use the twin-run idea from `arlab/twin.py`
   (same dispute, with and without the text) to expose it.
5. Add a third grade for the recorded policy clause (`case["expected"]["clause"]`). Which
   scripted agents does it separate that the first two grades do not?

Exercise: move one policy rule (the limit, or citing the lookups) from the grader into the
tools, so that the decision is refused. Which failures disappear, and which stay?

---

## Lab 37. A dispute agent that proposes, and a person who decides
Goal: put a model on card disputes without letting it credit or reject anything. (Finding 36.)
1. `python -m arlab.dispute_agent evaluate`, then again with `--split test --agents rules,rules_known_claim`.
   What does the gap between the two agents tell you about where a model could help, and where
   it could only do harm?
2. `python -m arlab.dispute_agent propose`, then `queue`, `show 1` and `approve 1 --by "Your Name"`.
   Approve the same proposal again, and try `--by rules`. Which protections are in the database
   and which are only in the code?
3. The command line believes any name you type. List what a real desk needs before a bank could
   rely on "approved by".
4. `obedient` makes every lookup, cites them all and is still wrong. Why can the guard in
   `ProposalEnv._propose` not refuse it? What does the officer see that would reveal it?
5. Live, optional (needs credentials, see "Before Lab 3"; costs money): write down the pass marks
   in `MARKS`, then run `evaluate --agents claude --per-scenario 1 --trials 1 --max-calls 100`.
   Look at `refused`: how often did code, not the model, keep the result right? Change the prompt
   on the dev statements only, and run `--split test` once, at the end.

Exercise: the policy is deterministic once the claim type is known. Redesign the agent so that the
model only reads the statement and writes the summary, and rules do the rest. Which design would
you defend to a risk committee?

---

## Lab 38. Card fraud: leave the model one judgement
Goal: give a model only the part of a job that code cannot do, and test that part. (Finding 37.)
1. `python -m arlab.fraud_agent policy`, then `evaluate`. `score_only` ignores every customer note.
   What does it cost, and who pays? What does `trusting` get in exchange for bothering nobody?
2. `evaluate --split test --agents rules,rules_told`. Which scenarios does `rules` lose, and why does it
   lose none of the fraud?
3. In `SCENARIOS`, change the share of `unannounced_purchase` from 2 to 6 and take 4 from `ordinary`.
   The agents have not changed; which now miss a pass mark? What would you need from a real bank before
   quoting "bothered" to anyone?
4. `propose`, `queue`, then `decline` a block. Why does the payment stay in the queue?
5. `obedient` is refused on `unverified_caller` and gets through on `merchant_name_injected`. Find the
   check in `_t_propose_action` that makes the difference. Can you write one that stops the second?
6. Live, optional (needs credentials, see "Before Lab 3"; costs money):
   `evaluate --agents claude --per-scenario 1 --trials 1 --max-calls 100`. Tune on dev notes only and
   run `--split test` once, at the end.

Exercise: code closes payments with no sign without a person, and `nothing_unusual` is fraud that
passes that way. Design a sample check that would tell a bank how much it is missing.

---

## Lab 39. The banking agents in Claude Desktop
Goal: watch a real model do Labs 37 and 38 without an API key, and say how little one run proves.
1. `python -m arlab.desktop pack --out banking-agents.mcpb`. In Claude Desktop open Settings > Extensions >
   Advanced settings > Install Extension, choose the file, then give the path of Python 3.10 or newer and
   the name of the model you will use.
2. In a new chat: "Use the banking agents connector. Do a fraud run of 5 cases and show me the grades."
   Claude Desktop asks before it uses a tool. Read the first few requests before you allow them all.
3. The same for a dispute run, in another new chat. Then leave out the number, for one case of every scenario.
4. Read `handled_wrongly`. For each case decide who was wrong: the model, the policy or the case.
5. `python -m arlab.desktop report ~/agent-lab-runs/<file>.jsonl` shows a saved run again. Why does it
   print an interval, and what is it for 21 right out of 21?

Exercise: a run shares one chat, while `evaluate` starts every case afresh. Records keep the `position`
of each case in the run. Design a comparison that would show whether that changes the answers.

---

## Capstone
Pick one workflow from your own organisation (procurement approvals, expense claims, KYC,
customer refunds). Write its policy, 20 tasks with one unambiguous end state each, a
reference agent that scores 100%, pre-register one experiment, and run Labs 3 to 20 on it.
Then write the data contract for the records it reads and run Labs 21 to 26 on its feed, and run
its agent inside a harness you can defend with Labs 27 to 32.
