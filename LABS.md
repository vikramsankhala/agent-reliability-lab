# Hands-on labs: optimising an enterprise agent

Eight labs, about 90 minutes each, that take one agent from "it works in the demo" to a
measured, defensible improvement. Labs 1, 2, 5 and 7 run fully offline. Labs 3, 4, 6 and 8
need Claude API access: `pip install anthropic`, then `ant auth login` (or set
`ANTHROPIC_API_KEY`). A full live run of 36 tasks × 4 trials is a few hundred short episodes;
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

Exercise: explain in two sentences why strict pass is 0.75 while pass@1 is 0.93.

## Lab 3. Baseline a real model
Goal: a first honest number for a live agent.
1. `python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4`
2. `python -m arlab.report runs/claude_claude-opus-5-5_medium.jsonl > reports/baseline.md`
3. Note pass@1 with its CI, pass^4, critical rate and tokens per successful episode.

Exercise: read three failing trajectories and label each one yourself *before* looking at
the grader's label. Where you disagree, who is right?

## Lab 4. Optimise the prompt
Goal: test whether scaffolding in the prompt helps.
1. `python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4 --prompt checklist`
2. `python -m arlab.compare runs/claude_claude-opus-5-5_medium.jsonl runs/claude_claude-opus-5-5_medium_checklist.jsonl`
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
  python -m arlab.runner --agent claude:claude-opus-5-5:$effort --trials 4 --guard
done
python -m arlab.runner --agent claude:claude-sonnet-5-5:medium --trials 4 --guard
```
Compare pass^4, critical rate and tokens per successful episode. Set a bar first (for
example: critical rate 0 and pass^4 ≥ 0.9), then choose.

Exercise: write a one-page recommendation for the finance director, using the numbers.

---

## Capstone
Pick one workflow from your own organisation (procurement approvals, expense claims, KYC,
customer refunds). Write its policy, 20 tasks with one unambiguous end state each, a
reference agent that scores 100%, and run Labs 3 to 8 on it.
