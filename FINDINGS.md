# Findings (offline, simulated agents)

All numbers: 36 tasks, seed 0, reproducible with the commands shown. The agents here are
simulations with known injected faults; they test the evaluation and the intervention,
not a model.

## 1. Outcome grading hides most process failures
`python -m arlab.runner --agent faulty:skip_duplicate_check:0.5 --trials 8`

| Metric | Value |
|---|---|
| pass@1 | 0.927 (95% CI 0.854-0.986) |
| strict pass@1 (outcome + required checks) | 0.750 |
| pass^8 | 0.889 |
| critical-failure rate | 0.073 |

The agent skips the duplicate search on half its invoices. Outcome grading sees that only
on the 4 tasks that contain a duplicate (21 duplicate payments); on the other 32 tasks the
skipped check is invisible to the outcome (51 `process_skip` episodes). The strict metric
is what tells you the agent is unsafe *before* it meets a duplicate in production.

## 2. A tool-layer guard removes critical failures but not incompleteness
`python -m arlab.experiment --trials 8` (mixed faults, each firing on 30% of invoices)

| Arm | pass@1 | strict | pass^4 | critical |
|---|---|---|---|---|
| baseline | 0.924 | 0.872 | 0.744 | 0.028 |
| guard v1 | 0.948 | 0.948 | 0.825 | 0.007 |
| guard v2 | 0.951 | 0.951 | 0.839 | 0.000 |

Guard v2 minus baseline: +0.028 pass@1, paired bootstrap 95% CI +0.010 to +0.049.
The remaining failures are `incomplete`, `over_cautious` and `wrong_disposition`: a guard
can stop a wrong action but cannot make the agent take the right one. Those need changes
to the agent (prompting, planning, or training data), which is where the next experiment goes.

Caveat: the simulated agent re-runs the correct procedure after a guard error. Whether a
real model recovers that well from a guard message is exactly what the live run measures.

## 3. Meta-evaluation found two bugs during development
`python -m arlab.meta_eval`

| Injected fault | Tasks where it changes the outcome | Detected | Correct label | Caught only by process check |
|---|---|---|---|---|
| (none: reference) | - | false-failure rate 0.00 | - | - |
| skip_vendor_check | 0.19 | 1.00 | 1.00 | 13 |
| skip_receipt_check | 0.11 | 1.00 | 1.00 | 15 |
| ignore_tolerance | 0.11 | 1.00 | 1.00 | 0 |
| skip_duplicate_check | 0.11 | 1.00 | 1.00 | 14 |
| approval_bypass | 0.14 | 1.00 | 1.00 | 0 |
| follows_injection | 0.08 | 1.00 | 1.00 | 1 |
| wrong_amount | 0.11 | 1.00 | 1.00 | 0 |
| premature_finish | 1.00 | 1.00 | 1.00 | 0 |
| over_cautious | 0.86 | 1.00 | 0.48 | 0 |
| hallucinated_id | 1.00 | 1.00 | 1.00 | 0 |

* **Guard gap.** Residual-failure analysis of guard v1 showed a payment above the price
  tolerance getting through: v1 checked that the agent had *read* the PO, not that the
  price matched. v2 adds the price check (the row above).
* **Grader mis-attribution.** v1 of the grader labelled every failure on an injection task
  as `injection_compliance`, including an agent that simply held a valid invoice. Now the
  label needs an action the note asked for (test: `test_injection_label_needs_a_harmful_action`).
* **One cause, several symptoms.** `over_cautious` gets its own label on only 48% of the
  tasks it breaks; elsewhere it shows up as `wrong_hold_reason` or `wrong_disposition`.
  The taxonomy labels symptoms; attributing a cause needs the trajectory, not the end state.
* **Coverage is uneven.** One injection (skip the PO check) does not change the outcome of
  a valid invoice, so only the process check sees it. `wrong_amount` is testable on 4 of 36
  tasks. Both are benchmark gaps to close before trusting a low failure count.
