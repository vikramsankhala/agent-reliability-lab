# Experiment design and pre-registration

Every experiment in this lab follows the same five rules. They exist because agent evaluations
are small (tens of tasks), noisy (the same task can pass and fail), and expensive to run live.

1. **Tasks are the unit of analysis.** Trials of one task are correlated. CIs, tests and power
   calculations resample or simulate tasks, never trials.
2. **Pair everything.** Both arms run the same tasks with the same seeds, so task difficulty
   cancels out. `compare.py`, `experiment.py` and `sweep.py` all do this.
3. **Size the experiment first.** Run `python -m arlab.design` with the baseline you expect.
   If the effect you care about has power below 0.8, add tasks before adding trials
   (FINDINGS section 6).
4. **One primary comparison, decided in advance.** Everything else is exploratory, and a sweep
   with several arms reports Holm-adjusted p-values.
5. **Tune on dev, report on test once.** `--split dev` while iterating; `--split test` for the
   final number. A configuration chosen by looking at test results has no honest test result.

## Statistics used, and when

| Question | Method | Function |
|---|---|---|
| How uncertain is this pass rate? | percentile bootstrap over tasks | `metrics.bootstrap_ci` |
| How big is the difference between two arms? | paired bootstrap CI on per-task differences | `metrics.paired_bootstrap_diff` |
| Is the difference real? | two-sided sign-flip permutation test on per-task differences | `metrics.paired_permutation_test` |
| Several arms against one baseline? | Holm-Bonferroni adjustment | `metrics.holm` |
| Can this experiment detect the effect I care about? | power by simulation, from a real run's per-task rates | `design.simulate_power` |
| Will it be reliable every time? | pass^k, unbiased per-task estimator | `metrics.pass_hat_k` |

## Pre-registration template

Copy this into `experiments/<date>-<name>.md` and fill it in **before** the run.

```markdown
# <name>
Date: <date>   Author: <name>   Status: registered | run | reported

Hypothesis: <intervention> reduces <failure / cause> on <task categories> without increasing <cost / other failures>.
Arms: A = <baseline config>; B = <treatment config>. Same tasks, seeds, model version.
Primary metric: <pass@1 | pass^4 | critical rate> on the <dev | test> split.
Secondary metrics (exploratory): <strict pass, cost per success, cause counts>.
Effect of interest: <e.g. halve the failures: +0.04 pass@1 from 0.92>.
Sample size: <tasks> tasks x <trials> trials; power <x> from `python -m arlab.design ...`.
Decision rule: adopt B if the paired permutation p < 0.05 and the 95% CI excludes 0,
  and critical rate does not rise.
Stopping rule: one run per arm; no peeking and re-running until significant.
Known threats: <simulation assumption, confounded tasks, model version drift, cost cap>.
```

## Worked example: the guard experiment (FINDINGS section 2)

Hypothesis: a tool-layer guard reduces critical failures and raises pass@1 for an agent with
mixed faults on 30% of invoices. Primary metric: pass@1, all 36 tasks, 8 trials, paired.
Decision rule: adopt if p < 0.05 and CI excludes zero, critical rate not higher.
Result: +0.028 (95% CI +0.010 to +0.049), permutation p = 0.015, critical 0.028 to 0. Adopted.
Caveat registered in advance: the simulated agent recovers perfectly from guard messages; a
live run (Lab 6) tests that assumption.
