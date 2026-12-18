# Deck map: every chapter of "Evaluating the Future of AI Agents: From Benchmarks to Production", demonstrated in code

Version 0.3 extends the lab so that each chapter of the presentation has a runnable demonstration
on the same accounts-payable case. Every command below runs offline in seconds; the numbers are
from simulated agents (see the honesty notes in the README) and describe this lab, not the
production systems the deck cites. Where the deck quotes a figure from published work, the lab
does not try to reproduce it; it measures its own.

| Deck chapter | Lab module (functions) | Command | What it shows here |
|---|---|---|---|
| Intro: the agent reliability gap | `metrics.py` (`pass_hat_k`), `grader.py` | `python -m arlab.runner --agent faulty:skip_duplicate_check:0.5 --trials 8` | pass@1 0.927 but strict pass 0.740 and pass^8 0.889: a single score hides the gap |
| 1. Evolution of evaluation frameworks | `grader.py` (state verification, reason-code matching), `assertions.py` (schema linting), `judge.py` (LLM-as-judge, prompt and sampling sensitivity) | `python -m arlab.assertions --contract`, `python -m arlab.judge` | deterministic checks give sd 0; a judge re-run on one subtle trace passes it 45% of the time (sd 0.50, simulated) |
| 2. Granular evaluation methodologies | `stages.py` (DAG: planning, tool selection, parameters, integration, synthesis), grader (reference-based) vs assertions and GroundEval (reference-free) | `python -m arlab.stages` | outcome right on 87.0% of invoice-episodes, every node right on only 75.0%; 101 invoices ended right with a failed node |
| 3. Decoding agent failures | `stages.py` (`l1_table`, `propagation_table`), `attribution.py`, `dkg.py` | `python -m arlab.stages` | our L1 shares (tool selection 59%, parameter 20%, planning 19%, integration 3%) and the cascade: a skipped check leads to an unsupported summary claim |
| 4. Experimental strategy | `replay.py` (`counterfactual_debug`), `judge.py` (`calibrate`, structured rubric, reference exposure), `production.py` (log extraction, synthetic generation, A/B) | `python -m arlab.replay` | the decisive step is found by restoring state and substituting the corrected action; it is a write in every case where something wrong was written |
| Conclusion of part one: three tiers | `pipeline.py` with `assertions.py` (tier 1), `stages.py` (tier 2), `progress.py` and `groundeval.py` (tier 3) | `python -m arlab.pipeline` | the tiers in one gatekeeper |
| 5. Advanced trajectory analytics | `progress.py` (ASRG, SRUs, coverage, first-hit, efficiency, lucky vs robust), `groundeval.py` | `python -m arlab.progress` | skip_receipt_check passes 97% of episodes, but 35% are lucky passes; a looping agent has perfect outcomes and 0.67 efficiency |
| 6. Diagnostic knowledge graphs | `dkg.py` (`raw_causes`, `normalise`, `build_graph`, `localise`) | `python -m arlab.dkg` | 1,410 raw cause strings to 10 canonical nodes; v1 rules 92.5% accurate with 21 out-of-vocabulary strings forced into wrong nodes, v2 after one review 100% and 0 (synthetic phrasings) |
| 7. The observability stack | `pipeline.py` (gates), `production.py` (`production_stream`, `expand_benchmark`, `ab_divergence`) | `python -m arlab.production` | static to dynamic benchmark: new cases generated from production failures, kept only if they discriminate; A/B divergence halves when inputs and random draws are controlled |
| 8. The cost of evaluation | `assertions.py` (parameter verification, loop detection by call hashing, policy constraints), `pipeline.py` (`compare`, `taxonomy_table`) | `python -m arlab.pipeline` | assertions -> verifiers -> judge catches 103/103 failures with 17% fewer judge calls than judge-only, which catches 84% |
| 9. Closing the feedback loop | `replay.py` (`snapshots`, `state_at`, `interrupt_and_resume`, `same_progress_branching`), `optimize.py` | `python -m arlab.replay` | the world is rebuilt exactly at any step and hashed; a crash is resumed from a checkpoint without redoing finished work |
| 10. Semantic progress diagnostics | `progress.py`, `dkg.py` (canonical vocabulary) | `python -m arlab.progress` | SRUs are task-specific, checkable and milestone-forming; the required set depends on the deciding rule |
| 11. Scaling DKGs, deterministic scoring | `groundeval.py` (`lock`, `verify_lock`, deterministic tracks), `dkg.py` (canonical mapping) | `python -m arlab.groundeval` | a hash chain seals the event log; editing one argument breaks it; scoring twice gives identical output (tested) |
| 12. The error localisation framework | `dkg.py` (`localise`: L1 symptom, L2 root cause, M1 reasoning step, M2 action; `parent_trap`) | `python -m arlab.dkg` | an L1 symptom has up to 4 different fixes under it; every L2 root cause has exactly 1 |
| 13. Trajectory evaluation tracks | `groundeval.py` (`silence`, `perspective` with the visibility `cone`, `counterfactual` with join conditions and `remove_cause` interventions) | `python -m arlab.groundeval` | an agent that reads outside its task scope passes the outcome grader 100% and fails Perspective on 70 of 72 episodes |
| 14. The assertion hierarchy | `pipeline.py` (strict order, stage attribution) | `python -m arlab.pipeline` | failure reports keep the stage and the check; counts per stage show which layer earns its keep |
| 15. Paired discrimination protocols | `judge.py` (`corrupt`, `paired_discrimination`) | `python -m arlab.judge` | clean parents vs one-step corruptions; the free-form (simulated) judge flags only 47% of dropped duplicate checks |
| 16. Operationalising evaluation | `optimize.py`, `production.py` (`frequency_priors`, `sparsity_report`), `pipeline.py` (cost) | `python -m arlab.optimize`, `python -m arlab.production` | evaluation drives the fixes; thin categories are flagged by the width of their interval rather than trusted |
| 17. Human-in-the-loop calibration and the future | `judge.py` (`hitl_cycle`), `assertions.CONTRACT` and `docs/contract.json` (machine-readable contract), `production.expand_benchmark`, `benchmark_health.py` (seed quality) | `python -m arlab.judge`, `python -m arlab.production` | monthly stratified calibration triggers recalibration above a disagreement threshold; one contract feeds assertions and the judge rubric |
| Conclusion: reliability-first engineering | CI (`.github/workflows/ci.yml`), `dkg.py` + `guard.py` (duality), `optimize.py` + `expand_benchmark` (self-healing loop) | `python -m pytest -q` | evaluation is versioned, tested and run on every push |

## Where the lab is a stand-in

* **Judges.** `SimulatedJudge` is a test double whose biases are parameters, chosen to mirror
  failure modes reported for LLM judges. The protocols are real; the judge numbers are not
  measurements until `ClaudeJudge` is run. A judge from a different model family needs another
  provider and is out of scope.
* **Humans.** Human labels in `hitl_cycle` and `sampling_study` are the grader's verdicts.
* **Raw cause strings.** `dkg.raw_causes` generates phrasings from templates, so the
  normaliser's accuracy describes those templates, not real triage notes.
* **Production.** `production_stream` is simulated traffic from fresh seeds of the same
  generator, with a category mix chosen to be skewed like real AP volume.
* **Tool landscape (chapter 1).** The lab uses no tracing platform. Its JSONL episode records
  hold what such tools store (spans as tool calls with arguments, results and order), so the
  modules here can run on exported traces with a small adapter.
