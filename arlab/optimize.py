"""A failure-driven optimisation loop with a dev/test split.

    measure on dev -> attribute root causes -> pick the top cause that has a tool-layer fix
    -> apply that one fix -> measure again on the same dev tasks and seeds -> keep it only if
    the paired test says it helped -> repeat -> evaluate the final configuration on test, once.

Causes with no tool-layer fix (an agent that holds valid invoices, or stops early) are reported
as agent-side work: prompt, planning or training-data changes, which this loop does not fake.

    python -m arlab.optimize                     # offline: mixed-fault agent
    python -m arlab.optimize --agent claude:claude-opus-5-5:medium --trials 4   # live
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

from . import metrics as M
from .agents import make_agent
from .attribution import attribute_all
from .experiment import MixedFaultAgent
from .runner import run_episode
from .tasks import build, split

# Root cause -> the guard rule that blocks it at the tool layer (None: needs an agent-side change).
TOOL_FIX = {"skipped_check": "checks", "ignored_evidence:tolerance": "tolerance",
            "ignored_evidence:approval": "approval", "ignored_evidence:duplicate": "checks",
            "ignored_evidence:vendor": "checks", "ignored_evidence:receipt": "checks",
            "wrong_amount_value": "amount"}
INJECTION_FIX = ["master_data", "amount", "approval", "checks"]
AGENT_FIX = {"unjustified_hold": "prompt: a hold must cite the failed check that justifies its reason code",
             "stopped_early": "harness: before finish, re-list the invoices in the task and confirm each is decided",
             "bad_identifier": "harness: after a not-found error, re-read ids from the instruction",
             "blocked_not_recovered": "guard message: say exactly which call to make next",
             "misread_evidence": "prompt: checklist naming the deciding rule before each write"}


def fix_for(cause: str, applied: frozenset) -> str | None:
    if cause == "followed_injection":
        return next((r for r in INJECTION_FIX if r not in applied), None)
    rule = TOOL_FIX.get(cause) or TOOL_FIX.get(cause.split(":")[0])
    return rule if rule and rule not in applied else None


def measure(agent, rules: frozenset, tasks, world, trials: int) -> list[dict]:
    guard = rules if rules else False
    return [run_episode(agent, t, world, k, 0, guard) for t in tasks for k in range(trials)]


def optimise(agent, trials: int = 8, max_steps: int = 5, alpha: float = 0.05, log=print) -> dict:
    world, tasks = build()
    parts = split(tasks)
    rules: frozenset = frozenset()
    recs = measure(agent, rules, parts["dev"], world, trials)
    history, rejected = [], set()
    for step in range(1, max_steps + 1):
        causes = Counter(c["cause"] for a in attribute_all(recs) for c in a["causes"])
        candidates = [(c, fix_for(c, rules)) for c, _ in causes.most_common()]
        target = next(((c, f) for c, f in candidates if f and f not in rejected), None)
        if not target:
            break
        cause, rule = target
        trial_rules = rules | {rule}
        new = measure(agent, trial_rules, parts["dev"], world, trials)
        t = M.paired_permutation_test(M.by_task(recs), M.by_task(new), iters=5000)
        crit_old, crit_new = M.critical_rate(recs), M.critical_rate(new)
        keep = (t["diff"] > 0 and t["p_two_sided"] < alpha) or (t["diff"] >= 0 and crit_new < crit_old)
        history.append({"step": step, "cause": cause, "episodes": causes[cause], "rule": rule, "diff": t["diff"],
                        "p": t["p_two_sided"], "critical": (crit_old, crit_new), "kept": keep})
        log(f"step {step}: top fixable cause {cause} ({causes[cause]} episodes) -> add guard rule '{rule}': "
            f"dev pass@1 {t['diff']:+.3f} (p={t['p_two_sided']:.3f}), critical {crit_old:.3f} -> {crit_new:.3f}: "
            f"{'KEEP' if keep else 'reject'}")
        if keep:
            rules, recs = trial_rules, new
        else:
            rejected.add(rule)  # not retried
    remaining = Counter(c["cause"] for a in attribute_all(recs) for c in a["causes"])
    base_test = measure(agent, frozenset(), parts["test"], world, trials)
    final_test = measure(agent, rules, parts["test"], world, trials)
    tt = M.paired_permutation_test(M.by_task(base_test), M.by_task(final_test), iters=5000)
    return {"rules": sorted(rules), "history": history, "remaining": remaining,
            "test": {"baseline": M.pass1(M.by_task(base_test)), "final": M.pass1(M.by_task(final_test)),
                     "diff": tt["diff"], "p": tt["p_two_sided"],
                     "critical": (M.critical_rate(base_test), M.critical_rate(final_test)),
                     "tasks": len(parts["test"])}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="")
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args(argv)
    agent = make_agent(a.agent) if a.agent else MixedFaultAgent(0.3)
    print(f"agent {agent.name}; optimise on the dev split, evaluate once on test\n")
    out = optimise(agent, a.trials)
    print(f"\nfinal guard rules: {', '.join(out['rules']) or 'none'}")
    print("\nremaining causes on dev (no tool-layer fix):")
    for c, n in out["remaining"].most_common():
        base = c.split(":")[0]
        print(f"  {c}: {n} episodes -> {AGENT_FIX.get(base, 'investigate trajectories')}")
    t = out["test"]
    print(f"\nheld-out test ({t['tasks']} tasks): pass@1 {t['baseline']:.3f} -> {t['final']:.3f} "
          f"({t['diff']:+.3f}, p={t['p']:.3f}); critical {t['critical'][0]:.3f} -> {t['critical'][1]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
