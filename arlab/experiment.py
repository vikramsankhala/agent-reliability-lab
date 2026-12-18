"""Does a tool-layer guard improve reliability? A paired experiment.

Agent: a mix of realistic faults, each firing at a modest rate, run with and without the
pre-action guard on the same tasks and seeds. Reports pass@1, pass^k and a paired
bootstrap CI on the difference.

    python -m arlab.experiment --trials 8
    python -m arlab.experiment --agent claude:claude-opus-5-5:low --trials 4   # live
"""
from __future__ import annotations

import argparse
import random
import sys

from . import metrics as M
from .agents import FAULTS, FaultyAgent, make_agent
from .runner import run_episode
from .tasks import build


class MixedFaultAgent(FaultyAgent):
    """Each episode draws one fault at random, then fires it on each invoice with `rate`."""

    def __init__(self, rate: float = 0.3, faults: list[str] | None = None):
        self.pool = faults or [f for f in FAULTS if f not in ("hallucinated_id",)]
        super().__init__(self.pool[0], rate)
        self.name = f"mixed_faults:{rate:g}"

    def run(self, env, task, rng: random.Random):
        self.fault = rng.choice(self.pool)
        return super().run(env, task, rng) | {"fault": self.fault}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="")
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args(argv)
    agent = make_agent(a.agent) if a.agent else MixedFaultAgent(a.rate)
    world, tasks = build()
    arms = {}
    for guard in (False, True):
        recs = [run_episode(agent, t, world, k, 0, guard) for t in tasks for k in range(a.trials)]
        arms[guard] = recs
    print(f"agent {agent.name}, {len(tasks)} tasks x {a.trials} trials\n")
    print("| Arm | pass@1 | strict | pass^4 | critical | top failure labels |\n|---|---|---|---|---|---|")
    for guard, recs in arms.items():
        res = M.by_task(recs)
        top = ", ".join(f"{l} {n}" for l, n in M.label_counts(recs).most_common(3))
        p4 = f"{M.pass_hat_k(res, 4):.3f}" if a.trials >= 4 else "-"
        print(f"| {'guard' if guard else 'baseline'} | {M.pass1(res):.3f} | "
              f"{M.pass1(M.by_task(recs, 'strict_pass')):.3f} | {p4} | {M.critical_rate(recs):.3f} | {top} |")
    d = M.paired_bootstrap_diff(M.by_task(arms[False]), M.by_task(arms[True]))
    t = M.paired_permutation_test(M.by_task(arms[False]), M.by_task(arms[True]))
    print(f"\nguard - baseline: {d['diff']:+.3f} pass@1 (95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}); "
          f"paired permutation test p={t['p_two_sided']:.4f} (two-sided, {t['tasks_changed']} of {t['tasks']} tasks changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
