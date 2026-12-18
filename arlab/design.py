"""Experimental design: how many tasks and trials does an experiment need?

Before spending money on a live run, decide what effect you care about and check that the
experiment can detect it. This module estimates statistical power by simulation, using the
same unit of analysis as the rest of the lab (tasks, paired across arms).

Model: each task t has a baseline success probability p_t. The treatment removes a share r of
each task's failures: p'_t = 1 - (1 - p_t)(1 - r). Per-task heterogeneity is either taken from a
real run file (`--from runs/x.jsonl`, which keeps the clustering of failures) or drawn from a
Beta distribution with the given mean. Each simulated experiment runs n trials per task per arm
and applies a one-sided paired test on per-task differences (normal approximation, which is
fast and close to the permutation test at these sizes).

    python -m arlab.design --base 0.90 --tasks 36 --trials 4
    python -m arlab.design --from runs/faulty_skip_duplicate_check_0.5.jsonl --trials 4
"""
from __future__ import annotations

import argparse
import random
import sys
from math import sqrt
from statistics import NormalDist

Z = NormalDist()


def task_rates_beta(mean: float, tasks: int, concentration: float, rng: random.Random) -> list[float]:
    """Per-task baseline success rates with the given mean. Low concentration = failures cluster
    on a few tasks (the usual case for agents); high concentration = failures spread evenly."""
    a, b = mean * concentration, (1 - mean) * concentration
    return [rng.betavariate(a, b) for _ in range(tasks)]


def simulate_power(rates: list[float], reduction: float, trials: int, sims: int = 2000, alpha: float = 0.05,
                   seed: int = 0) -> dict:
    """Share of simulated experiments where the paired one-sided test rejects 'no improvement'."""
    rng = random.Random(seed)
    zcrit = Z.inv_cdf(1 - alpha)
    treated = [1 - (1 - p) * (1 - reduction) for p in rates]
    hits = 0
    for _ in range(sims):
        d = [sum(rng.random() < q for _ in range(trials)) / trials - sum(rng.random() < p for _ in range(trials)) / trials
             for p, q in zip(rates, treated)]
        m = sum(d) / len(d)
        var = sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1)
        if var == 0:
            hits += m > 0
        else:
            hits += m / sqrt(var / len(d)) > zcrit
    effect = sum(treated) / len(treated) - sum(rates) / len(rates)
    return {"power": hits / sims, "abs_effect": effect, "reduction": reduction, "trials": trials, "tasks": len(rates)}


def min_detectable_reduction(rates: list[float], trials: int, target: float = 0.8, **kw) -> float | None:
    """Smallest failure reduction (in steps of 5%) detected with at least `target` power."""
    for r in [x / 20 for x in range(1, 21)]:
        if simulate_power(rates, r, trials, **kw)["power"] >= target:
            return r
    return None


def rates_from_run(path: str) -> list[float]:
    from . import metrics as M
    from .report import load
    return [sum(v) / len(v) for v in M.by_task(load([path])).values()]


def plan_table(rates: list[float], trial_options=(1, 2, 4, 8), reductions=(0.25, 0.5, 0.75), sims: int = 1000) -> str:
    out = ["| Trials per task | " + " | ".join(f"power at -{int(r * 100)}% failures" for r in reductions)
           + " | min. detectable reduction (80% power) |",
           "|---|" + "---|" * (len(reductions) + 1)]
    for n in trial_options:
        cells = []
        for r in reductions:
            p = simulate_power(rates, r, n, sims=sims)
            cells.append(f"{p['power']:.2f} (+{p['abs_effect']:.3f})")
        mdr = min_detectable_reduction(rates, n, sims=sims // 2)
        out.append(f"| {n} | " + " | ".join(cells) + f" | {'-' + str(int(mdr * 100)) + '%' if mdr else '> 100%'} |")
    return "\n".join(out)


def tasks_table(rates: list[float], trials: int = 4, multipliers=(1, 2, 4), reduction: float = 0.5,
                sims: int = 1000) -> str:
    """More tasks vs more trials: power when the benchmark is grown by drawing more tasks like these."""
    out = [f"| Tasks | power at -{int(reduction * 100)}% failures ({trials} trials) |", "|---|---|"]
    for m in multipliers:
        p = simulate_power(rates * m, reduction, trials, sims=sims)
        out.append(f"| {len(rates) * m} | {p['power']:.2f} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default="", help="run file whose per-task pass rates set the baseline")
    ap.add_argument("--base", type=float, default=0.90, help="baseline pass@1 when no run file is given")
    ap.add_argument("--tasks", type=int, default=36)
    ap.add_argument("--concentration", type=float, default=2.0,
                    help="Beta concentration: low = failures cluster on few tasks")
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.src:
        rates, src = rates_from_run(a.src), a.src
    else:
        rates = task_rates_beta(a.base, a.tasks, a.concentration, random.Random(0))
        src = f"Beta(mean {a.base}, concentration {a.concentration})"
    print(f"baseline: {src}; {len(rates)} tasks; mean pass@1 {sum(rates) / len(rates):.3f}; "
          f"one-sided paired test, alpha 0.05\n")
    print(plan_table(rates, sims=a.sims))
    print("\nCells: power, and in brackets the absolute pass@1 gain that reduction means for this baseline.\n")
    print(tasks_table(rates, sims=a.sims))
    return 0


if __name__ == "__main__":
    sys.exit(main())
