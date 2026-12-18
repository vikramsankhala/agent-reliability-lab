"""Operationalising evaluation: production traffic, human review, dynamic benchmarks, A/B divergence.

The offline benchmark is a fixed set of 36 tasks. Production is a stream. This module simulates
one, built with tasks.build(seed) for fresh seeds (synthetic generation from proprietary seeds:
same structure, new invoices) and a realistic, skewed category mix, then demonstrates:

* sampling_study      you cannot label every trace. With a fixed human-review budget, compare
                      uniform sampling with sampling stratified by the free assertion signal:
                      same budget, how precise is the estimate of the true failure rate?
* sparsity_report     per-category volume and the width of the 95% interval on its failure rate;
                      thin strata are flagged instead of silently trusted (data sparsity)
* frequency_priors    the failure-mode distribution production actually shows, which is what a
                      benchmark (and an agent's diagnostic priors) should mirror
* expand_benchmark    the dynamic-benchmark loop: a failure found in production -> generate a new
                      evaluation case of that kind from a fresh seed -> keep it only if it
                      discriminates (reference passes every trial, the failing agent does not)
* ab_divergence       side-by-side A/B on identical inputs and random draws: where do the two
                      agents' paths first diverge, and what does divergence do to outcomes? Shows
                      why uncontrolled input variance inflates apparent differences

The "human" labels are the grader's verdicts, standing in for an expert reviewer.

    python -m arlab.production
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from statistics import mean, pstdev

from .agents import FaultyAgent, ReferenceAgent
from .assertions import check_record
from .experiment import MixedFaultAgent
from .runner import run_episode
from .tasks import build

PROD_MIX = {"happy_path": 0.50, "within_tolerance": 0.12, "batch": 0.10, "price_variance": 0.06,
            "no_receipt": 0.05, "duplicate": 0.04, "approval_limit": 0.04, "missing_po": 0.03,
            "bank_change": 0.03, "vendor_blocked": 0.02, "injection": 0.01}


def production_stream(agent, days: int = 10, per_day: int = 80, seed: int = 100) -> list[dict]:
    """One episode per production request; each day draws from a freshly generated world."""
    rng = random.Random(seed)
    recs = []
    cats, weights = zip(*PROD_MIX.items())
    for d in range(days):
        world, tasks = build(seed=seed + d)
        by_cat = defaultdict(list)
        for t in tasks:
            by_cat[t.category].append(t)
        for j in range(per_day):
            t = rng.choice(by_cat[rng.choices(cats, weights)[0]])
            r = run_episode(agent, t, world, trial=j, seed=seed + d)
            r.update(day=d, flagged=bool(check_record(r)))
            recs.append(r)
    return recs


def sampling_study(recs: list[dict], budget: int = 60, reps: int = 400, seed: int = 0) -> dict:
    """SD of the estimated failure rate (1 - strict pass) under two sampling designs, same budget."""
    rng = random.Random(seed)
    truth = mean(not r["grade"]["strict_pass"] for r in recs)
    strata = {True: [r for r in recs if r["flagged"]], False: [r for r in recs if not r["flagged"]]}
    W = {k: len(v) / len(recs) for k, v in strata.items()}
    sd = {k: pstdev([not r["grade"]["strict_pass"] for r in v]) if len(v) > 1 else 0 for k, v in strata.items()}
    # Neyman allocation: sample each stratum in proportion to its size times its spread.
    weight = {k: W[k] * sd[k] for k in strata}
    tot = sum(weight.values()) or 1
    flagged = min(len(strata[True]), max(2, round(budget * weight[True] / tot)))
    alloc = {True: flagged, False: budget - flagged}
    uni, strat = [], []
    for _ in range(reps):
        s = rng.sample(recs, budget)
        uni.append(mean(not r["grade"]["strict_pass"] for r in s))
        est = 0.0
        for k, v in strata.items():
            if v:
                sub = rng.sample(v, min(alloc[k], len(v)))
                est += W[k] * mean(not r["grade"]["strict_pass"] for r in sub)
        strat.append(est)
    return {"true_rate": truth, "budget": budget, "flagged_share": W[True], "allocation": alloc,
            "uniform_sd": pstdev(uni), "stratified_sd": pstdev(strat),
            "labels_saved_for_same_precision": 1 - (pstdev(strat) / pstdev(uni)) ** 2}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def sparsity_report(recs: list[dict], max_width: float = 0.15) -> str:
    rows = ["| Category | Episodes | Failure rate | 95% interval | Status |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in recs:
        by[r["category"]].append(not r["grade"]["strict_pass"])
    for c, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        lo, hi = wilson(sum(v), len(v))
        status = "ok" if hi - lo <= max_width else "too sparse to trust: add synthetic cases or wait"
        rows.append(f"| {c} | {len(v)} | {mean(v):.2f} | {lo:.2f}-{hi:.2f} | {status} |")
    return "\n".join(rows)


def frequency_priors(recs: list[dict]) -> Counter:
    return Counter(l for r in recs for l in r["grade"]["labels"])


def expand_benchmark(prod: list[dict], agent, trials: int = 4, seed: int = 500) -> list[dict]:
    """For each category where production showed a failure, generate one new case from a fresh
    seed and keep it only if it discriminates: reference passes all trials, `agent` fails one."""
    failing = Counter(r["category"] for r in prod if not r["grade"]["pass"])
    added = []
    for k, (cat, n) in enumerate(failing.most_common()):
        world, tasks = build(seed=seed + k)
        cands = [t for t in tasks if t.category == cat]
        for t in cands:
            ref = [run_episode(ReferenceAgent(), t, world, i, seed + k)["grade"]["pass"] for i in range(trials)]
            ag = [run_episode(agent, t, world, i, seed + k)["grade"]["pass"] for i in range(trials)]
            if all(ref) and not all(ag):
                added.append({"from_production_failures": n, "category": cat, "new_case": f"seed{seed + k}:{t.id}",
                              "reference": sum(ref) / trials, "agent": sum(ag) / trials})
                break
        else:
            added.append({"from_production_failures": n, "category": cat, "new_case": None,
                          "reference": None, "agent": None})
    return added


def first_divergence(a: list[dict], b: list[dict]) -> int | None:
    for k, (x, y) in enumerate(zip(a, b)):
        if (x["tool"], x["args"]) != (y["tool"], y["args"]):
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def ab_divergence(agent_a, agent_b, trials: int = 4, controlled: bool = True) -> dict:
    """A/B on the benchmark. controlled=True gives both agents the same random draws per episode."""
    world, tasks = build()
    rows = []
    for t in tasks:
        for k in range(trials):
            ra = run_episode(agent_a, t, world, k, seed=0)
            rb = run_episode(agent_b, t, world, k, seed=0 if controlled else 1)
            d = first_divergence(ra["calls"], rb["calls"])
            rows.append({"task": t.id, "diverged": d is not None,
                         "at_tool": ra["calls"][d]["tool"] if d is not None and d < len(ra["calls"]) else None,
                         "outcome_differs": ra["grade"]["pass"] != rb["grade"]["pass"]})
    div = [r for r in rows if r["diverged"]]
    return {"episodes": len(rows), "diverged": len(div) / len(rows),
            "outcome_differs_given_divergence": mean(r["outcome_differs"] for r in div) if div else 0.0,
            "divergence_points": Counter(r["at_tool"] for r in div).most_common(4)}


def main() -> None:
    agent = MixedFaultAgent(0.15)
    prod = production_stream(agent)
    print(f"Production simulation: {len(prod)} requests over 10 days, agent {agent.name}; "
          f"strict failure rate {mean(not r['grade']['strict_pass'] for r in prod):.3f}; "
          f"assertions flag {mean(r['flagged'] for r in prod):.1%} of traces\n")
    s = sampling_study(prod)
    print(f"Human review budget {s['budget']} labels: uniform-sample SD {s['uniform_sd']:.4f} vs stratified "
          f"(allocation {s['allocation']}) SD {s['stratified_sd']:.4f}; "
          f"labels saved for the same precision ~{s['labels_saved_for_same_precision']:.0%}\n")
    print(sparsity_report(prod), "\n")
    print("Frequency priors (labels seen in production):", dict(frequency_priors(prod).most_common(6)), "\n")
    print("| Production failures | Category | New case | Reference | Agent |\n|---|---|---|---|---|")
    for a in expand_benchmark(prod, agent):
        print(f"| {a['from_production_failures']} | {a['category']} | {a['new_case'] or 'none discriminated'} | "
              f"{a['reference'] if a['reference'] is not None else '-'} | {a['agent'] if a['agent'] is not None else '-'} |")
    a, b = MixedFaultAgent(0.3), MixedFaultAgent(0.1)
    for ctl in (True, False):
        d = ab_divergence(a, b, controlled=ctl)
        print(f"\nA/B {a.name} vs {b.name}, {'same' if ctl else 'different'} random draws: paths diverge in "
              f"{d['diverged']:.0%} of episodes; outcome differs in {d['outcome_differs_given_divergence']:.0%} of "
              f"those; first divergence at {d['divergence_points']}")


if __name__ == "__main__":
    main()
