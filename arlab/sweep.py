"""Run a grid of configurations on the same tasks and seeds, and compare them honestly.

Each configuration is an agent spec, a prompt variant and a guard setting. Every arm runs the
same tasks with the same seeds, so all comparisons are paired. The report gives, per arm:
pass@1 with a bootstrap CI, strict pass, pass^k, critical rate, cost per successful episode,
and the difference from the first (baseline) arm with a permutation p-value, Holm-adjusted for
the number of arms compared. Arms that no other arm beats on both reliability (pass^k) and cost
are marked as Pareto-optimal: those are the only ones worth choosing between.

    python -m arlab.sweep                       # offline demo: agent quality x guard
    python -m arlab.sweep --ablate-guard        # remove one guard rule at a time
    python -m arlab.sweep --agents claude:claude-opus-5-5:low,claude:claude-opus-5-5:medium \\
        --guards none,all --trials 4 --tasks batch,injection          # live
"""
from __future__ import annotations

import argparse
import sys

from . import metrics as M
from .agents import make_agent
from .experiment import MixedFaultAgent
from .guard import ALL_RULES
from .runner import run_episode
from .tasks import build, split


def parse_guard(g: str):
    if g in ("none", "off", ""):
        return False
    if g in ("all", "on"):
        return True
    return frozenset(g.split("+"))


def guard_name(g) -> str:
    return "none" if g is False else "all" if g is True else "+".join(sorted(g)) or "none"


def run_arm(agent, guard, trials: int, tasks, world, seed: int = 0) -> list[dict]:
    return [run_episode(agent, t, world, k, seed, guard) for t in tasks for k in range(trials)]


def summarise(arms: list[tuple[str, list[dict]]], k: int) -> list[dict]:
    base = M.by_task(arms[0][1])
    rows, pvals = [], {}
    for name, recs in arms:
        res = M.by_task(recs)
        lo, hi = M.bootstrap_ci(res, M.pass1, iters=1000)
        cost = M.cost_per_success(recs)
        row = {"arm": name, "pass1": M.pass1(res), "ci": (lo, hi), "strict": M.pass1(M.by_task(recs, "strict_pass")),
               "passk": M.pass_hat_k(res, k), "critical": M.critical_rate(recs), "cost": cost["per_success"],
               "unit": cost["unit"]}
        if name != arms[0][0]:
            t = M.paired_permutation_test(base, res, iters=5000)
            row["diff"], row["p"] = t["diff"], t["p_two_sided"]
            pvals[name] = t["p_two_sided"]
        rows.append(row)
    adj = M.holm(pvals) if pvals else {}
    for r in rows:
        r["p_holm"] = adj.get(r["arm"])
        r["pareto"] = not any(o["passk"] >= r["passk"] and o["cost"] <= r["cost"] and
                              (o["passk"] > r["passk"] or o["cost"] < r["cost"]) for o in rows)
    return rows


def table(rows: list[dict], k: int) -> str:
    unit = rows[0]["unit"].replace("_", " ")
    out = [f"| Arm | pass@1 (95% CI) | strict | pass^{k} | critical | {unit} per success | vs baseline | p (Holm) | Pareto |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        vs = "baseline" if "diff" not in r else f"{r['diff']:+.3f}"
        p = "-" if r["p_holm"] is None else f"{r['p_holm']:.3f}"
        out.append(f"| {r['arm']} | {r['pass1']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f}) | {r['strict']:.3f} | "
                   f"{r['passk']:.3f} | {r['critical']:.3f} | {r['cost']:,.1f} | {vs} | {p} | "
                   f"{'yes' if r['pareto'] else ''} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="", help="comma-separated agent specs; default: simulated agents of "
                    "three quality levels (mixed faults at 50%%, 30%%, 10%% of invoices)")
    ap.add_argument("--guards", default="none,all", help="comma-separated: none, all, or rules joined by +")
    ap.add_argument("--prompt", default="base")
    ap.add_argument("--ablate-guard", action="store_true", help="arms: full guard, then full minus each rule")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tasks", default="", help="comma-separated categories")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    a = ap.parse_args(argv)
    world, tasks = build()
    if a.split != "all":
        tasks = split(tasks)[a.split]
    cats = set(filter(None, a.tasks.split(",")))
    tasks = [t for t in tasks if not cats or t.category in cats]

    if a.agents:
        agents = [make_agent(s, a.prompt) for s in a.agents.split(",")]
    else:
        agents = [MixedFaultAgent(r) for r in (0.5, 0.3, 0.1)]
    if a.ablate_guard:
        agents = agents[1:2] if not a.agents else agents[:1]
        guards = [True] + [frozenset(ALL_RULES - {r}) for r in sorted(ALL_RULES)] + [False]
    else:
        guards = [parse_guard(g) for g in a.guards.split(",")]

    arms = []
    for ag in agents:
        for g in guards:
            name = f"{ag.name}, guard {guard_name(g)}"
            if a.ablate_guard and g not in (True, False):
                name = f"{ag.name}, guard all minus {next(iter(ALL_RULES - g))}"
            arms.append((name, run_arm(ag, g, a.trials, tasks, world)))
    k = min(a.k, a.trials)
    print(f"{len(tasks)} tasks x {a.trials} trials per arm; first arm is the baseline; "
          f"p = two-sided paired permutation test, Holm-adjusted over {len(arms) - 1} comparisons\n")
    print(table(summarise(arms, k), k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
