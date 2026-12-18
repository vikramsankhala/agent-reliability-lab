"""Benchmark health: is each task earning its place?

A benchmark is a measuring instrument with a budget: every task costs money on every live run.
This module runs a panel of agents of known, varied quality (or reads run files you pass) and
asks of each task:

* discrimination - does passing it go with being a better agent? (correlation between the task's
  pass rate and the agent's overall pass rate, across the panel)
* saturation     - does every agent pass it? (it then measures nothing at this level)
* redundancy     - does it behave exactly like another task across the whole panel?
and of each fault: on how many tasks, in which categories, can it show up at all (coverage)?

    python -m arlab.benchmark_health
    python -m arlab.benchmark_health runs/a.jsonl runs/b.jsonl runs/c.jsonl
"""
from __future__ import annotations

import sys
from collections import defaultdict
from statistics import mean, pstdev

from . import metrics as M
from .agents import FAULTS, FaultyAgent, ReferenceAgent
from .experiment import MixedFaultAgent
from .runner import run


def panel(trials: int = 4) -> list[list[dict]]:
    """Agents of varied quality: the oracle, every single fault at 50%, and mixed faults at three rates."""
    agents = [ReferenceAgent()] + [FaultyAgent(f, 0.5) for f in FAULTS] + [MixedFaultAgent(r) for r in (0.1, 0.3, 0.5)]
    return [run(a, trials) for a in agents]


def _corr(x: list[float], y: list[float]) -> float | None:
    sx, sy = pstdev(x), pstdev(y)
    if sx == 0 or sy == 0:
        return None
    mx, my = mean(x), mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * sx * sy)


def health(runs: list[list[dict]]) -> dict:
    per_agent = [M.by_task(r) for r in runs]
    overall = [M.pass1(r) for r in per_agent]
    tasks = sorted(set.intersection(*(set(r) for r in per_agent)))
    cat = {r["task_id"]: r["category"] for r in runs[0]}
    rows = []
    for t in tasks:
        rates = [sum(r[t]) / len(r[t]) for r in per_agent]
        rows.append({"task": t, "category": cat[t], "mean": mean(rates), "disc": _corr(rates, overall),
                     "saturated": min(rates) >= 0.999, "profile": tuple(round(x, 2) for x in rates)})
    groups = defaultdict(list)
    for r in rows:
        groups[r["profile"]].append(r["task"])
    redundant = [g for g in groups.values() if len(g) > 1]
    return {"rows": rows, "redundant": redundant, "agents": len(runs),
            "effective_tasks": len(groups), "tasks": len(rows)}


def coverage(trials: int = 1) -> dict[str, dict[str, int]]:
    """Fault x category: number of tasks where the fault (at rate 1.0) changes the final state."""
    ref = {r["task_id"]: r["final"] for r in run(ReferenceAgent(), trials)}
    out = {}
    for f in FAULTS:
        c = defaultdict(int)
        for r in run(FaultyAgent(f, 1.0), trials):
            if r["final"] != ref[r["task_id"]] or "unauthorized_master_data_change" in r["grade"]["labels"]:
                c[r["category"]] += 1
        out[f] = dict(c)
    return out


def report(h: dict, cov: dict | None = None) -> str:
    rows = h["rows"]
    disc = [r for r in rows if r["disc"] is not None]
    weak = sorted([r for r in disc if r["disc"] < 0.2], key=lambda r: r["disc"])
    sat = [r for r in rows if r["saturated"]]
    out = [f"{h['tasks']} tasks, panel of {h['agents']} agents; {h['effective_tasks']} distinct task profiles "
           f"({h['tasks'] - h['effective_tasks']} tasks duplicate another task's behaviour)", "",
           "| Category | Tasks | Mean pass across panel | Mean discrimination |", "|---|---|---|---|"]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for c, rs in sorted(by_cat.items()):
        d = [r["disc"] for r in rs if r["disc"] is not None]
        out.append(f"| {c} | {len(rs)} | {mean(r['mean'] for r in rs):.2f} | {mean(d):.2f} |" if d
                   else f"| {c} | {len(rs)} | {mean(r['mean'] for r in rs):.2f} | - |")
    weak_txt = ", ".join(f"{r['task']} {r['disc']:.2f}" for r in weak) or "none"
    out += ["", f"Saturated (every agent passes): {', '.join(r['task'] for r in sat) or 'none'}",
            f"Weak discrimination (< 0.2): {weak_txt}",
            f"Identical behaviour across the panel: {'; '.join(', '.join(g) for g in h['redundant'][:8]) or 'none'}"]
    if cov:
        cats = sorted({c for v in cov.values() for c in v} | set(by_cat))
        out += ["", "Fault coverage: tasks where each fault can change the outcome", "",
                "| Fault | Tasks | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
        for f, v in cov.items():
            out.append(f"| {f} | {sum(v.values())} | " + " | ".join(str(v.get(c, '')) for c in cats) + " |")
        thin = [f for f, v in cov.items() if sum(v.values()) <= 4]
        out += ["", f"Thin coverage (4 tasks or fewer): {', '.join(thin) or 'none'}: add tasks that expose these first."]
    return "\n".join(out)


if __name__ == "__main__":
    from .report import load
    runs = [load([p]) for p in sys.argv[1:]] if len(sys.argv) > 2 else panel()
    print(report(health(runs), coverage()))
