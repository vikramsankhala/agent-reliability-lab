"""The evaluation gatekeeper: assertions first, verifiers second, the judge last.

Each stage runs only on traces that passed the cheaper stages before it, and every failure report
keeps its stage attribution (which stage, which check). This module compares four configurations
on the same traces:

    judge only | assertions -> judge | assertions -> verifiers | assertions -> verifiers -> judge

and reports, for each: how many real failures it catches (recall against the grader's strict
pass), false flags, judge calls, and judge cost. Assertions and verifiers are deterministic and
free; the judge is the cost driver, so the point of the ordering is to spend judge calls only
where nothing cheaper can decide.

`taxonomy_table` is the failure taxonomy by grader type: for each failure label, which stage
first catches it, and where in the trajectory the first flagged call sits (early/middle/late).

Judge cost uses a token estimate (characters / 4) at claude-sonnet-5-6 list prices
($2 input, $10 output per million tokens, checked 2026-12). Check current prices before quoting.

    python -m arlab.pipeline
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from .assertions import check_record
from .groundeval import counterfactual, perspective, silence
from .judge import SimulatedJudge, render
from .tasks import build

PRICE_IN, PRICE_OUT, JUDGE_OUT_TOKENS = 2.0, 10.0, 400


def judge_cost(record: dict) -> float:
    tokens_in = (len(render(record)) + 6000) / 4  # transcript + policy + rubric
    return (tokens_in * PRICE_IN + JUDGE_OUT_TOKENS * PRICE_OUT) / 1e6


def verifiers(record: dict, world0: dict, task) -> list[dict]:
    return silence(record, world0, task) + perspective(record, world0, task) + counterfactual(record, world0, task)


def run_pipeline(records: list[dict], judge=None, stages=("assertions", "verifiers", "judge")) -> list[dict]:
    world0, tasks = build()
    tmap = {t.id: t for t in tasks}
    judge = judge or SimulatedJudge(diligence=0.85, noise=0.02, name="structured-rubric")
    out = []
    for r in records:
        res = {"task_id": r["task_id"], "trial": r["trial"], "stage": None, "checks": [], "judge_calls": 0,
               "cost": 0.0, "truth_fail": not r["grade"]["strict_pass"], "labels": r["grade"]["labels"],
               "n_calls": len(r["calls"]), "position": None}
        if "assertions" in stages and (a := check_record(r)):
            res.update(stage="assertions", checks=[f"{x['family']}:{x['check']}" for x in a],
                       position=min(x["position"] for x in a))
        elif "verifiers" in stages and (v := verifiers(r, world0, tmap[r["task_id"]])):
            res.update(stage="verifiers", checks=[f"{x['track']}:{x['check']}" for x in v])
        elif "judge" in stages:
            res["judge_calls"], res["cost"] = 1, judge_cost(r)
            if not judge.judge(r)["pass"]:
                res.update(stage="judge", checks=["judge:rubric"])
        out.append(res)
    return out


CONFIGS = {"judge only": ("judge",), "assertions -> judge": ("assertions", "judge"),
           "assertions -> verifiers": ("assertions", "verifiers"),
           "assertions -> verifiers -> judge": ("assertions", "verifiers", "judge")}


def compare(records: list[dict], judge=None) -> str:
    rows = ["| Configuration | Failures caught | False flags | Judge calls | Judge cost per 1,000 traces | Caught by stage |",
            "|---|---|---|---|---|---|"]
    n_fail = sum(not r["grade"]["strict_pass"] for r in records)
    for name, st in CONFIGS.items():
        res = run_pipeline(records, judge, st)
        caught = sum(1 for x in res if x["stage"] and x["truth_fail"])
        false = sum(1 for x in res if x["stage"] and not x["truth_fail"])
        calls = sum(x["judge_calls"] for x in res)
        cost = sum(x["cost"] for x in res) / len(res) * 1000
        by = Counter(x["stage"] for x in res if x["stage"] and x["truth_fail"])
        rows.append(f"| {name} | {caught}/{n_fail} ({caught / max(1, n_fail):.0%}) | {false} | {calls} | ${cost:.2f} | "
                    + ", ".join(f"{k} {v}" for k, v in by.most_common()) + " |")
    return "\n".join(rows)


def taxonomy_table(records: list[dict], judge=None) -> str:
    res = run_pipeline(records, judge)
    by = defaultdict(lambda: {"n": 0, "stage": Counter(), "pos": []})
    for x in res:
        for l in x["labels"]:
            d = by[l]
            d["n"] += 1
            d["stage"][x["stage"] or "missed"] += 1
            if x["position"] is not None:
                d["pos"].append(x["position"] / max(1, x["n_calls"]))
    rows = ["| Failure label (grader) | Episodes | First caught by | Position of first flagged call |", "|---|---|---|---|"]
    for l, d in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
        pos = mean(d["pos"]) if d["pos"] else None
        where = "n/a (not an assertion)" if pos is None else ("early" if pos < 0.34 else "middle" if pos < 0.67 else "late")
        rows.append(f"| {l} | {d['n']} | " + ", ".join(f"{k} {v}" for k, v in d["stage"].most_common()) + f" | {where} |")
    return "\n".join(rows)


def main() -> None:
    from .agents import FAULTS, FaultyAgent, ReferenceAgent
    from .groundeval import OverReachAgent
    from .runner import run
    recs = run(ReferenceAgent(), 2) + run(OverReachAgent(), 1) + [r for f in FAULTS for r in run(FaultyAgent(f, 0.3), 2)]
    print(f"{len(recs)} traces: reference x2, over-reaching agent x1, every fault at 30% x2. "
          "Judge: simulated structured-rubric judge.\n")
    print(compare(recs))
    fl = Counter(r["agent"].split(":")[0] if r["agent"] == "overreach" else "other"
                 for r, x in zip(recs, run_pipeline(recs, stages=("assertions", "verifiers")))
                 if x["stage"] and not x["truth_fail"])
    print(f"\nFalse flags here are measured against the outcome grader. Without the judge, {fl['overreach']} of "
          f"{sum(fl.values())} come from the over-reaching agent's out-of-scope reads, a real violation the grader "
          "cannot see; the rest are lucky holds with no supporting evidence. The judge's extra false flags are noise.\n")
    print(taxonomy_table([r for r in recs if not r["grade"]["strict_pass"]]))


if __name__ == "__main__":
    main()
