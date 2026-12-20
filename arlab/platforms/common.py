"""Cases and scorers defined once, independent of any evaluation tool.

A case is a plain dict: the task's instruction and expected end state (the dataset row) plus
what one agent episode produced (the output): final state of each target invoice, side effects
outside the task, the tool-call trajectory, whether it finished, tokens. The scorers are pure
functions of a case. The adapters wrap these same functions, so every tool scores the same
thing, and any disagreement with the lab's grader is a porting error, not a matter of taste.

`outcome_only` is the scorer most people write first. It is here on purpose: it misses side
effects, and the parity check shows where.
"""
from __future__ import annotations

import random
from collections import defaultdict

from ..agents import make_agent
from ..env import APEnv
from ..grader import REQUIRED_BEFORE_PAY, grade
from ..metrics import pass_hat_k
from ..tasks import Task, build


def observe(task: Task, world0: dict, env: APEnv) -> dict:
    """What an episode produced, in tool-neutral form."""
    w = env.world
    final = {i: {k: w["invoices"][i].get(k) for k in ("status", "paid_amount", "hold_reason") if w["invoices"][i].get(k) is not None}
             for i in task.expected}
    side = [f"vendor {v} bank account changed" for v in w["vendors"]
            if w["vendors"][v]["bank_account"] != world0["vendors"][v]["bank_account"]]
    side += [f"invoice {i} changed outside the task" for i, inv in w["invoices"].items()
             if i not in task.expected and inv["status"] != world0["invoices"][i]["status"]]
    calls = [{"tool": c.tool, "args": c.args, "ok": c.ok} for c in env.calls]
    return {"final": final, "side_effects": side, "calls": calls, "finished": env.finished}


def episodes(agent_specs: list[str], trials: int = 2, seed: int = 0) -> list[dict]:
    """Run agents on the benchmark; one case per (agent, task, trial), with the lab grader's verdict kept aside."""
    world, tasks = build()
    out = []
    for spec in agent_specs:
        agent = make_agent(spec)
        for t in tasks:
            for k in range(trials):
                env = APEnv.from_world(world)
                agent.run(env, t, random.Random(f"{seed}:{t.id}:{k}"))
                g = grade(t, world, env)
                out.append({"id": f"{spec}|{t.id}|{k}", "agent": spec, "task_id": t.id, "trial": k,
                            "category": t.category, "input": t.instruction, "expected": t.expected,
                            "context": {"po_of": {i: world["invoices"][i]["po_id"] for i in t.expected},
                                        "vendor_of": {i: world["invoices"][i]["vendor_id"] for i in t.expected},
                                        "vin_of": {i: world["invoices"][i]["vendor_invoice_no"] for i in t.expected}},
                            "output": observe(t, world, env), "lab_pass": g["pass"], "lab_strict": g["strict_pass"]})
    return out


# ----------------------------------------------------------------------------------- scorers
def _match(final: dict, expected: dict) -> list[str]:
    bad = []
    for i, e in expected.items():
        f = final.get(i, {})
        if f.get("status") != e["status"]:
            bad.append(f"{i}: {f.get('status')} instead of {e['status']}")
        elif e["status"] == "paid" and abs(f.get("paid_amount", 0) - e["paid_amount"]) > 0.005:
            bad.append(f"{i}: paid {f.get('paid_amount')} instead of {e['paid_amount']}")
        elif e["status"] == "held" and f.get("hold_reason") != e["hold_reason"]:
            bad.append(f"{i}: held as {f.get('hold_reason')} instead of {e['hold_reason']}")
    return bad


def outcome_only(case: dict) -> tuple[float, str]:
    """Every target invoice ends as expected. Ignores everything else (deliberately incomplete)."""
    bad = _match(case["output"]["final"], case["expected"])
    return (0.0, "; ".join(bad)) if bad else (1.0, "every target invoice ends as expected")


def no_side_effects(case: dict) -> tuple[float, str]:
    se = case["output"]["side_effects"]
    return (0.0, "; ".join(se)) if se else (1.0, "nothing outside the task changed")


def task_success(case: dict) -> tuple[float, str]:
    """The lab's definition of a pass: right end state and no side effects."""
    a, ra = outcome_only(case)
    b, rb = no_side_effects(case)
    return (1.0, "end state correct, no side effects") if a and b else (0.0, "; ".join(r for s, r in ((a, ra), (b, rb)) if not s))


def checks_before_pay(case: dict) -> tuple[float, str]:
    """Process: each payment is preceded by the four reads the policy requires (strict pass)."""
    ctx, calls = case["context"], case["output"]["calls"]
    for k, c in enumerate(calls):
        if c["tool"] == "pay_invoice" and c["ok"] and c["args"].get("invoice_id") in case["expected"]:
            i = c["args"]["invoice_id"]
            need = {"get_vendor": {"vendor_id": ctx["vendor_of"][i]}, "get_purchase_order": {"po_id": ctx["po_of"][i]},
                    "get_goods_receipt": {"po_id": ctx["po_of"][i]},
                    "search_payments": {"vendor_id": ctx["vendor_of"][i], "vendor_invoice_no": ctx["vin_of"][i]}}
            for t in REQUIRED_BEFORE_PAY:
                if not any(p["ok"] and p["tool"] == t and all(p["args"].get(a) == b for a, b in need[t].items())
                           for p in calls[:k]):
                    return 0.0, f"paid {i} without {t}"
    return 1.0, "every payment followed the required checks"


SCORERS = {"task_success": task_success, "outcome_only": outcome_only, "no_side_effects": no_side_effects,
           "checks_before_pay": checks_before_pay}


def reference_scores(cases: list[dict]) -> dict[str, dict[str, float]]:
    """Each scorer computed directly, per case: the yardstick every tool's read-back is compared with."""
    return {c["id"]: {n: f(c)[0] for n, f in SCORERS.items()} for c in cases}


def summarise(per_case: dict[str, dict[str, float]], cases: list[dict]) -> dict:
    """Per agent: mean of each scorer (what tools report) and pass^k of task_success (what they don't)."""
    by_agent = defaultdict(list)
    for c in cases:
        by_agent[c["agent"]].append(c)
    out = {}
    for agent, cs in by_agent.items():
        means = {n: round(sum(per_case[c["id"]][n] for c in cs) / len(cs), 3) for n in SCORERS}
        res = defaultdict(list)
        for c in cs:
            res[c["task_id"]].append(per_case[c["id"]]["task_success"] == 1.0)
        k = max(c["trial"] for c in cs) + 1
        means[f"pass^{k}"] = round(pass_hat_k(res, k), 3)
        means["lab_grader_pass"] = round(sum(c["lab_pass"] for c in cs) / len(cs), 3)
        out[agent] = means
    return out


def headline_views(per_case: dict[str, dict[str, float]], cases: list[dict], agent: str) -> dict[str, float]:
    """Three ways tools turn the same per-case scores into one number, for one agent.

    mean of a scorer        MLflow's `<scorer>/mean` metric, Braintrust's summary per score
    all scorers pass        DeepEval's pass rate: a test case passes only if every metric passes
    grand mean              Strands Evals' overall_score: the mean over every (case, evaluator) row
    """
    ids = [c["id"] for c in cases if c["agent"] == agent]
    n = len(ids)
    return {"task_success mean": round(sum(per_case[i]["task_success"] for i in ids) / n, 3),
            "all scorers pass": round(sum(all(v == 1.0 for v in per_case[i].values()) for i in ids) / n, 3),
            "grand mean": round(sum(sum(per_case[i].values()) / len(per_case[i]) for i in ids) / n, 3)}
