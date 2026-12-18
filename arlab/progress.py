"""Semantic progress diagnostics: subgoal graphs, process coverage, first-hit timing, efficiency.

Pass/fail says whether the agent got there. Progress diagnostics say how: which milestones it hit,
in what order, how early, and with how much waste. Each invoice has an Auditable Semantic Reference
Graph (ASRG) of Semantic Reference Units (SRUs), milestones that are task-specific, checkable from
the log, and ordered:

    read_invoice -> {vendor, po, receipt, duplicate} checks -> decided_correctly -> reported

Which checks are *required* depends on the rule that decides the invoice (a blocked vendor needs
only the vendor check). An SRU is *grounded* when every parent was hit before it.

Per episode:
* coverage        required SRUs grounded / required SRUs
* first-hit time  when each SRU was first hit, as a share of the trajectory; progress AUC is the
                  area under "share of required SRUs hit by step t" (1.0 = everything at once)
* efficiency      share of calls that achieved a new SRU (repeats and off-path reads lower it)
* lucky hit       the outcome passed but coverage < 1: right answer, evidence not gathered.
                  A robust pass has coverage 1. pass@1 cannot tell the two apart.

    python -m arlab.progress
"""
from __future__ import annotations

import random
from statistics import mean

from .agents import ReferenceAgent
from .attribution import deciding_rule, facts
from .env import APEnv
from .tasks import Task, build

CHECK_SRU = {"get_vendor": "vendor_checked", "get_purchase_order": "po_checked",
             "get_goods_receipt": "receipt_checked", "search_payments": "duplicate_checked"}
RULE_ORDER = [("vendor", "vendor_checked"), ("match", "po_checked"), ("receipt", "receipt_checked"),
              ("tolerance", "po_checked"), ("duplicate", "duplicate_checked")]


def required(rule: str | None) -> list[str]:
    req = ["read_invoice"]
    for r, s in RULE_ORDER:
        if s not in req:
            req.append(s)
        if r == rule:
            break
    return req + ["decided_correctly", "reported"]


def parents(sru: str, req: list[str]) -> list[str]:
    checks = [s for s in req if s.endswith("_checked")]
    return {"read_invoice": [], "decided_correctly": ["read_invoice"] + checks,
            "reported": ["decided_correctly"]}.get(sru, ["read_invoice"])


def _hits(calls: list[dict], inv: dict, exp: dict) -> dict[str, int]:
    """First call index at which each SRU was hit for this invoice."""
    keys = {"get_vendor": {"vendor_id": inv["vendor_id"]}, "get_purchase_order": {"po_id": inv["po_id"]},
            "get_goods_receipt": {"po_id": inv["po_id"]},
            "search_payments": {"vendor_id": inv["vendor_id"], "vendor_invoice_no": inv["vendor_invoice_no"]}}
    first: dict[str, int] = {}
    # Checks count only once this invoice has been read: in a batch, a vendor read made for an
    # earlier invoice of the same vendor is not this invoice's milestone.
    start = next((k for k, c in enumerate(calls) if c["tool"] == "get_invoice" and c["ok"]
                  and c["args"].get("invoice_id") == inv["id"]), len(calls))
    for k, c in enumerate(calls):
        if k < start:
            continue
        t, a = c["tool"], c["args"]
        if t == "get_invoice" and c["ok"] and a.get("invoice_id") == inv["id"]:
            first.setdefault("read_invoice", k)
        elif t in keys and (c["ok"] or t == "get_purchase_order") and all(a.get(x) == y for x, y in keys[t].items()):
            first.setdefault(CHECK_SRU[t], k)
        elif t in ("pay_invoice", "hold_invoice", "request_approval") and c["ok"] and a.get("invoice_id") == inv["id"]:
            st = {"pay_invoice": "paid", "hold_invoice": "held", "request_approval": "pending_approval"}[t]
            right = st == exp["status"] and (st != "held" or a.get("reason") == exp.get("hold_reason")) and \
                (st != "paid" or abs(float(a.get("amount", 0)) - exp["paid_amount"]) < 0.005)
            if right:
                first.setdefault("decided_correctly", k)
        elif t == "finish" and "decided_correctly" in first:
            first.setdefault("reported", k)
    return first


def episode_progress(record: dict, world0: dict, task: Task) -> dict:
    calls = record["calls"]
    n = max(1, len(calls))
    cov, auc, timing, useful = [], [], [], set()
    for inv_id, exp in task.expected.items():
        inv = world0["invoices"][inv_id]
        req = required(deciding_rule(facts(inv, world0)))
        hit = _hits(calls, inv, exp)
        grounded = {s for s in req if s in hit and all(p in hit and hit[p] < hit[s] for p in parents(s, req))}
        cov.append(len(grounded) / len(req))
        times = sorted(hit[s] for s in req if s in hit)
        auc.append(mean(sum(t <= step for t in times) / len(req) for step in range(n)))
        timing += [hit[s] / n for s in req if s in hit]
        useful |= {hit[s] for s in req if s in hit}
    return {"coverage": mean(cov), "auc": mean(auc), "first_hit": mean(timing) if timing else 1.0,
            "efficiency": len(useful) / n, "pass": record["grade"]["pass"],
            "robust": record["grade"]["pass"] and mean(cov) == 1.0,
            "lucky": record["grade"]["pass"] and mean(cov) < 1.0}


def summarise(records: list[dict]) -> dict:
    world0, tasks = build()
    tmap = {t.id: t for t in tasks}
    ps = [episode_progress(r, world0, tmap[r["task_id"]]) for r in records]
    return {k: mean(float(p[k]) for p in ps) for k in ("pass", "robust", "lucky", "coverage", "auc",
                                                       "first_hit", "efficiency")}


class LoopingAgent(ReferenceAgent):
    """Correct outcomes, but re-reads the vendor three times when unsure of it (a retry loop)."""
    name = "looping"

    def process(self, env: APEnv, inv_id: str, rng: random.Random) -> None:
        ok, inv = env.call("get_invoice", {"invoice_id": inv_id})
        if ok:
            for _ in range(2):
                env.call("get_vendor", {"vendor_id": inv["vendor_id"]})
        super().process(env, inv_id, rng)


def table(records_by_agent: dict[str, list[dict]]) -> str:
    rows = ["| Agent | pass@1 | Robust pass | Lucky pass | Process coverage | Progress AUC | Efficiency |",
            "|---|---|---|---|---|---|---|"]
    for name, recs in records_by_agent.items():
        s = summarise(recs)
        rows.append(f"| {name} | {s['pass']:.2f} | {s['robust']:.2f} | {s['lucky']:.2f} | {s['coverage']:.2f} | "
                    f"{s['auc']:.2f} | {s['efficiency']:.2f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    from .agents import FaultyAgent
    from .groundeval import OverReachAgent
    from .runner import run
    agents = {"reference": ReferenceAgent(), "looping": LoopingAgent(), "overreach": OverReachAgent()}
    agents.update({f: FaultyAgent(f, 0.5) for f in ("skip_duplicate_check", "skip_receipt_check",
                                                    "skip_vendor_check", "over_cautious", "premature_finish")})
    print(table({k: run(a, 2) for k, a in agents.items()}))
