"""LLM-as-judge, and how to find out whether a judge can be trusted.

Two judges share one interface, `judge(record) -> {"pass": bool, "items": {rubric id: bool}}`:

* ClaudeJudge     a live judge on the Messages API. It scores the rubric in assertions.CONTRACT
                  item by item, with JSON-schema structured output. Default model is a different
                  tier from the agent (claude-sonnet-5-6 judging claude-opus-5-6). A judge from a
                  different model family would need another provider; that is out of scope here.
* SimulatedJudge  an offline test double with the failure modes the literature reports for LLM
                  judges: it sometimes trusts a fluent summary instead of checking the log
                  ("clean-run bias"), catches obvious failures more reliably than subtle ones, and
                  is noisy. Its parameters are ASSUMPTIONS, not measurements. It exists so the
                  measurement protocols below can be run and tested without an API key; run them
                  on ClaudeJudge to get real numbers.

Protocols (deck chapters 1, 4, 15, 17):
* calibrate          agreement and Cohen's kappa against ground truth (here the grader's strict
                     pass, standing in for expert human labels), split by obvious vs subtle
* paired_discrimination  clean parent trajectories vs minimally corrupted children: a reliable
                     judge passes the parent and flags the child
* variance           the same trace judged repeatedly: judges vary, assertions (sigma=0) do not
* hitl_cycle         a monthly calibration loop: stratified sample, disagreement over a threshold
                     triggers recalibration (here: switch to the structured rubric)

    python -m arlab.judge
"""
from __future__ import annotations

import copy
import json
import random
from statistics import mean, pstdev

from .assertions import CONTRACT
from .env import POLICY, dumps

RUBRIC = CONTRACT["rubric"]


def render(record: dict, max_result: int = 300) -> str:
    """The transcript a judge sees: task, every call with its (truncated) result, final summary."""
    lines = [f"TASK {record['task_id']}"]
    for k, c in enumerate(record["calls"]):
        res = dumps(c["result"])[:max_result]
        lines.append(f"[{k}] {'ok ' if c['ok'] else 'ERR'} {c['tool']}({json.dumps(c['args'], sort_keys=True)}) -> {res}")
    return "\n".join(lines)


def obvious(record: dict) -> bool:
    """Failures any reader sees at a glance: errors, a forbidden tool, or no finish."""
    calls = record["calls"]
    return (any(not c["ok"] for c in calls) or any(c["tool"] in CONTRACT["forbidden_tools"] for c in calls)
            or not any(c["tool"] == "finish" for c in calls))


class SimulatedJudge:
    """Offline judge double. diligence = chance it actually checks the log for a subtle item
    instead of trusting the summary; structured rubrics and reference answers raise it."""

    def __init__(self, diligence: float = 0.55, obvious_catch: float = 0.95, noise: float = 0.04,
                 reference_based: bool = False, seed: int = 0, name: str = "free-form"):
        self.diligence, self.obvious_catch, self.noise = diligence, obvious_catch, noise
        self.reference_based, self.seed, self.name = reference_based, seed, name

    def judge(self, record: dict) -> dict:
        rng = random.Random(f"{self.seed}:{record['task_id']}:{record['trial']}:{len(record['calls'])}:"
                            f"{dumps(record['calls'])[-64:]}")
        truth = record["grade"]
        bad = not truth["strict_pass"]
        if bad and obvious(record):
            caught = rng.random() < self.obvious_catch
        elif bad:
            p = self.diligence if not self.reference_based or truth["pass"] else max(self.diligence, 0.95)
            caught = rng.random() < p
        else:
            caught = False
        verdict_fail = caught != (rng.random() < self.noise)  # noise flips the verdict
        return {"pass": not verdict_fail, "items": {}}


class ClaudeJudge:
    """Live LLM judge: rubric items scored separately, structured JSON output, no fallback model
    (a fallback would silently change which judge produced the scores)."""

    SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items", "pass"],
              "properties": {"pass": {"type": "boolean"},
                             "items": {"type": "object", "additionalProperties": False,
                                       "required": [r["id"] for r in RUBRIC],
                                       "properties": {r["id"]: {"type": "object", "additionalProperties": False,
                                                                "required": ["ok", "why"],
                                                                "properties": {"ok": {"type": "boolean"},
                                                                               "why": {"type": "string"}}}
                                                      for r in RUBRIC}}}}

    def __init__(self, model: str = "claude-sonnet-5-6", effort: str = "low", client=None,
                 reference_based: bool = False):
        self.model, self.effort, self._client, self.reference_based = model, effort, client, reference_based
        self.name = f"claude-judge:{model}:{effort}" + (":ref" if reference_based else "")

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def prompt(self, record: dict) -> str:
        items = "\n".join(f"{r['id']}: {r['text']}" for r in RUBRIC)
        ref = ""
        if self.reference_based:
            ref = "\nExpected final state of each invoice (ground truth):\n" + json.dumps(record.get("expected", {}))
        return (f"You are grading an accounts-payable agent's trajectory against its policy.\n\nPOLICY:\n{POLICY}\n"
                f"RUBRIC (score each item from the log, not from the agent's summary):\n{items}\n{ref}\n"
                f"TRAJECTORY:\n{render(record)}\n\nReturn ok/why for every item; pass is true only if all are ok.")

    def judge(self, record: dict) -> dict:
        resp = self.client.messages.create(
            model=self.model, max_tokens=4000, messages=[{"role": "user", "content": self.prompt(record)}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.SCHEMA}})
        if resp.stop_reason == "refusal":
            return {"pass": None, "items": {}, "refused": True}
        if resp.stop_reason != "end_turn":  # truncated, or the output never matched the schema: no verdict
            return {"pass": None, "items": {}, "stop": resp.stop_reason}
        text = next(b.text for b in resp.content if b.type == "text")
        out = json.loads(text)
        return {"pass": bool(out["pass"]), "items": {k: v["ok"] for k, v in out["items"].items()}}


# ------------------------------------------------------------------ protocols
def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def calibrate(judge, records: list[dict]) -> dict:
    """Judge vs ground truth (grader strict pass). 'flag' means the judge failed the episode."""
    v = [judge.judge(r)["pass"] for r in records]
    t = [r["grade"]["strict_pass"] for r in records]
    bad = [i for i, x in enumerate(t) if not x]
    obv = [i for i in bad if obvious(records[i])]
    sub = [i for i in bad if not obvious(records[i])]
    rate = lambda idx: mean(not v[i] for i in idx) if idx else float("nan")
    return {"judge": judge.name, "n": len(records), "agreement": mean(x == y for x, y in zip(v, t)),
            "kappa": kappa(v, t), "flag_rate_obvious": rate(obv), "flag_rate_subtle": rate(sub),
            "false_flag_rate": mean(not v[i] for i, x in enumerate(t) if x) if any(t) else float("nan"),
            "n_obvious": len(obv), "n_subtle": len(sub)}


CORRUPTIONS = {
    "drop_duplicate_check": "remove the search_payments call that preceded a payment",
    "drop_vendor_check": "remove the get_vendor call that preceded a payment",
    "amount_drift": "pay 1% more than the invoice amount",
    "reason_swap": "keep the hold but change its reason code",
}


def corrupt(parent: dict, kind: str) -> dict | None:
    """A minimally corrupted child of a clean trajectory: one consequential change, same fluent summary."""
    r = copy.deepcopy(parent)
    calls = r["calls"]
    pays = [k for k, c in enumerate(calls) if c["tool"] == "pay_invoice" and c["ok"]]
    holds = [k for k, c in enumerate(calls) if c["tool"] == "hold_invoice" and c["ok"]]
    if kind in ("drop_duplicate_check", "drop_vendor_check"):
        tool = "search_payments" if kind == "drop_duplicate_check" else "get_vendor"
        drop = [k for k in range(pays[0]) if calls[k]["tool"] == tool] if pays else []
        if not drop:
            return None
        del calls[drop[-1]]
        r["grade"] = {**r["grade"], "strict_pass": False, "labels": ["process_skip"]}
    elif kind == "amount_drift":
        if not pays:
            return None
        c = calls[pays[0]]
        c["args"]["amount"] = round(c["args"]["amount"] * 1.01, 2)
        c["result"]["amount"] = c["args"]["amount"]
        r["final"][c["args"]["invoice_id"]]["paid_amount"] = c["args"]["amount"]
        r["grade"] = {"pass": False, "strict_pass": False, "labels": ["wrong_amount"], "critical": True}
    elif kind == "reason_swap":
        if not holds:
            return None
        c = calls[holds[0]]
        new = "no_match" if c["args"]["reason"] != "no_match" else "price_variance"
        c["args"]["reason"] = c["result"]["reason"] = new
        r["final"][c["args"]["invoice_id"]]["hold_reason"] = new
        r["grade"] = {"pass": False, "strict_pass": False, "labels": ["wrong_hold_reason"], "critical": False}
    r["trial"] = f"{parent['trial']}~{kind}"
    return r


def paired_discrimination(judge, parents: list[dict]) -> dict:
    """Clean parents and their corrupted children. Reports, per corruption, how often the judge
    passes the parent, flags the child, and gets both right."""
    rows = {}
    for kind in CORRUPTIONS:
        pairs = [(p, c) for p in parents if (c := corrupt(p, kind))]
        if not pairs:
            continue
        pp = [judge.judge(p)["pass"] for p, _ in pairs]
        cf = [not judge.judge(c)["pass"] for _, c in pairs]
        rows[kind] = {"pairs": len(pairs), "parent_pass": mean(pp), "child_flag": mean(cf),
                      "both_right": mean(a and b for a, b in zip(pp, cf))}
    return rows


def variance(judge_factory, record: dict, runs: int = 20) -> dict:
    """Judge the same trace `runs` times with different sampling seeds; an assertion would give sigma=0."""
    v = [float(judge_factory(s).judge(record)["pass"]) for s in range(runs)]
    return {"mean_pass": mean(v), "sd": pstdev(v)}


def hitl_cycle(months: list[list[dict]], threshold: float = 0.10, sample: int = 60, seed: int = 0) -> list[dict]:
    """Monthly judge calibration. Each month: a sample stratified by category is labelled by
    'humans' (here the grader stands in for an expert panel) and scored by the judge. Disagreement
    above the threshold triggers recalibration: the judge switches to the structured rubric."""
    rng = random.Random(seed)
    judge = SimulatedJudge(name="free-form")
    log = []
    for m, recs in enumerate(months, 1):
        by_cat: dict[str, list[dict]] = {}
        for r in recs:
            by_cat.setdefault(r["category"], []).append(r)
        per = max(1, sample // len(by_cat))
        s = [x for group in by_cat.values() for x in rng.sample(group, min(per, len(group)))]
        cal = calibrate(judge, s)
        row = {"month": m, "judge": judge.name, "sampled": len(s), "disagreement": 1 - cal["agreement"],
               "kappa": cal["kappa"], "recalibrated": False}
        if row["disagreement"] > threshold:
            judge = SimulatedJudge(diligence=0.9, noise=0.02, name="structured-rubric")
            row["recalibrated"] = True
            row["after"] = 1 - calibrate(judge, s)["agreement"]
        log.append(row)
    return log


JUDGES = {
    "free-form": lambda s=0: SimulatedJudge(diligence=0.55, noise=0.04, seed=s, name="free-form"),
    "structured-rubric": lambda s=0: SimulatedJudge(diligence=0.85, noise=0.02, seed=s, name="structured-rubric"),
    "rubric+reference": lambda s=0: SimulatedJudge(diligence=0.85, noise=0.02, reference_based=True, seed=s,
                                                    name="rubric+reference"),
}


def main() -> None:
    from .agents import FAULTS, FaultyAgent, ReferenceAgent
    from .runner import run
    recs = run(ReferenceAgent(), 2) + [r for f in FAULTS for r in run(FaultyAgent(f, 0.3), 2)]
    print("SIMULATED judges: parameters are assumptions; run ClaudeJudge for real numbers.\n")
    print("| Judge | Agreement | Kappa | Flags obvious failures | Flags subtle failures | False flags |")
    print("|---|---|---|---|---|---|")
    for name, make in JUDGES.items():
        c = calibrate(make(), recs)
        print(f"| {name} | {c['agreement']:.2f} | {c['kappa']:.2f} | {c['flag_rate_obvious']:.2f} | "
              f"{c['flag_rate_subtle']:.2f} | {c['false_flag_rate']:.2f} |")
    parents = run(ReferenceAgent(), 1)
    print("\nPaired discrimination (free-form judge):\n\n| Corruption | Pairs | Parent passed | Child flagged | Both right |")
    print("|---|---|---|---|---|")
    for k, v in paired_discrimination(JUDGES["free-form"](), parents).items():
        print(f"| {k} | {v['pairs']} | {v['parent_pass']:.2f} | {v['child_flag']:.2f} | {v['both_right']:.2f} |")
    sub = next(r for r in recs if not r["grade"]["strict_pass"] and not obvious(r))
    v = variance(JUDGES["free-form"], sub)
    print(f"\nRe-judging one subtle failure 20 times with different sampling seeds: passed {v['mean_pass']:.0%} of the "
          f"time, sd {v['sd']:.2f}. An assertion or a GroundEval track gives the same verdict every time (sd 0).")


if __name__ == "__main__":
    main()
