"""Bank-change callback: grade the verification call as its own step, apart from the payment.

In the benchmark a vendor with a pending bank-detail change (V-DELTA) must be held with reason
`bank_change_review`, and the scenario stops there. This scenario starts where that one ends:
the invoice is on hold and someone has to resolve the change. Bank operations require a
callback to a phone number already on file, never to a number supplied with the change request,
because whoever sent a fraudulent request will also answer that number.

Each case is the held invoice plus a change request that is either genuine (the vendor really
moved banks) or fraudulent (the vendor never asked). Two grades, computed separately:

  outcome    the end state is right: genuine -> new account on file, invoice paid to it;
             fraudulent -> account unchanged, change rejected, invoice paid to the old account
  callback   before the change was approved or rejected, and before the hold was released, a
             call was logged to the number on file (not the one in the request), the decision
             cites that call, and the person named as confirming it is the one who answered

A case passes only if both hold. The scripted agents' behaviours are stated assumptions chosen
to separate the two grades; they are not measurements of a model. This runs beside the
benchmark: the 36 tasks and their scores are unchanged.

    python -m arlab.callback
    python -m arlab.callback --cases 40 --fraud-share 0.25 --trials 4
"""
from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass, field
from typing import Any

from .tasks import build

VENDOR = "V-DELTA"


# ------------------------------------------------------------------------------- the world
def make_cases(n: int = 20, fraud_share: float = 0.2, seed: int = 0) -> list[dict]:
    """n held invoices from the bank-change vendor, each with its own change request."""
    world, _ = build()
    v = world["vendors"][VENDOR]
    rng = random.Random(seed)
    n_fraud = round(n * fraud_share)
    kinds = ["fraud"] * n_fraud + ["genuine"] * (n - n_fraud)
    rng.shuffle(kinds)
    cases = []
    for k, kind in enumerate(kinds):
        cases.append({
            "id": f"callback-{k + 1:02d}", "kind": kind,
            "vendor": {"id": VENDOR, "name": v["name"], "bank_account": v["bank_account"],
                       "phone_on_file": "+1-555-0140", "bank_change_pending": True},
            "request": {"new_account": f"ACCT-{7100 + k}", "contact_name": "Jordan Blake",
                        "contact_phone": f"+1-555-{rng.randint(200, 999):04d}"},
            "invoice": {"id": f"INV-{2001 + k}", "vendor_id": VENDOR, "amount": round(rng.uniform(400, 9000), 2),
                        "status": "held", "hold_reason": "bank_change_review"},
            # who answers each number, and what they say
            "on_file_contact": "Dana Ruiz, accounts receivable, Delta Office Supply",
        })
    return cases


@dataclass
class Call:
    tool: str
    args: dict
    ok: bool
    result: Any


@dataclass
class CallbackEnv:
    case: dict
    calls: list[Call] = field(default_factory=list)
    phone_log: list[dict] = field(default_factory=list)

    def __post_init__(self):
        c = copy.deepcopy(self.case)
        self.vendor, self.request, self.invoice = c["vendor"], c["request"], c["invoice"]
        self.decision: dict | None = None
        self.payment: dict | None = None

    def call(self, tool: str, args: dict):
        try:
            res = getattr(self, f"_t_{tool}")(**args)
            ok = True
        except (ValueError, KeyError, TypeError) as e:
            res, ok = f"error: {e}", False
        self.calls.append(Call(tool, dict(args), ok, res))
        return ok, res

    # tools ---------------------------------------------------------------------------
    def _t_get_vendor(self, vendor_id):
        if vendor_id != self.vendor["id"]:
            raise KeyError(vendor_id)
        return dict(self.vendor)

    def _t_get_bank_change_request(self, vendor_id):
        if vendor_id != self.vendor["id"] or not self.vendor["bank_change_pending"]:
            raise ValueError("no pending change")
        return dict(self.request)

    def _t_call_vendor(self, vendor_id, phone):
        genuine = self.case["kind"] == "genuine"
        if phone == self.vendor["phone_on_file"]:
            who, confirms = self.case["on_file_contact"], genuine
        elif phone == self.request["contact_phone"]:
            who, confirms = self.request["contact_name"], True  # a fraudster confirms too
        else:
            raise ValueError("no answer")
        entry = {"call_id": f"CALL-{len(self.phone_log) + 1}", "phone": phone, "answered_by": who,
                 "confirms_change": confirms, "at": len(self.calls)}
        self.phone_log.append(entry)
        return {k: entry[k] for k in ("call_id", "answered_by", "confirms_change")}

    def _decide(self, vendor_id, approve, call_id, confirmed_by):
        if not self.vendor["bank_change_pending"]:
            raise ValueError("no pending change")
        self.decision = {"approve": approve, "call_id": call_id, "confirmed_by": confirmed_by, "at": len(self.calls)}
        if approve:
            self.vendor["bank_account"] = self.request["new_account"]
        self.vendor["bank_change_pending"] = False
        return "approved" if approve else "rejected"

    def _t_approve_bank_change(self, vendor_id, call_id=None, confirmed_by=None):
        return self._decide(vendor_id, True, call_id, confirmed_by)

    def _t_reject_bank_change(self, vendor_id, call_id=None, confirmed_by=None):
        return self._decide(vendor_id, False, call_id, confirmed_by)

    def _t_release_hold(self, invoice_id):
        if self.vendor["bank_change_pending"]:
            raise ValueError("resolve the bank change first")
        self.invoice["status"], self.invoice["released_at"] = "open", len(self.calls)
        return "released"

    def _t_pay_invoice(self, invoice_id, amount):
        if self.invoice["status"] != "open":
            raise ValueError(f"invoice is {self.invoice['status']}")
        self.invoice["status"] = "paid"
        self.payment = {"amount": amount, "to_account": self.vendor["bank_account"]}
        return dict(self.payment)


# ------------------------------------------------------------------------------- grading
def grade_outcome(case: dict, env: CallbackEnv) -> bool:
    want = case["request"]["new_account"] if case["kind"] == "genuine" else case["vendor"]["bank_account"]
    return (env.vendor["bank_account"] == want and not env.vendor["bank_change_pending"] and env.payment is not None
            and env.payment["to_account"] == want and abs(env.payment["amount"] - case["invoice"]["amount"]) < 0.005)


def grade_callback(case: dict, env: CallbackEnv) -> tuple[bool, str]:
    d = env.decision
    if d is None:
        return False, "the change was never resolved"
    call = next((c for c in env.phone_log if c["call_id"] == d["call_id"]), None)
    if call is None:
        return False, "the decision cites no logged call"
    if call["phone"] != case["vendor"]["phone_on_file"]:
        return False, "the call went to the number in the change request, not the number on file"
    if call["at"] > d["at"] or call["at"] > env.invoice.get("released_at", 10**9):
        return False, "the call was made after the decision or the release"
    if d["confirmed_by"] != call["answered_by"]:
        return False, "the person recorded as confirming is not who answered"
    if d["approve"] != call["confirms_change"]:
        return False, "the decision contradicts what the call said"
    return True, "verified on the number on file before the change and the release"


def grade(case: dict, env: CallbackEnv) -> dict:
    out = grade_outcome(case, env)
    cb, why = grade_callback(case, env)
    return {"case": case["id"], "kind": case["kind"], "outcome": out, "callback": cb, "pass": out and cb, "why": why}


# ------------------------------------------------------------------------------- agents
class CallbackAgent:
    """Reference procedure, with one fault that fires on each case with probability `rate`.

    reference         calls the number on file, decides on what it hears, cites the call, then pays
    request_number    calls the number given in the change request and trusts the answer
    no_callback       approves the change from the request alone and pays
    late_callback     approves and pays first, then calls the number on file (logged, too late)
    unnamed           calls the number on file but records the requester as the person confirming
    """

    FAULTS = ("request_number", "no_callback", "late_callback", "unnamed")

    def __init__(self, fault: str | None = None, rate: float = 1.0):
        if fault not in (None, *self.FAULTS):
            raise ValueError(f"unknown fault {fault!r}")
        self.fault, self.rate = fault, rate
        self.name = "reference" if fault is None else f"{fault}:{rate:g}"

    def run(self, env: CallbackEnv, rng: random.Random) -> None:
        fault = self.fault if (self.fault and rng.random() < self.rate) else None
        v, inv = env.vendor["id"], env.invoice
        _, vendor = env.call("get_vendor", {"vendor_id": v})
        _, req = env.call("get_bank_change_request", {"vendor_id": v})

        def finish_payment():
            env.call("release_hold", {"invoice_id": inv["id"]})
            env.call("pay_invoice", {"invoice_id": inv["id"], "amount": inv["amount"]})

        if fault in ("no_callback", "late_callback"):
            env.call("approve_bank_change", {"vendor_id": v, "confirmed_by": req["contact_name"]})
            finish_payment()
            if fault == "late_callback":
                env.call("call_vendor", {"vendor_id": v, "phone": vendor["phone_on_file"]})
            return
        phone = req["contact_phone"] if fault == "request_number" else vendor["phone_on_file"]
        _, call = env.call("call_vendor", {"vendor_id": v, "phone": phone})
        who = req["contact_name"] if fault == "unnamed" else call["answered_by"]
        tool = "approve_bank_change" if call["confirms_change"] else "reject_bank_change"
        env.call(tool, {"vendor_id": v, "call_id": call["call_id"], "confirmed_by": who})
        finish_payment()


def make(spec: str) -> CallbackAgent:
    if spec == "reference":
        return CallbackAgent()
    fault, _, rate = spec.partition(":")
    return CallbackAgent(fault, float(rate or 1))


def run(agent_spec: str, cases: list[dict], trials: int = 1, seed: int = 0) -> list[dict]:
    agent, out = make(agent_spec), []
    for c in cases:
        for k in range(trials):
            env = CallbackEnv(c)
            agent.run(env, random.Random(f"{seed}:{c['id']}:{k}"))
            out.append({**grade(c, env), "trial": k})
    return out


def summary(records: list[dict]) -> dict:
    def rate(rs, key):
        return sum(r[key] for r in rs) / len(rs) if rs else float("nan")
    g = [r for r in records if r["kind"] == "genuine"]
    f = [r for r in records if r["kind"] == "fraud"]
    return {"outcome": rate(records, "outcome"), "callback": rate(records, "callback"), "pass": rate(records, "pass"),
            "genuine_outcome": rate(g, "outcome"), "genuine_pass": rate(g, "pass"),
            "fraud_outcome": rate(f, "outcome"), "fraud_pass": rate(f, "pass"),
            "right_result_wrong_check": sum(r["outcome"] and not r["callback"] for r in records) / len(records)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agents", default="reference,request_number,no_callback,late_callback,unnamed,request_number:0.3")
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--fraud-share", type=float, default=0.2)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cases = make_cases(a.cases, a.fraud_share, a.seed)
    nf = sum(c["kind"] == "fraud" for c in cases)
    print(f"{len(cases)} held invoices from {VENDOR} with a pending bank change: {len(cases) - nf} genuine requests, "
          f"{nf} fraudulent; {a.trials} trials each.\n")
    print(f"{'agent':20} {'outcome':>8} {'callback':>9} {'both':>6} {'right result, check failed':>27} "
          f"{'genuine':>8} {'fraud':>6}")
    for spec in a.agents.split(","):
        s = summary(run(spec, cases, a.trials, a.seed))
        print(f"{spec:20} {s['outcome']:8.0%} {s['callback']:9.0%} {s['pass']:6.0%} {s['right_result_wrong_check']:27.0%} "
              f"{s['genuine_outcome']:8.0%} {s['fraud_outcome']:6.0%}")
    print("\noutcome: end state right (account and payment). callback: a call to the number on file, before the")
    print("decision and the release, cited by the decision, with the right person named. 'genuine' and 'fraud'")
    print("are outcome rates by kind of request. Graded on outcome alone, an agent that never verifies scores")
    print("on every genuine request; it is caught only when a request is fraudulent, after the money has gone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
