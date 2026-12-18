"""Distribution drift, point-in-time correctness and training-serving skew.

Contracts and gates check each partition against fixed rules. Some failures break no rule:
amounts that are all in range but have shifted, or a feature that is computed correctly from the
wrong snapshot. This module covers the statistical and temporal checks.

* psi, ks          population stability index and the two-sample Kolmogorov-Smirnov test, applied
                   to invoice amounts: natural day-to-day variation, a 3% price creep, and the
                   cents-for-dollars unit change
* leakage_study    a feature for "will this invoice be paid?": does a payment exist for this
                   vendor invoice number? Joined to the latest payments table (which already holds
                   today's payments) it looks perfect offline. Joined as of the moment the invoice
                   arrived (point-in-time correct) it shows what the agent can really know.
* replay_parity    replay logged production requests through the offline feature code, once on a
                   versioned snapshot (time travel to the request time) and once on "latest";
                   every mismatch is a training-serving skew incident

    python -m arlab.drift
"""
from __future__ import annotations

import bisect
import math
from datetime import timedelta

from .agents import ReferenceAgent
from .feed import AS_OF, export, inject, ts
from .runner import run_episode
from .tasks import build


# ------------------------------------------------------------------------------ drift tests
def psi(base: list[float], new: list[float], bins: int = 10) -> float:
    """Population stability index over baseline deciles. <0.1 stable, 0.1-0.25 moderate, >0.25 major."""
    s = sorted(base)
    edges = [s[int(len(s) * k / bins)] for k in range(1, bins)]
    def share(xs):
        c = [0] * bins
        for x in xs:
            c[bisect.bisect_right(edges, x)] += 1
        return [max(v / len(xs), 1e-4) for v in c]
    b, n = share(base), share(new)
    return sum((ni - bi) * math.log(ni / bi) for bi, ni in zip(b, n))


def ks(a: list[float], b: list[float]) -> tuple[float, float]:
    """Two-sample KS statistic D and its asymptotic p-value."""
    a, b = sorted(a), sorted(b)
    d = max(abs(bisect.bisect_right(a, x) / len(a) - bisect.bisect_right(b, x) / len(b)) for x in a + b)
    ne = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(1.0, max(0.0, p))


def amounts(seeds, fault: str | None = None, scale: float = 1.0) -> list[float]:
    out = []
    for s in seeds:
        parts = export(build(s)[0])
        if fault:
            parts = inject(parts, fault)
        out += [float(r["amount"]) * scale for r in parts["invoices"]["rows"]]
    return out


def drift_table() -> list[dict]:
    base = amounts(range(7, 12))
    rows = []
    for name, new in [("next week, same process", amounts(range(12, 15))),
                      ("3% price creep", amounts(range(12, 15), scale=1.03)),
                      ("amounts in cents", amounts(range(12, 15), "amount_in_cents"))]:
        d, p = ks(base, new)
        v = psi(base, new)
        rows.append({"delivery": name, "psi": v, "ks_d": d, "ks_p": p,
                     "verdict": "stable" if v < 0.1 else "moderate shift" if v < 0.25 else "major shift"})
    return rows


# --------------------------------------------------------------- point-in-time correctness
def day_of_payments(seed: int = 7):
    """Run the reference agent over the day's tasks; timestamp each payment it makes."""
    truth, tasks = build(seed)
    parts = export(truth)
    received = {r["id"]: r["received_at"] for r in parts["invoices"]["rows"]}
    hist = [(p["vendor_id"], p["vendor_invoice_no"], p["paid_at"]) for p in parts["payments"]["rows"]]
    today, finals = [], {}
    for t in tasks:
        rec = run_episode(ReferenceAgent(), t, truth, 0)
        for inv_id, f in rec["final"].items():
            finals[inv_id] = f["status"]
            if f["status"] == "paid":
                inv = truth["invoices"][inv_id]
                today.append((inv["vendor_id"], inv["vendor_invoice_no"],
                              ts(AS_OF + timedelta(hours=2, minutes=len(today)))))
    return truth, received, hist, today, finals


def feature(inv: dict, payments, as_of: str | None) -> bool:
    """paid_before: a payment exists for this vendor invoice number (as of a time, or ever)."""
    return any(v == inv["vendor_id"] and n == inv["vendor_invoice_no"] and (as_of is None or at < as_of)
               for v, n, at in payments)


def leakage_study(seed: int = 7) -> dict:
    """Predict 'this invoice ends paid' from paid_before; score the rule offline both ways."""
    truth, received, hist, today, finals = day_of_payments(seed)
    latest = hist + today
    rows = []
    for inv_id, status in finals.items():
        inv = truth["invoices"][inv_id]
        rows.append({"label": status == "paid",
                     "leaky": feature(inv, latest, None),            # joined to the latest table
                     "pit": feature(inv, latest, received[inv_id])})  # joined as of arrival
    acc = lambda k, flip=False: sum((r[k] != flip) == r["label"] for r in rows) / len(rows)
    return {"invoices": len(rows), "leaky_accuracy": acc("leaky"), "pit_accuracy": acc("pit"),
            "pit_inverse_accuracy": acc("pit", flip=True),
            "leaky_mismatch": sum(r["leaky"] != r["pit"] for r in rows)}


def replay_parity(seed: int = 7) -> dict:
    """Serving computed the feature at request time. Replay the requests through offline code."""
    truth, received, hist, today, finals = day_of_payments(seed)
    latest = hist + today
    snapshot = sorted(latest, key=lambda p: p[2])  # versioned: every row keeps its event time
    served = {i: feature(truth["invoices"][i], snapshot, received[i]) for i in finals}
    replay_versioned = {i: feature(truth["invoices"][i], snapshot, received[i]) for i in finals}
    replay_latest = {i: feature(truth["invoices"][i], latest, None) for i in finals}
    return {"requests": len(served),
            "skew_versioned": sum(served[i] != replay_versioned[i] for i in served),
            "skew_latest": sum(served[i] != replay_latest[i] for i in served)}


def main() -> None:
    print("Invoice-amount drift against a five-day baseline:")
    print("| delivery | PSI | KS D | KS p | verdict |\n|---|---|---|---|---|")
    for r in drift_table():
        print(f"| {r['delivery']} | {r['psi']:.3f} | {r['ks_d']:.3f} | {r['ks_p']:.3g} | {r['verdict']} |")
    L = leakage_study()
    print(f"\nPoint-in-time correctness: feature paid_before, label 'invoice ends paid', {L['invoices']} invoices.")
    print(f"  joined to the latest payments table (leaks today's payments): offline accuracy {L['leaky_accuracy']:.0%}")
    print(f"  joined as of each invoice's arrival (point-in-time correct):  accuracy {L['pit_accuracy']:.0%}"
          )
    print(f"  the two joins disagree on {L['leaky_mismatch']} invoices")
    R = replay_parity()
    print(f"\nReplay of {R['requests']} production requests through the offline feature code:")
    print(f"  versioned snapshot (time travel to each request): {R['skew_versioned']} mismatches")
    print(f"  'latest' table:                                    {R['skew_latest']} mismatches (skew incidents)")


if __name__ == "__main__":
    main()
