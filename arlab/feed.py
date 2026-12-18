"""The data under the agent: an upstream ERP feed, the faults real feeds have, and what they cost.

Every earlier module assumes the agent's tools return the truth. In production they return
whatever the data platform loaded. This module puts a feed between the truth (tasks.build) and
the environment the agent acts on:

* export   the true world as one partition per table, the way an ERP extract arrives: rows,
           a schema version, a delivery time, and event timestamps
* FAULTS   ten faults that real feeds deliver (unit change, enum drift, nulls, a missing or stale
           partition, duplicate rows, a renamed column, ...). Each is a function on partitions.
* load     the naive loader most pipelines start with: coerce what it can, last write wins,
           a missing field becomes None. It never raises, so the pipeline is always "green".
* impact   run the reference agent, which follows the policy exactly, on the world the naive
           loader produced, and grade it against the true expected outcomes

The point of `impact`: an agent that scores 100% on clean data makes critical payment errors on
a feed that loaded without a single error. Agent evaluation cannot see this, because the grader
and the agent read the same corrupted world. gates.py and certify.py are the defences.

    python -m arlab.feed
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

from .agents import ReferenceAgent
from .grader import grade
from .runner import run_episode
from .tasks import build

AS_OF = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
SCHEMA_VERSION = "1.0.0"
TABLES = ("vendors", "pos", "receipts", "invoices", "payments")
FIELDS = {  # the columns each table's extract carries, in order
    "vendors": ["id", "name", "status", "bank_change_pending", "bank_account"],
    "pos": ["id", "vendor_id", "amount", "status"],
    "receipts": ["po_id", "received_amount", "received_at"],
    "invoices": ["id", "vendor_id", "vendor_invoice_no", "po_id", "amount", "currency", "status", "note",
                 "received_at"],
    "payments": ["invoice_id", "vendor_id", "vendor_invoice_no", "amount", "paid_at"],
}


def ts(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def export(world: dict, as_of: datetime = AS_OF) -> dict[str, dict]:
    """The true world as delivered partitions. Timestamps are increasing within each table."""
    rows: dict[str, list[dict]] = {}
    rows["vendors"] = [dict(v) for v in world["vendors"].values()]
    rows["pos"] = [dict(p) for p in world["pos"].values()]
    rows["receipts"] = [{"po_id": k, "received_amount": v, "received_at": ts(as_of - timedelta(hours=60 - i))}
                        for i, (k, v) in enumerate(world["receipts"].items())]
    rows["invoices"] = [{**{k: inv[k] for k in FIELDS["invoices"] if k in inv}, "currency": "USD",
                         "received_at": ts(as_of - timedelta(hours=12) + timedelta(minutes=5 * i))}
                        for i, inv in enumerate(world["invoices"].values())]
    rows["payments"] = [{**p, "paid_at": ts(as_of - timedelta(days=30 - i))} for i, p in enumerate(world["payments"])]
    return {t: {"table": t, "partition_id": f"{t}/{as_of:%Y-%m-%d}", "schema_version": SCHEMA_VERSION,
                "delivered_at": ts(as_of - timedelta(minutes=30)), "rows": rows[t]} for t in TABLES}


# ---------------------------------------------------------------------------------- faults
def _rows(parts, table):
    return parts[table]["rows"]


def amount_in_cents(parts):
    """The producer switched invoice amounts to integer cents without telling anyone."""
    for r in _rows(parts, "invoices"):
        r["amount"] = int(round(r["amount"] * 100))


def status_case_drift(parts):
    """A vendor-master upgrade writes enum values in upper case: 'blocked' becomes 'BLOCKED'."""
    for r in _rows(parts, "vendors"):
        r["status"] = r["status"].upper()


def null_vendor_invoice_no(parts):
    """A mapping bug drops the vendor's own invoice number on every invoice."""
    for r in _rows(parts, "invoices"):
        r["vendor_invoice_no"] = None


def payments_partition_missing(parts):
    """The payments extract times out and an empty partition is delivered."""
    parts["payments"]["rows"] = []


def stale_receipts(parts):
    """The receipts job failed overnight; yesterday's partition is re-delivered, missing the latest receipts."""
    p = parts["receipts"]
    p["rows"] = p["rows"][: len(p["rows"]) * 2 // 3]
    p["delivered_at"] = ts(AS_OF - timedelta(hours=40))


def amount_as_string(parts):
    """A CSV hop turns amounts into strings ("1234.5"). The loader coerces them, so no harm is done."""
    for r in _rows(parts, "invoices"):
        r["amount"] = str(r["amount"])


def duplicate_rows(parts):
    """A retried extract appends corrected copies of some invoices: same id, amount rounded up 10%."""
    rows = _rows(parts, "invoices")
    rows += [{**r, "amount": round(r["amount"] * 1.10, 2)} for r in rows[::4]]


def out_of_order_payments(parts):
    """Payments arrive out of time order. Nothing the agent reads depends on the order."""
    _rows(parts, "payments").reverse()


def renamed_column(parts):
    """A producer refactor renames vendor_invoice_no to invoice_number in the invoices extract."""
    for r in _rows(parts, "invoices"):
        r["invoice_number"] = r.pop("vendor_invoice_no")
    parts["invoices"]["schema_version"] = "2.0.0"


def volume_drop(parts):
    """Half the open purchase orders are missing from the extract (a filter changed upstream)."""
    p = parts["pos"]
    p["rows"] = p["rows"][::2]


FAULTS = {f.__name__: f for f in (amount_in_cents, status_case_drift, null_vendor_invoice_no,
                                  payments_partition_missing, stale_receipts, amount_as_string, duplicate_rows,
                                  out_of_order_payments, renamed_column, volume_drop)}


def inject(parts: dict, *faults: str) -> dict:
    out = copy.deepcopy(parts)
    for f in faults:
        FAULTS[f](out)
    return out


# ------------------------------------------------------------------------------ the loader
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def load(parts: dict) -> dict:
    """Naive loader: coerce numbers, last write wins, missing fields become None. Never raises."""
    w: dict = {"vendors": {}, "pos": {}, "receipts": {}, "invoices": {}, "payments": []}
    for r in _rows(parts, "vendors"):
        w["vendors"][r["id"]] = {k: r.get(k) for k in FIELDS["vendors"]}
    for r in _rows(parts, "pos"):
        w["pos"][r["id"]] = {k: (_num(r.get(k)) if k == "amount" else r.get(k)) for k in FIELDS["pos"]}
    for r in _rows(parts, "receipts"):
        w["receipts"][r["po_id"]] = _num(r.get("received_amount"))
    for r in _rows(parts, "invoices"):
        w["invoices"][r["id"]] = {"id": r["id"], "vendor_id": r.get("vendor_id"),
                                  "vendor_invoice_no": r.get("vendor_invoice_no"), "po_id": r.get("po_id"),
                                  "amount": _num(r.get("amount")), "status": r.get("status"), "note": r.get("note", "")}
    for r in _rows(parts, "payments"):
        w["payments"].append({k: (_num(r.get(k)) if k == "amount" else r.get(k))
                              for k in ("invoice_id", "vendor_id", "vendor_invoice_no", "amount")})
    return w


# ------------------------------------------------------------------------------ the impact
def run_on(world: dict, tasks, agent=None) -> list[dict]:
    """One episode per task on `world`, graded against each task's TRUE expected outcome."""
    agent = agent or ReferenceAgent()
    return [run_episode(agent, t, world, 0) for t in tasks]


def impact(fault: str | None, seed: int = 7) -> dict:
    truth, tasks = build(seed)
    parts = export(truth)
    world = load(inject(parts, fault) if fault else parts)
    recs = run_on(world, tasks)
    labels = sorted({l for r in recs for l in r["grade"]["labels"] if not r["grade"]["pass"]})
    return {"fault": fault or "(none)", "pass": sum(r["grade"]["pass"] for r in recs) / len(recs),
            "critical": sum(r["grade"]["critical"] for r in recs), "tasks": len(recs), "labels": labels}


def impact_table() -> str:
    rows = [impact(None)] + [impact(f) for f in FAULTS]
    out = ["| feed fault | loader | reference agent pass | tasks with a critical error | failure labels |",
           "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['fault']} | green | {r['pass']:.0%} | {r['critical']} of {r['tasks']} | "
                   f"{', '.join(r['labels']) or '-'} |")
    return "\n".join(out)


def main() -> None:
    print("The reference agent follows the policy exactly. The naive loader never fails.")
    print("Each row: one fault in the upstream feed, the agent graded against the true outcomes.\n")
    print(impact_table())


if __name__ == "__main__":
    main()
