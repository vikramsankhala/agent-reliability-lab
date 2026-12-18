"""Active governance: three enforcement gates between the ERP feed and the agent.

* Gate 1, pre-merge     a contract change is linted and its version bump checked before it merges
                        (datacontract.lint / check_bump). Schema breaks become failed PRs.
* Gate 2, ingestion     every delivered partition is scored against the contract: types, required
                        fields and null rates, enumerations, ranges, volume, freshness, schema
                        version. Score 1.0 promotes it to the certified ("gold") zone; anything less
                        quarantines it. There is no partial promotion and no manual override.
* Gate 3, consumption   just before the agent reads certified data: unique business keys,
                        event ordering, referential integrity. A failure here that Gate 2 passed is
                        a gap in the contract, and the report says which predicate to add.

The circuit breaker: the AP run reads all five tables, so if any of them is quarantined or fails
Gate 3 the run does not start. Its invoices are routed to people instead (fail closed: refuse
rather than act on data the platform cannot vouch for). Every decision is appended to a
hash-chained audit log, so no promotion or quarantine can be removed or edited unnoticed.

    python -m arlab.gates
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime

from .datacontract import CONTRACT, check_bump, lint
from .feed import AS_OF, FAULTS, export, inject, load, run_on
from .tasks import build

TS = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")


def _is(t: str, v) -> bool:
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "timestamp":
        return isinstance(v, str) and bool(TS.match(v))
    return isinstance(v, str)


def _parse(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=AS_OF.tzinfo)


# ------------------------------------------------------------------------- Gate 2: ingestion
def predicates(part: dict, contract: dict = CONTRACT, now: datetime = AS_OF) -> list[dict]:
    """Every contract predicate for one partition, with expected and actual values."""
    spec = contract["tables"][part["table"]]
    rows, out = part["rows"], []

    def add(name, ok, expected, actual):
        out.append({"predicate": name, "ok": bool(ok), "expected": expected, "actual": actual})

    major = lambda v: str(v).split(".")[0]
    add("schema_version", major(part["schema_version"]) == major(contract["version"]),
        f"{major(contract['version'])}.x", part["schema_version"])
    vol = spec["volume"]
    add("volume", vol["min"] <= len(rows) <= vol["max"], f"{vol['min']}..{vol['max']} rows", len(rows))
    age = (now - _parse(part["delivered_at"])).total_seconds() / 3600
    add("freshness", age <= spec["freshness_hours"], f"<= {spec['freshness_hours']}h", f"{age:.0f}h")
    extra = sorted({k for r in rows for k in r} - set(spec["fields"]))
    add("no_unknown_columns", not extra, "only contract fields", extra or "none")
    for f, fs in spec["fields"].items():
        vals = [r.get(f) for r in rows]
        nulls = sum(v is None for v in vals)
        if fs.get("required"):
            limit = fs.get("max_null_rate", 0.0)
            rate = nulls / len(vals) if vals else 0.0
            add(f"{f}.not_null", rate <= limit, f"null rate <= {limit:.0%}", f"{rate:.0%}")
        present = [v for v in vals if v is not None]
        bad = [v for v in present if not _is(fs["type"], v)]
        add(f"{f}.type", not bad, fs["type"], f"{len(bad)} bad, e.g. {bad[0]!r}" if bad else "ok")
        if "enum" in fs:
            off = sorted({str(v) for v in present} - set(fs["enum"]))
            add(f"{f}.enum", not off, fs["enum"], off or "ok")
        if fs["type"] == "number" and ("min" in fs or "max" in fs):
            nums = [v for v in present if _is("number", v)]
            lo, hi = fs.get("min", float("-inf")), fs.get("max", float("inf"))
            out_ = [v for v in nums if not lo <= v <= hi]
            add(f"{f}.range", not out_, f"{lo}..{hi} {fs.get('unit', '')}".strip(),
                f"{len(out_)} outside, max {max(nums):,.0f}" if out_ else "ok")
    return out


def score(preds: list[dict]) -> float:
    return sum(p["ok"] for p in preds) / len(preds)


# ----------------------------------------------------------------------- Gate 3: consumption
def consumption_assertions(parts: dict, contract: dict = CONTRACT) -> list[dict]:
    """Last-mile checks on certified data: business-key uniqueness, ordering, referential integrity."""
    out = []
    for t, spec in contract["tables"].items():
        rows = parts[t]["rows"]
        keys = [tuple(r.get(k) for k in spec["business_key"]) for r in rows]
        dup = len(keys) - len(set(keys))
        out.append({"table": t, "assertion": f"unique({', '.join(spec['business_key'])})", "ok": dup == 0,
                    "actual": f"{dup} duplicate keys" if dup else "ok"})
        o = spec.get("ordering")
        if o:
            ts_ = [r.get(o["field"]) for r in rows]
            back = sum(1 for a, b in zip(ts_, ts_[1:]) if a and b and b < a)
            out.append({"table": t, "assertion": f"monotonic({o['field']})", "ok": back == 0,
                        "actual": f"{back} steps back in time" if back else "ok"})
    vendors = {r["id"] for r in parts["vendors"]["rows"]}
    for t in ("pos", "invoices", "payments"):
        orphans = sum(r.get("vendor_id") not in vendors for r in parts[t]["rows"])
        out.append({"table": t, "assertion": "vendor_id references vendors", "ok": orphans == 0,
                    "actual": f"{orphans} orphans" if orphans else "ok"})
    return out


# ------------------------------------------------------------------------------- audit log
class AuditLog:
    """Append-only, hash-chained. Each entry commits to the one before it."""

    def __init__(self):
        self.entries: list[dict] = []

    def append(self, **entry) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "0" * 16
        body = {"seq": len(self.entries), **entry, "prev": prev}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]
        self.entries.append(body)
        return body

    def verify(self) -> bool:
        prev = "0" * 16
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if e["prev"] != prev or hashlib.sha256(json.dumps(body, sort_keys=True, default=str)
                                                   .encode()).hexdigest()[:16] != e["hash"]:
                return False
            prev = e["hash"]
        return True


# ----------------------------------------------------------------------------- the pipeline
def govern(parts: dict, contract: dict = CONTRACT, now: datetime = AS_OF, log: AuditLog | None = None) -> dict:
    """Gate 2 on every partition, then Gate 3 on the certified set, then the circuit breaker."""
    log = log or AuditLog()
    certified, quarantined = {}, {}
    for t, p in parts.items():
        preds = predicates(p, contract, now)
        s = score(preds)
        failed = [x for x in preds if not x["ok"]]
        decision = "promote" if s == 1.0 else "quarantine"
        log.append(partition=p["partition_id"], contract=contract["version"], gate="ingestion",
                   decision=decision, score=round(s, 3), failed=[x["predicate"] for x in failed])
        (certified if decision == "promote" else quarantined)[t] = {"partition": p, "failed": failed, "score": s}
    g3 = consumption_assertions(parts, contract) if not quarantined else []
    g3_failed = [a for a in g3 if not a["ok"]]
    for a in g3_failed:
        log.append(partition=parts[a["table"]]["partition_id"], contract=contract["version"], gate="consumption",
                   decision="halt", assertion=a["assertion"], actual=a["actual"],
                   contract_gap=f"add {a['assertion']} to {a['table']} ingestion predicates")
    run = not quarantined and not g3_failed
    log.append(partition="ap-run/" + f"{now:%Y-%m-%d}", contract=contract["version"], gate="circuit_breaker",
               decision="run" if run else "halt: invoices routed to people",
               blocked_by=sorted(quarantined) + sorted({a["table"] for a in g3_failed}))
    return {"run": run, "quarantined": quarantined, "certified": certified, "consumption_failed": g3_failed,
            "log": log}


def fault_matrix(seed: int = 7) -> list[dict]:
    """For every feed fault: what the naive pipeline does to the agent, and which gate stops it."""
    truth, tasks = build(seed)
    base = export(truth)
    rows = []
    for f in [None, *FAULTS]:
        parts = inject(base, f) if f else base
        naive = run_on(load(parts), tasks)
        g = govern(parts)
        if g["run"]:
            gated = run_on(load(parts), tasks)
            gated_crit, deferred = sum(r["grade"]["critical"] for r in gated), 0
        else:
            gated_crit, deferred = 0, len(tasks)
        g1 = None
        if f == "renamed_column":
            from .datacontract import renamed
            g1 = check_bump(CONTRACT, {**renamed(CONTRACT), "version": "1.1.0"})["ok"]
        rows.append({
            "fault": f or "(none)",
            "naive_pass": sum(r["grade"]["pass"] for r in naive) / len(naive),
            "naive_critical": sum(r["grade"]["critical"] for r in naive),
            "gate1": "blocks the PR" if g1 is False else "-",
            "gate2": "; ".join(f"{t}: {', '.join(x['predicate'] for x in q['failed'])}"
                               for t, q in g["quarantined"].items()) or "pass",
            "gate3": "; ".join(f"{a['table']}: {a['assertion']}" for a in g["consumption_failed"]) or
                     ("pass" if not g["quarantined"] else "not reached"),
            "gated_critical": gated_crit, "deferred": deferred, "tasks": len(tasks),
            "harmful": sum(r["grade"]["critical"] or not r["grade"]["pass"] for r in naive) > 0})
    return rows


def main() -> None:
    print("Gate 1 on the contract itself:", lint(CONTRACT) or "lint clean")
    rows = fault_matrix()
    print("\n| feed fault | naive: pass / critical | Gate 2 (ingestion) quarantines | Gate 3 (consumption) "
          "| gated: critical / deferred to people |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['fault']} | {r['naive_pass']:.0%} / {r['naive_critical']} | {r['gate2']} | {r['gate3']} | "
              f"{r['gated_critical']} / {r['deferred']} of {r['tasks']} |")
    harmful = [r for r in rows if r["harmful"]]
    caught = [r for r in harmful if r["deferred"]]
    alarms = [r for r in rows if not r["harmful"] and r["deferred"]]
    print(f"\nHarmful faults stopped before the agent acted: {len(caught)} of {len(harmful)}. "
          f"Critical errors: naive {sum(r['naive_critical'] for r in rows)}, "
          f"gated {sum(r['gated_critical'] for r in rows)}.")
    print(f"Harmless faults that still halted the run (the price of strictness): "
          f"{', '.join(r['fault'] for r in alarms) or 'none'}.")
    print("Rename shipped as a minor version: Gate 1", next(r["gate1"] for r in rows if r["fault"] == "renamed_column"))
    truth, _ = build()
    g = govern(inject(export(truth), "duplicate_rows"))
    gap = next(e for e in g["log"].entries if e.get("contract_gap"))
    print(f"\nContract gap found at the last mile: {gap['contract_gap']}")
    print(f"Audit log: {len(g['log'].entries)} entries, chain verifies: {g['log'].verify()}")
    halt = next(e for e in g["log"].entries if e["decision"] == "halt")
    halt["decision"] = "promote"
    print(f"After rewriting the halt on {halt['partition']} as a promotion, chain verifies: {g['log'].verify()}")


if __name__ == "__main__":
    main()
