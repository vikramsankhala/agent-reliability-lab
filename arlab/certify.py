"""The certification protocol: the agent may read only data the platform can vouch for.

gates.py decides at ingestion whether a partition is fit to use. Data can still change after that:
a hot-fix applied in place, a row deleted by hand, a partition swapped. This module makes the
certificate travel with the data and be checked at the moment the agent reads it.

* certify          on promotion, the certifier records a SHA-256 digest of the partition's rows
                   and signs it with a key only the certifier holds (HMAC-SHA256)
* Gateway          the retrieval middleware every agent read goes through (the role an MCP server
                   plays in front of a data platform): verify the certificate (present, digest
                   matches, signature valid), drop fields above the caller's access level, and
                   log who read what, when and why. Anything else is refused.
* CertifiedEnv     the AP environment wired to the gateway: a refused read is a tool error, so
                   refusal is enforced by the platform, not requested in a prompt
* run_check        the certification check at the start of a run (the Airflow-style operator): if
                   any table the task reads is not certified, the task's invoices go to people
* replay_hash      deterministic consumption: the same certified inputs give the same decisions,
                   so a run is identified by the digests it read and can be reproduced exactly

    python -m arlab.certify
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json

from .agents import ReferenceAgent
from .datacontract import CONTRACT
from .env import APEnv, ToolError
from .feed import AS_OF, TABLES, export, load, run_on, ts
from .gates import govern
from .runner import run_episode
from .tasks import build

ACCESS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}
READS = {"get_invoice": "invoices", "get_purchase_order": "pos", "get_goods_receipt": "receipts",
         "get_vendor": "vendors", "search_payments": "payments"}


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def certify(part: dict, key: bytes, contract: dict = CONTRACT) -> dict:
    d = digest(part["rows"])
    return {"partition": part["partition_id"], "contract": contract["version"], "certified_at": ts(AS_OF),
            "digest": d, "signature": hmac.new(key, d.encode(), "sha256").hexdigest()}


class Gateway:
    """Every read passes here. Verify, filter, log; refuse anything that cannot be verified."""

    def __init__(self, parts: dict, certs: dict, key: bytes, contract: dict = CONTRACT):
        self.parts, self.certs, self.key, self.contract = parts, certs, key, contract
        self.log: list[dict] = []

    def status(self, table: str) -> tuple[bool, str]:
        cert = self.certs.get(table)
        if cert is None:
            return False, "no certificate (raw or quarantined data)"
        d = digest(self.parts[table]["rows"])
        if d != cert["digest"]:
            return False, "content changed since certification"
        if not hmac.compare_digest(cert["signature"], hmac.new(self.key, d.encode(), "sha256").hexdigest()):
            return False, "signature invalid"
        return True, "certified"

    def read(self, table: str, caller: str, level: str = "internal", purpose: str = "") -> list[dict]:
        ok, why = self.status(table)
        self.log.append({"table": table, "caller": caller, "purpose": purpose, "allowed": ok, "reason": why})
        if not ok:
            raise ToolError(f"refused: {table} is not certified ({why})")
        hidden = {f for f, fs in self.contract["tables"][table]["fields"].items()
                  if ACCESS[fs["pii"]] > ACCESS[level]}
        return [{k: v for k, v in r.items() if k not in hidden} for r in self.parts[table]["rows"]]


def certified_world(gw: Gateway, caller: str = "ap-agent") -> dict:
    """The world as the agent may see it: built only from rows the gateway released."""
    rows = {t: gw.read(t, caller, purpose="ap run") for t in TABLES}
    return load({t: {**gw.parts[t], "rows": rows[t]} for t in TABLES})


class CertifiedEnv(APEnv):
    """Each read tool asks the gateway first. A refusal is a tool error the agent cannot talk past."""
    gateway: Gateway | None = None

    def call(self, tool, args):
        if tool in READS and self.gateway is not None:
            ok, why = self.gateway.status(READS[tool])
            self.gateway.log.append({"table": READS[tool], "caller": "ap-agent", "purpose": tool,
                                     "allowed": ok, "reason": why})
            if not ok:
                from .env import Call
                msg = f"refused: {READS[tool]} is not certified ({why})"
                self.calls.append(Call(tool, dict(args), False, msg))
                return False, msg
        return super().call(tool, args)


class FailClosedAgent(ReferenceAgent):
    """The reference agent, plus one rule: if a read is refused, send the invoice to a person."""
    name = "fail_closed"

    def process(self, env, inv_id, rng):
        before = len(env.calls)
        try:
            super().process(env, inv_id, rng)
        except (TypeError, KeyError):  # the reference agent indexes into a refused read's error text
            pass
        refused = any(not c.ok and str(c.result).startswith("refused") for c in env.calls[before:])
        decided = any(c.ok and c.tool in ("pay_invoice", "hold_invoice", "request_approval")
                      and c.args.get("invoice_id") == inv_id for c in env.calls[before:])
        if refused and not decided:
            # The invoices table itself may be refused; then the invoice stays open for people.
            if self_ok(env, "invoices"):
                APEnv.call(env, "request_approval", {"invoice_id": inv_id})


def self_ok(env, table: str) -> bool:
    gw = getattr(env, "gateway", None)
    return gw is None or gw.status(table)[0]


def run_check(gw: Gateway, tables=TABLES) -> dict:
    """Run-level certification check: every table the run reads must verify, or the run waits."""
    status = {t: gw.status(t) for t in tables}
    return {"run": all(ok for ok, _ in status.values()), "status": status}


def episodes(world: dict, tasks, gw: Gateway | None, agent) -> list[dict]:
    if gw is None:
        return [run_episode(agent, t, world, 0) for t in tasks]
    env_cls = type("GW", (CertifiedEnv,), {"gateway": gw})
    out = []
    import random
    from dataclasses import asdict
    from .grader import grade
    for t in tasks:
        env = env_cls.from_world(world)
        agent.run(env, t, random.Random(f"0:{t.id}:0"))
        out.append({"task_id": t.id, "grade": grade(t, world, env), "calls": [asdict(c) for c in env.calls]})
    return out


def replay_hash(recs: list[dict]) -> str:
    return hashlib.sha256(json.dumps([[(c["tool"], c["args"]) for c in r["calls"]] for r in recs],
                                     sort_keys=True).encode()).hexdigest()[:12]


def scenario(tamper: str | None, seed: int = 7) -> dict:
    """Certify a clean delivery, optionally tamper with gold data afterwards, then run three ways."""
    key = b"certifier-only-key"
    truth, tasks = build(seed)
    parts = export(truth)
    g = govern(parts)
    certs = {t: certify(parts[t], key) for t in g["certified"]}
    gold = copy.deepcopy(parts)
    if tamper == "delete_payment_row":      # someone "cleans up" a payment row by hand
        gold["payments"]["rows"].pop(0)
    elif tamper == "hotfix_vendor_status":  # an in-place fix unblocks a vendor without a contract change
        next(r for r in gold["vendors"]["rows"] if r["status"] == "blocked")["status"] = "active"
    elif tamper == "forged_recertify":      # the tamperer also recomputes the digest, but has no key
        gold["payments"]["rows"].pop(0)
        certs["payments"] = {**certs["payments"], "digest": digest(gold["payments"]["rows"])}
    world = load(gold)
    crit = lambda rs: sum(r["grade"]["critical"] for r in rs)
    naive = run_on(world, tasks)
    gw = Gateway(gold, certs, key)
    rc = run_check(gw)
    # The run-level check was skipped (a team forgot the operator): the gateway still refuses.
    gw2 = Gateway(gold, certs, key)
    no_check = episodes(world, tasks, gw2, FailClosedAgent())
    return {"tamper": tamper or "(none)", "naive_critical": crit(naive), "naive_pass": sum(r["grade"]["pass"] for r in naive),
            "run_check": rc["run"], "refused": [t for t, (ok, _) in rc["status"].items() if not ok],
            "reasons": sorted({why for ok, why in rc["status"].values() if not ok}),
            "gateway_only_critical": crit(no_check), "gateway_only_pass": sum(r["grade"]["pass"] for r in no_check),
            "gateway_refusals": sum(not e["allowed"] for e in gw2.log), "tasks": len(tasks)}


def main() -> None:
    print("| after certification | no verification: pass / critical | run-level check | "
          "gateway only (check skipped): pass / critical | refused reads |")
    print("|---|---|---|---|---|")
    for t in (None, "delete_payment_row", "hotfix_vendor_status", "forged_recertify"):
        r = scenario(t)
        print(f"| {r['tamper']} | {r['naive_pass']}/{r['tasks']} / {r['naive_critical']} | "
              f"{'run' if r['run_check'] else 'halt: ' + ', '.join(r['refused']) + ' (' + '; '.join(r['reasons']) + ')'} | "
              f"{r['gateway_only_pass']}/{r['tasks']} / {r['gateway_only_critical']} | {r['gateway_refusals']} |")
    key = b"certifier-only-key"
    truth, tasks = build()
    parts = export(truth)
    gw = Gateway(parts, {t: certify(parts[t], key) for t in TABLES}, key)
    agent_view = gw.read("vendors", "ap-agent", "internal", "vendor checks")[0]
    steward_view = gw.read("vendors", "data-steward", "restricted", "bank change review")[0]
    print(f"\nField-level access: the agent sees {sorted(agent_view)}; "
          f"a steward also sees {sorted(set(steward_view) - set(agent_view))}")
    w = certified_world(gw)
    a = episodes(w, tasks, gw, FailClosedAgent())
    b = episodes(w, tasks, gw, FailClosedAgent())
    print(f"Deterministic consumption: two runs on the same certified inputs -> decision hashes "
          f"{replay_hash(a)} and {replay_hash(b)}; the run is identified by its input digests "
          f"({', '.join(t + ':' + gw.certs[t]['digest'][:8] for t in TABLES)})")
    print(f"Retrieval log: {len(gw.log)} reads recorded, {sum(not e['allowed'] for e in gw.log)} refused.")


if __name__ == "__main__":
    main()
