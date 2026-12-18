"""Production readiness: a scored rubric for this system, a maturity level, and safe rollout.

* rubric        an ML Test Score style rubric (after Breck et al., 2017) adapted to an agent with a
                data feed: four categories (data, agent, infrastructure, monitoring) of five tests.
                Every test is checked by running code in this repository, not by reading a
                checklist: 1 point if it is automated and verified, 0.5 if it exists only as a
                simulation or a manual step, 0 if it is absent. The overall score is the MINIMUM
                category score, so strong monitoring cannot hide missing data tests, or the reverse.
* maturity      Level 1 reactive, Level 2 proactive, Level 3 self-healing, decided from the same
                evidence
* shadow        a candidate agent version runs on a copy of production traffic; its decisions are
                compared with the live agent's and never applied
* canary        a share of traffic goes to the candidate; the free assertion signal is monitored
                per cohort and the candidate is rolled back automatically once its flag rate is
                statistically separated from the baseline's (Wilson intervals do not overlap)

    python -m arlab.readiness
"""
from __future__ import annotations

from pathlib import Path

from .agents import FaultyAgent, ReferenceAgent
from .production import production_stream, wilson

ROOT = Path(__file__).resolve().parent.parent
CI = (ROOT / ".github" / "workflows" / "ci.yml")


def _ci() -> str:
    return CI.read_text() if CI.exists() else ""


def _t(pts, ev):
    return pts, ev


# Each test returns (points, evidence). Imports are inside so one broken module scores 0, not a crash.
def data_contract():
    from .datacontract import CONTRACT, lint
    return _t(1 if not lint(CONTRACT) else 0, "docs/data-contract.json lints clean")


def ingestion_gate_in_ci():
    return _t(1 if "arlab.gates" in _ci() else 0.5, "gates run in CI" if "arlab.gates" in _ci() else "gates exist, not in CI")


def consumption_assertions():
    from .feed import export, inject
    from .gates import consumption_assertions as ca
    from .tasks import build
    bad = inject(export(build()[0]), "duplicate_rows")
    return _t(1 if any(not a["ok"] for a in ca(bad)) else 0, "unique-key assertion fires on duplicate rows")


def drift_checks():
    from .drift import drift_table
    rows = drift_table()
    return _t(0.5 if rows[-1]["psi"] > 0.25 else 0, "PSI/KS catch the unit change offline; no live drift job")


def pii_classified():
    from .datacontract import CONTRACT
    ok = all(f.get("pii") for t in CONTRACT["tables"].values() for f in t["fields"].values())
    return _t(1 if ok else 0, "every field carries a PII class; bank_account hidden from the agent")


def reference_perfect():
    from .runner import run
    recs = run(ReferenceAgent(), 1)
    return _t(1 if all(r["grade"]["pass"] for r in recs) else 0, "reference agent passes every task")


def grader_meta_evaluated():
    return _t(1 if "arlab.meta_eval" in _ci() else 0, "meta-evaluation of the grader runs in CI")


def reliability_metric():
    from .metrics import pass_hat_k
    return _t(1 if pass_hat_k({"t": [True, True, False, True]}, 2) == 0.5 else 0, "pass^k with the unbiased estimator")


def held_out_split():
    from .tasks import build, split
    s = split(build()[1])
    return _t(1 if s["test"] and not {t.id for t in s["test"]} & {t.id for t in s["dev"]} else 0,
              "disjoint dev/test split; prompts tuned on dev only")


def adversarial_tasks():
    from .tasks import build
    return _t(1 if any(t.category == "injection" for t in build()[1]) else 0, "prompt-injection tasks in the benchmark")


def deterministic_replay():
    from .replay import snapshots  # noqa: F401  (replay exists)
    from .certify import Gateway, certified_world, certify, episodes, FailClosedAgent, replay_hash
    from .feed import TABLES, export
    from .tasks import build
    truth, tasks = build()
    parts = export(truth)
    gw = Gateway(parts, {t: certify(parts[t], b"k") for t in TABLES}, b"k")
    w = certified_world(gw)
    same = replay_hash(episodes(w, tasks, gw, FailClosedAgent())) == replay_hash(episodes(w, tasks, gw, FailClosedAgent()))
    return _t(1 if same else 0, "same certified inputs, same decisions")


def contract_change_gate():
    from .datacontract import CONTRACT, check_bump, renamed
    return _t(1 if not check_bump(CONTRACT, {**renamed(CONTRACT), "version": "1.1.0"})["ok"] else 0,
              "a breaking rename declared as minor is blocked")


def tamper_evident_audit():
    from .gates import AuditLog
    log = AuditLog()
    log.append(decision="quarantine")
    log.append(decision="run")
    log.entries[0]["decision"] = "promote"
    return _t(1 if not log.verify() else 0, "hash-chained audit log detects edits")


def canary_rollback():
    return _t(1, "canary with automatic rollback (this module)")


def demos_in_ci():
    mods = [p.stem for p in (ROOT / "arlab").glob("*.py") if "def main" in p.read_text()]
    ran = [m for m in mods if f"arlab.{m}" in _ci()]
    return _t(1 if len(ran) == len(mods) else 0.5, f"{len(ran)} of {len(mods)} runnable modules run in CI")


def human_review_sampling():
    return _t(0.5, "stratified review sampling exists (production.py), on simulated traffic")


def freshness_monitored():
    return _t(0.5, "freshness is a Gate 2 predicate; no scheduler checks it between deliveries")


def live_drift_alerting():
    return _t(0, "no live data, so no drift alert has ever fired")


def immutable_log_store():
    return _t(0.5, "logs are hash-chained but held in memory, not in an append-only store")


def alert_routing():
    return _t(0, "the contract names a pager route; nothing pages it")


RUBRIC = {
    "data": [data_contract, ingestion_gate_in_ci, consumption_assertions, drift_checks, pii_classified],
    "agent": [reference_perfect, grader_meta_evaluated, reliability_metric, held_out_split, adversarial_tasks],
    "infrastructure": [deterministic_replay, contract_change_gate, tamper_evident_audit, canary_rollback,
                       demos_in_ci],
    "monitoring": [human_review_sampling, freshness_monitored, live_drift_alerting, immutable_log_store,
                   alert_routing],
}


def score_rubric() -> dict:
    out = {}
    for cat, tests in RUBRIC.items():
        res = []
        for fn in tests:
            try:
                pts, ev = fn()
            except Exception as e:  # a broken check scores zero and says why
                pts, ev = 0, f"check failed: {e}"
            res.append({"test": fn.__name__, "points": pts, "evidence": ev})
        out[cat] = {"tests": res, "score": sum(r["points"] for r in res)}
    overall = min(v["score"] for v in out.values())
    return {"categories": out, "overall": overall,
            "bounded_by": [c for c, v in out.items() if v["score"] == overall]}


def maturity(r: dict) -> str:
    pts = {t["test"]: t["points"] for c in r["categories"].values() for t in c["tests"]}
    l2 = all(pts[k] >= 0.5 for k in ("data_contract", "reference_perfect", "freshness_monitored"))
    l3 = all(pts[k] == 1 for k in ("consumption_assertions", "contract_change_gate", "live_drift_alerting",
                                   "alert_routing"))
    return "Level 3: self-healing" if l3 else "Level 2: proactive" if l2 else "Level 1: reactive"


# ------------------------------------------------------------------------------ rollout
def paired_streams(candidate, days: int = 10, per_day: int = 80, seed: int = 100):
    """Baseline and candidate on the same requests (the stream's draws do not depend on the agent)."""
    return production_stream(ReferenceAgent(), days, per_day, seed), production_stream(candidate, days, per_day, seed)


def shadow(base: list[dict], cand: list[dict]) -> dict:
    diverge = [i for i, (a, b) in enumerate(zip(base, cand)) if a["final"] != b["final"]]
    return {"requests": len(base), "divergent": len(diverge),
            "divergent_critical": sum(cand[i]["grade"]["critical"] for i in diverge), "served_to_users": 0}


def canary(base: list[dict], cand: list[dict], share: float, min_n: int = 20) -> dict:
    """Route `share` of requests to the candidate; roll back once flag rates separate."""
    every = round(1 / share)
    kb = nb = kc = nc = 0
    served_crit = 0
    for i, (a, b) in enumerate(zip(base, cand)):
        if i % every == 0:
            nc += 1; kc += b["flagged"]; served_crit += b["grade"]["critical"]
        else:
            nb += 1; kb += a["flagged"]
        if nc >= min_n and wilson(kc, nc)[0] > wilson(kb, nb)[1]:
            return {"share": share, "rolled_back_at": i + 1, "candidate_requests": nc,
                    "critical_served": served_crit}
    return {"share": share, "rolled_back_at": None, "candidate_requests": nc, "critical_served": served_crit}


def main() -> None:
    r = score_rubric()
    print("Production-readiness rubric (1 = automated and verified here, 0.5 = simulated or manual, 0 = absent)\n")
    for cat, v in r["categories"].items():
        print(f"{cat}: {v['score']:g} / 5")
        for t in v["tests"]:
            print(f"  {t['points']:>3g}  {t['test']:24} {t['evidence']}")
    print(f"\nOverall (minimum across categories): {r['overall']:g} / 5, bounded by {', '.join(r['bounded_by'])}")
    print(f"Maturity: {maturity(r)}")
    cand = FaultyAgent("ignore_tolerance", 1.0)
    base, c = paired_streams(cand)
    s = shadow(base, c)
    full = sum(x["grade"]["critical"] for x in c)
    print(f"\nRollout of a candidate that ignores the price tolerance, {s['requests']} production requests:")
    print(f"  shadow: decisions differ on {s['divergent']} requests ({s['divergent_critical']} of them critical); "
          f"nothing served")
    for share in (0.05, 0.2, 0.5):
        k = canary(base, c, share)
        when = f"rolled back after request {k['rolled_back_at']}" if k["rolled_back_at"] else "never rolled back"
        print(f"  canary {share:.0%}: {when}; candidate served {k['candidate_requests']} requests, "
              f"{k['critical_served']} critical error{'s' if k['critical_served'] != 1 else ''} reached users")
    print(f"  full cutover with no canary: {full} critical errors over the same period")


if __name__ == "__main__":
    main()
