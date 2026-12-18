"""Tests for the v0.4 data-reliability modules (see docs/deck-map-data.md)."""
import copy

from arlab.certify import FailClosedAgent, Gateway, certified_world, certify, digest, episodes, replay_hash, scenario
from arlab.datacontract import (CONTRACT, agent_dependencies, check_bump, classify_change, coverage, draft_from_profile,
                                lint, n1_matrix, renamed, transition)
from arlab.drift import ks, leakage_study, psi, replay_parity
from arlab.feed import FAULTS, TABLES, export, impact, inject, load
from arlab.gates import AuditLog, consumption_assertions, fault_matrix, govern, predicates, score
from arlab.readiness import canary, maturity, paired_streams, score_rubric, shadow
from arlab.agents import FaultyAgent
from arlab.tasks import build

TRUTH, TASKS = build()
PARTS = export(TRUTH)


# ------------------------------------------------------------------------------------ feed
def test_clean_feed_round_trips_to_the_same_world():
    w = load(PARTS)
    for t in ("vendors", "pos", "receipts"):
        assert w[t] == {k: (v if t != "vendors" else {f: v[f] for f in w[t][k]}) for k, v in TRUTH[t].items()}
    assert impact(None)["pass"] == 1.0


def test_loader_never_raises_and_faults_hurt_the_reference_agent():
    for f in FAULTS:
        load(inject(PARTS, f))  # green pipeline: no exception, whatever the fault
    assert impact("status_case_drift")["critical"] > 0
    assert impact("payments_partition_missing")["critical"] > 0
    assert impact("amount_as_string")["pass"] == 1.0  # coerced: harmless


# -------------------------------------------------------------------------------- contract
def test_contract_lints_clean_and_lint_finds_gaps():
    assert lint(CONTRACT) == []
    bad = copy.deepcopy(CONTRACT)
    bad["owner"].pop("pager")
    bad["tables"]["pos"]["fields"]["amount"].pop("unit")
    bad["tables"]["vendors"]["fields"]["name"].pop("pii")
    probs = lint(bad)
    assert any("pager" in p for p in probs) and any("unit" in p for p in probs) and any("PII" in p for p in probs)


def test_semver_classification():
    assert classify_change(CONTRACT, renamed(CONTRACT))[0] == "major"
    assert classify_change(CONTRACT, transition(CONTRACT))[0] == "minor"
    assert not check_bump(CONTRACT, {**renamed(CONTRACT), "version": "1.1.0"})["ok"]
    assert check_bump(CONTRACT, renamed(CONTRACT))["ok"]
    cents = copy.deepcopy(CONTRACT)
    cents["tables"]["invoices"]["fields"]["amount"]["unit"] = "USD cents"
    assert classify_change(CONTRACT, cents)[0] == "major"


def test_contract_covers_every_field_the_agent_reads_and_hides_bank_account():
    assert all(not r["missing"] for r in coverage().values())
    assert "bank_account" not in agent_dependencies()["vendors"]


def test_n1_matrix_and_profiling_draft():
    deps = agent_dependencies()
    m = {(r["consumer"], r["contract"]): r["ok"] for r in n1_matrix([CONTRACT, transition(CONTRACT), renamed(CONTRACT)],
                                                                      {"v1": deps})}
    assert m[("v1", "1.0.0")] and m[("v1", "1.1.0")] and not m[("v1", "2.0.0")]
    d = draft_from_profile(PARTS)
    assert d["tables"]["invoices"]["fields"]["amount"]["type"] == "number"
    assert "unit" not in d["tables"]["invoices"]["fields"]["amount"]  # profiling cannot know units


# ------------------------------------------------------------------------------------ gates
def test_clean_delivery_scores_one_and_runs():
    assert all(score(predicates(p)) == 1.0 for p in PARTS.values())
    g = govern(PARTS)
    assert g["run"] and not g["quarantined"] and g["log"].verify()


def test_every_harmful_fault_is_stopped_and_no_critical_error_gets_through():
    rows = fault_matrix()
    harmful = [r for r in rows if r["harmful"]]
    assert harmful and all(r["deferred"] for r in harmful)
    assert sum(r["gated_critical"] for r in rows) == 0
    assert sum(r["naive_critical"] for r in rows) > 0


def test_gate3_catches_what_gate2_missed():
    g = govern(inject(PARTS, "duplicate_rows"))
    assert not g["quarantined"] and g["consumption_failed"] and not g["run"]
    assert any(e.get("contract_gap") for e in g["log"].entries)
    assert all(a["ok"] for a in consumption_assertions(PARTS))


def test_audit_log_is_tamper_evident():
    log = AuditLog()
    log.append(decision="quarantine"); log.append(decision="run")
    assert log.verify()
    log.entries[0]["decision"] = "promote"
    assert not log.verify()


# ------------------------------------------------------------------------------- certification
def test_gateway_refuses_changed_or_forged_data_and_filters_pii():
    key = b"k"
    certs = {t: certify(PARTS[t], key) for t in TABLES}
    gw = Gateway(PARTS, certs, key)
    assert all(gw.status(t)[0] for t in TABLES)
    assert "bank_account" not in gw.read("vendors", "agent", "internal")[0]
    assert "bank_account" in gw.read("vendors", "steward", "restricted")[0]
    tampered = copy.deepcopy(PARTS); tampered["payments"]["rows"].pop()
    assert Gateway(tampered, certs, key).status("payments") == (False, "content changed since certification")
    forged = {**certs, "payments": {**certs["payments"], "digest": digest(tampered["payments"]["rows"])}}
    assert Gateway(tampered, forged, key).status("payments") == (False, "signature invalid")


def test_tamper_after_certification_causes_no_critical_error_when_verified():
    for t in ("delete_payment_row", "hotfix_vendor_status", "forged_recertify"):
        r = scenario(t)
        assert r["naive_critical"] > 0 and not r["run_check"] and r["gateway_only_critical"] == 0


def test_consumption_is_deterministic():
    key = b"k"
    gw = Gateway(PARTS, {t: certify(PARTS[t], key) for t in TABLES}, key)
    w = certified_world(gw)
    assert replay_hash(episodes(w, TASKS, gw, FailClosedAgent())) == replay_hash(episodes(w, TASKS, gw, FailClosedAgent()))


# ------------------------------------------------------------------------------------- drift
def test_psi_and_ks():
    a = [float(x) for x in range(1, 201)]
    assert psi(a, a) < 1e-9 and ks(a, a)[0] == 0
    big = [x * 100 for x in a]
    assert psi(a, big) > 0.25 and ks(a, big)[1] < 1e-6


def test_point_in_time_join_removes_leak_and_skew():
    L = leakage_study()
    assert L["leaky_accuracy"] > L["pit_accuracy"] + 0.2
    R = replay_parity()
    assert R["skew_versioned"] == 0 and R["skew_latest"] > 0


# --------------------------------------------------------------------------------- readiness
def test_rubric_overall_is_the_weakest_category():
    r = score_rubric()
    assert r["overall"] == min(c["score"] for c in r["categories"].values())
    assert "monitoring" in r["bounded_by"] and maturity(r).startswith("Level 2")


def test_canary_rolls_back_bad_candidate_and_limits_harm():
    base, cand = paired_streams(FaultyAgent("ignore_tolerance", 1.0), days=6)
    assert shadow(base, cand)["divergent"] > 0
    k = canary(base, cand, 0.2)
    assert k["rolled_back_at"] is not None
    assert k["critical_served"] < sum(x["grade"]["critical"] for x in cand)
    assert canary(base, base, 0.2)["rolled_back_at"] is None
