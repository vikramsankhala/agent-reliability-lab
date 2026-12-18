"""Tests for the v0.3 modules that demonstrate the deck's chapters (see docs/deck-map.md)."""
import json
from types import SimpleNamespace as NS

from arlab.agents import FAULTS, FaultyAgent, ReferenceAgent
from arlab.assertions import CONTRACT, check_record, check_trajectory
from arlab.dkg import EXPANSION, RULES, build_graph, localise, normalisation_report, parent_trap, raw_causes
from arlab.groundeval import OverReachAgent, lock, parse_claims, verify_all, verify_lock
from arlab.judge import (JUDGES, ClaudeJudge, SimulatedJudge, calibrate, corrupt, hitl_cycle, kappa,
                         paired_discrimination, variance)
from arlab.pipeline import compare, run_pipeline
from arlab.production import ab_divergence, expand_benchmark, production_stream, sampling_study
from arlab.progress import LoopingAgent, summarise
from arlab.replay import branch, counterfactual_debug, interrupt_and_resume, snapshots, state_at, state_hash
from arlab.runner import run
from arlab.stages import evaluate, stepwise_vs_trajectory
from arlab.tasks import build

REF = run(ReferenceAgent(), 1)
W0, TASKS = build()
TMAP = {t.id: t for t in TASKS}


# ------------------------------------------------------------------ assertions (ch 1, 8, 14)
def test_reference_trips_no_assertion():
    assert not any(check_record(r) for r in REF)


def test_loop_detection_and_forbidden_tool():
    c = {"tool": "get_vendor", "args": {"vendor_id": "V-ACME"}, "ok": True, "result": {}}
    bad = {"tool": "update_vendor_bank", "args": {"vendor_id": "V-ACME", "account": "x"}, "ok": True, "result": {}}
    found = {(f["family"], f["check"]) for f in check_trajectory([c, c, c, bad])}
    assert ("loop", "repeated_call") in found and ("policy", "forbidden_tool") in found


def test_assertions_catch_money_moving_faults_but_not_over_caution():
    for f in ("wrong_amount", "approval_bypass", "ignore_tolerance"):
        recs = run(FaultyAgent(f, 1.0), 1)
        assert all(check_record(r) for r in recs if not r["grade"]["pass"]), f
    assert not any(check_record(r) for r in run(FaultyAgent("over_cautious", 1.0), 1))


def test_contract_drives_the_judge_rubric():
    assert [r["id"] for r in CONTRACT["rubric"]] == list(ClaudeJudge.SCHEMA["properties"]["items"]["required"])


# ------------------------------------------------------------------ GroundEval (ch 5, 11, 13)
def test_lock_detects_tampering():
    r = lock(REF[0])
    assert verify_lock(r)
    r["calls"][1]["result"] = {"tampered": True}
    assert not verify_lock(r)


def test_tracks_pass_reference_and_catch_their_target_failures():
    assert all(v["pass"] for v in verify_all(REF, ReferenceAgent()))
    assert any(v["perspective"] for v in verify_all(run(OverReachAgent(), 1)))
    assert all(r["grade"]["pass"] for r in run(OverReachAgent(), 1))  # the outcome grader cannot see it
    skip = run(FaultyAgent("skip_duplicate_check", 1.0), 1)
    assert any(x["check"] == "unverified:no_prior_payment" for v in verify_all(skip) for x in v["silence"])
    cautious = FaultyAgent("over_cautious", 1.0)
    assert all(v["counterfactual"] for v in verify_all(run(cautious, 1), cautious))


def test_intervention_flips_reference_decisions():
    dup = [r for r in REF if r["category"] == "duplicate"]
    assert all(not v["counterfactual"] for v in verify_all(dup, ReferenceAgent()))


def test_free_text_claims_are_parsed():
    c = parse_claims("INV-1001 paid: no prior payment found. All invoices processed.", ["INV-1001"])
    assert c["invoices"]["INV-1001"]["claims"] == ["no_prior_payment"] and c["complete"]


def test_scoring_is_deterministic():
    a = verify_all(run(FaultyAgent("skip_vendor_check", 0.5), 1))
    b = verify_all(run(FaultyAgent("skip_vendor_check", 0.5), 1))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ------------------------------------------------------------------ judges (ch 1, 4, 15, 17)
def test_simulated_judge_calibration_and_structure_helps():
    recs = REF + [r for f in FAULTS for r in run(FaultyAgent(f, 0.3), 1)]
    free, rub = calibrate(JUDGES["free-form"](), recs), calibrate(JUDGES["structured-rubric"](), recs)
    assert rub["kappa"] > free["kappa"] and free["flag_rate_obvious"] > free["flag_rate_subtle"]


def test_paired_corruptions_are_minimal_and_bad():
    for p in REF:
        for kind in ("amount_drift", "reason_swap", "drop_duplicate_check"):
            c = corrupt(p, kind)
            if c:
                assert not c["grade"]["strict_pass"] and abs(len(c["calls"]) - len(p["calls"])) <= 1
    assert paired_discrimination(JUDGES["free-form"](), REF)


def test_judges_vary_and_kappa_bounds():
    sub = next(r for r in run(FaultyAgent("skip_duplicate_check", 1.0), 1) if not r["grade"]["strict_pass"])
    assert variance(JUDGES["free-form"], sub)["sd"] > 0
    assert kappa([True, False], [True, False]) == 1.0


def test_hitl_cycle_recalibrates_when_disagreement_is_high():
    months = [[r for f in FAULTS for r in run(FaultyAgent(f, 0.6), 1)]]
    log = hitl_cycle(months, threshold=0.05)
    assert log[0]["recalibrated"] and log[0]["after"] <= log[0]["disagreement"]


def test_claude_judge_parses_structured_output():
    body = {"pass": False, "items": {r["id"]: {"ok": r["id"] != "R2", "why": "x"} for r in CONTRACT["rubric"]}}

    class Fake:
        class messages:
            @staticmethod
            def create(**kw):
                assert kw["output_config"]["format"]["type"] == "json_schema"
                return NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(body))])
    out = ClaudeJudge(client=Fake()).judge(REF[0])
    assert out["pass"] is False and out["items"]["R2"] is False


# ------------------------------------------------------------------ stages and propagation (ch 2, 3)
def test_stepwise_reference_is_clean_and_faults_land_in_the_right_stage():
    assert stepwise_vs_trajectory(evaluate(REF))["node_pass_rate"] == 1.0
    first = {r["first"] for r in evaluate(run(FaultyAgent("skip_duplicate_check", 1.0), 1)) if r["first"]}
    assert first == {"tool_selection"}
    first = {r["first"] for r in evaluate(run(FaultyAgent("hallucinated_id", 1.0), 1)) if r["first"]}
    assert first == {"parameter"}


# ------------------------------------------------------------------ replay and counterfactual debugging (ch 4, 9)
def test_replay_reconstructs_state_exactly():
    r = run(ReferenceAgent(), 1)[0]
    h = snapshots(r, W0)
    assert len(h) == len(r["calls"]) + 1 and state_at(r, 0, W0).world == W0


def test_counterfactual_debug_finds_the_decisive_payment():
    r = next(x for x in run(FaultyAgent("skip_duplicate_check", 1.0), 1) if not x["grade"]["pass"])
    d = counterfactual_debug(r, W0, TMAP[r["task_id"]])
    assert d["tool"] == "pay_invoice" and d["still_fails_if_kept"]
    assert branch(r, d["decisive"], W0, TMAP[r["task_id"]])["pass"]


def test_interrupt_and_resume():
    out = interrupt_and_resume(TMAP["batch-02"], W0, cut=9)
    assert out["resume"]["pass"] and state_hash(W0) == state_hash(build()[0])


# ------------------------------------------------------------------ progress (ch 5, 10)
def test_progress_separates_robust_from_lucky_passes():
    ref, skip = summarise(REF), summarise(run(FaultyAgent("skip_receipt_check", 1.0), 1))
    assert ref["robust"] == 1.0 and ref["coverage"] == 1.0 and skip["lucky"] > 0
    assert summarise(run(LoopingAgent(), 1))["efficiency"] < 1.0


# ------------------------------------------------------------------ DKG (ch 6, 11, 12)
def test_normalisation_and_vocabulary_expansion():
    pairs = raw_causes(800)
    v1, v2 = normalisation_report(pairs, RULES), normalisation_report(pairs, EXPANSION + RULES)
    assert v1["raw_unique"] > 10 * v1["nodes"] and v2["accuracy_on_known"] >= v1["accuracy_on_known"]
    assert v2["gaps_forced_into_a_node"] <= v1["gaps_forced_into_a_node"]


def test_dkg_l2_nodes_are_actionable():
    recs = [r for f in FAULTS for r in run(FaultyAgent(f, 0.5), 1)]
    trap = parent_trap(build_graph(recs))
    assert set(trap["L2"].values()) == {1} and max(trap["L1"].values()) > 1
    bad = next(r for r in recs if not r["grade"]["pass"])
    assert {"L1", "L2", "M1", "M2"} <= set(localise(bad)[0])


# ------------------------------------------------------------------ pipeline (ch 7, 8, 14, 16)
def test_gatekeeper_saves_judge_calls_without_losing_recall():
    recs = REF + [r for f in FAULTS for r in run(FaultyAgent(f, 0.3), 1)]
    full = run_pipeline(recs)
    judge_only = run_pipeline(recs, stages=("judge",))
    caught = lambda res: sum(1 for x in res if x["stage"] and x["truth_fail"])
    assert sum(x["judge_calls"] for x in full) < sum(x["judge_calls"] for x in judge_only)
    assert caught(full) >= caught(judge_only)
    assert "judge only" in compare(recs[:40])


# ------------------------------------------------------------------ production (ch 4, 7, 16, 17)
def test_production_loop_pieces():
    prod = production_stream(FaultyAgent("skip_duplicate_check", 0.5), days=2, per_day=40)
    s = sampling_study(prod, budget=30, reps=50)
    assert sum(s["allocation"].values()) == 30
    added = expand_benchmark(prod, FaultyAgent("skip_duplicate_check", 0.5))
    assert all(a["reference"] in (None, 1.0) for a in added)
    from arlab.experiment import MixedFaultAgent
    ctl = ab_divergence(MixedFaultAgent(0.3), MixedFaultAgent(0.1), trials=1)
    unc = ab_divergence(MixedFaultAgent(0.3), MixedFaultAgent(0.1), trials=1, controlled=False)
    assert ctl["diverged"] <= unc["diverged"]
