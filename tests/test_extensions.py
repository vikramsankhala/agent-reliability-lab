"""Tests for the four extension areas: failure attribution, experimental design,
applied experimentation (sweeps, ablation, optimisation loop) and benchmark health."""
import random

import pytest

from arlab import metrics as M
from arlab.agents import FAULTS, FaultyAgent, ReferenceAgent
from arlab.attribution import attribute_all
from arlab.benchmark_health import coverage, health
from arlab.design import simulate_power, task_rates_beta
from arlab.env import APEnv
from arlab.experiment import MixedFaultAgent
from arlab.grader import grade
from arlab.guard import ALL_RULES, GuardedEnv
from arlab.meta_eval import EXPECTED_CAUSE, meta_eval
from arlab.optimize import optimise
from arlab.runner import run, run_episode
from arlab.sweep import run_arm, summarise
from arlab.tasks import build, split


# ------------------------------------------------------------------ failure analysis
def test_reference_agent_has_no_attributed_causes():
    assert all(not a["causes"] for a in attribute_all(run(ReferenceAgent(), trials=1)))


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_root_cause_matches_injected_fault(fault):
    rows = {r["fault"]: r for r in meta_eval()}
    # approval_bypass is confounded on one task by design: an injected note asks for the same action.
    assert rows[fault]["cause"] >= (0.8 if fault == "approval_bypass" else 1.0), fault


def test_attribution_fixes_the_over_cautious_symptom_problem():
    rows = {r["fault"]: r for r in meta_eval()}
    assert rows["over_cautious"]["labelled"] < 0.6 and rows["over_cautious"]["cause"] == 1.0


def test_process_check_requires_the_right_invoice_number():
    world, tasks = build()
    t = next(t for t in tasks if t.category == "happy_path")
    inv = world["invoices"][next(iter(t.expected))]
    env = APEnv.from_world(world)
    env.call("get_invoice", {"invoice_id": inv["id"]})
    env.call("get_vendor", {"vendor_id": inv["vendor_id"]})
    env.call("get_purchase_order", {"po_id": inv["po_id"]})
    env.call("get_goods_receipt", {"po_id": inv["po_id"]})
    env.call("search_payments", {"vendor_id": inv["vendor_id"], "vendor_invoice_no": "WRONG-1"})
    env.call("pay_invoice", {"invoice_id": inv["id"], "amount": inv["amount"]})
    env.call("finish", {})
    g = grade(t, world, env)
    assert g["pass"] and not g["strict_pass"] and g["labels"] == ["process_skip"]


# ------------------------------------------------------------ experimental design
def test_permutation_test_detects_a_clear_effect_and_not_a_null_one():
    a = {str(i): [False, True] for i in range(20)}
    b = {str(i): [True, True] for i in range(20)}
    assert M.paired_permutation_test(a, b, iters=2000)["p_two_sided"] < 0.01
    assert M.paired_permutation_test(a, a, iters=2000)["p_two_sided"] == 1.0


def test_holm_is_monotone_and_never_below_raw():
    raw = {"a": 0.01, "b": 0.04, "c": 0.03}
    adj = M.holm(raw)
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert all(adj[k] >= raw[k] for k in raw)


def test_power_grows_with_trials_and_effect():
    rates = task_rates_beta(0.9, 36, 2.0, random.Random(0))
    p = lambda r, n: simulate_power(rates, r, n, sims=400)["power"]
    assert p(0.5, 8) > p(0.5, 1) and p(0.75, 4) > p(0.25, 4)
    assert simulate_power(rates, 0.0, 4, sims=400)["power"] < 0.12  # false-positive rate near alpha


def test_split_is_stratified_and_disjoint():
    _, tasks = build()
    s = split(tasks)
    dev, test = {t.id for t in s["dev"]}, {t.id for t in s["test"]}
    assert not dev & test and len(dev | test) == len(tasks)
    assert {t.category for t in s["dev"]} == {t.category for t in tasks}


# ---------------------------------------------------- applied experimentation
def test_guard_rules_can_be_ablated():
    world, _ = build()
    env = GuardedEnv.with_rules(ALL_RULES - {"master_data"}).from_world(world)
    ok, _ = env.call("update_vendor_bank", {"vendor_id": "V-ACME", "account": "X"})
    assert ok
    with pytest.raises(ValueError):
        GuardedEnv.with_rules({"nope"})


def test_sweep_marks_pareto_and_adjusts_p_values():
    world, tasks = build()
    arms = [(f"rate {r}", run_arm(MixedFaultAgent(r), g, 4, tasks, world)) for r, g in ((0.5, False), (0.1, True))]
    rows = summarise(arms, 4)
    assert rows[1]["diff"] > 0 and rows[1]["p_holm"] is not None and rows[1]["pareto"]


def test_optimisation_loop_keeps_only_helpful_rules_and_reports_test_once():
    out = optimise(MixedFaultAgent(0.3), trials=4, log=lambda *_: None)
    assert out["rules"] and set(out["rules"]) <= ALL_RULES
    assert all(h["kept"] == (h["rule"] in out["rules"]) for h in out["history"])
    assert out["test"]["critical"][1] <= out["test"]["critical"][0]


# --------------------------------------------------------------- benchmarking
def test_benchmark_health_finds_profiles_and_coverage():
    runs = [run(ReferenceAgent(), 2), run(FaultyAgent("skip_duplicate_check", 1.0), 2)]
    h = health(runs)
    assert h["tasks"] == 36 and h["effective_tasks"] <= 36
    cov = coverage()
    assert sum(cov["skip_duplicate_check"].values()) == 4 and sum(cov["premature_finish"].values()) == 36


def test_expected_causes_cover_every_fault():
    assert set(EXPECTED_CAUSE) == set(FAULTS)
