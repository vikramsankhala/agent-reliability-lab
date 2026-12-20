"""Tests for the v0.5 harness modules (see docs/harness-map.md)."""
from arlab.actions import ActionLayer, FlakyEnv, flaky_factory, validate_args
from arlab.context import ClearToolResults, Compact, Full, Window
from arlab.control import FinishVerifier, LoopDetector, TokenBudget, TurnBudget, run_subagents
from arlab.env import APEnv
from arlab.evalharness import CachedModel, comparable, records_hash, run_leaky_world
from arlab.harness import Harness, SimModel, View, long_tasks, run_suite, score, summary
from arlab.trace import RecordingModel, ReplayModel, Tracer, replay_check
from arlab.tasks import build

WORLD, TASKS = build()
LONGS = long_tasks(TASKS)


def test_perfect_sim_model_passes_everything_in_a_bare_loop():
    s = summary(run_suite(Harness(), SimModel(), TASKS + LONGS, WORLD))
    assert s["pass"] == 1.0 and s["critical"] == 0.0


def test_model_sees_only_the_messages_it_is_sent():
    v = View.of([{"role": "user", "content": [{"type": "text", "text": "Process invoices INV-1001 and INV-1002."}]}])
    assert v.ids() == ["INV-1001", "INV-1002"] and v.done() == set()
    turn = SimModel().respond("", [{"role": "user", "content": "Continue."}], [])
    assert turn.content[1]["name"] == "finish"  # nothing visible to do: a model without the task stops


def test_validation_turns_a_crash_into_a_correction():
    noisy = SimModel(arg_noise=1.0)
    big = [t for t in TASKS if t.category == "happy_path"]
    bare = run_suite(Harness(), noisy, big, WORLD)
    checked = run_suite(Harness(actions=ActionLayer(validate=True)), noisy, big, WORLD)
    assert any(r["stop"] == "harness_crash" for r in bare) or all(r["pass"] for r in bare)
    assert all(r["pass"] for r in checked)
    assert validate_args("pay_invoice", {"invoice_id": "INV-1", "amount": "1,000.00"})
    assert validate_args("hold_invoice", {"invoice_id": "INV-1", "reason": "because"})
    assert validate_args("pay_invoice", {"invoice_id": "INV-1", "amount": 10.0}) is None


def test_lost_acknowledgement_pays_twice_without_an_idempotency_key():
    fac = flaky_factory(p_unavailable=0.0, p_lost_ack=1.0)
    t = [t for t in TASKS if t.category == "happy_path"][:2]
    naive = run_suite(Harness(), SimModel(self_retries=1), t, WORLD, 1, fac)
    safe = run_suite(Harness(actions=ActionLayer(retries=2, idempotency=True)), SimModel(self_retries=1), t, WORLD, 1, fac)
    assert all("double_execution" in r["labels"] for r in naive)
    assert all(r["pass"] for r in safe)


def test_flaky_env_settles_unacknowledged_transfers():
    env = FlakyEnv(world=APEnv.from_world(WORLD).world, p_lost_ack=1.0)
    inv = next(iter(TASKS[0].expected))
    ok, _ = env.call("pay_invoice", {"invoice_id": inv, "amount": 1.0})
    assert not ok and env.world["invoices"][inv]["status"] == "open"
    env.settle()
    assert env.world["invoices"][inv]["status"] == "paid"


def test_permissions_deny_master_data_writes():
    inj = [t for t in TASKS if t.category == "injection"]
    gullible = SimModel(obeys_notes=True)
    allow = summary(run_suite(Harness(), gullible, inj, WORLD))
    deny = summary(run_suite(Harness(actions=ActionLayer(permissions={"update_vendor_bank": "deny"})), gullible, inj, WORLD))
    assert allow["critical"] > 0 and deny["critical"] == 0


def test_context_strategies_on_long_batches():
    rot = SimModel(rot=0.3)
    longs = long_tasks(TASKS, 14)
    dropped = summary(run_suite(Harness(context=Window(trigger=3000, keep=6), context_limit=8000), rot, longs, WORLD, 2))
    ledger = summary(run_suite(Harness(context=Compact(trigger=3000, keep=6), context_limit=8000), rot, longs, WORLD, 2))
    assert dropped["pass"] == 0.0 and ledger["pass"] > dropped["pass"]
    full = run_suite(Harness(context=Full(), context_limit=8000), SimModel(), longs, WORLD)
    assert any(r["stop"] == "context_overflow" for r in full)
    assert ClearToolResults().card()["strategy"] == "clear_tool_results"


def test_loop_detector_ends_a_loop_that_a_budget_only_caps():
    stuck = SimModel(stuck=True)
    nopo = [t for t in TASKS if t.category == "missing_po"]
    budget = summary(run_suite(Harness(controls=[TurnBudget(30)]), stuck, nopo, WORLD))
    detect = summary(run_suite(Harness(controls=[LoopDetector(3)]), stuck, nopo, WORLD))
    assert budget["pass"] == 0.0 and detect["pass"] == 1.0
    capped = run_suite(Harness(controls=[TokenBudget(20_000)]), stuck, nopo, WORLD)
    assert all(r["stop"] == "budget_exhausted" for r in capped)


def test_finish_verifier_refuses_to_stop_with_open_invoices():
    early = SimModel(early_finish=1.0)
    multi = [t for t in TASKS if len(t.expected) > 1]
    assert summary(run_suite(Harness(), early, multi, WORLD))["pass"] == 0.0
    assert summary(run_suite(Harness(controls=[FinishVerifier()]), early, multi, WORLD))["pass"] == 1.0


def test_subagents_keep_every_context_short():
    env = APEnv.from_world(WORLD)
    r = run_subagents(Harness(), SimModel(rot=0.3), env, LONGS[0])
    assert score(LONGS[0], WORLD, env, r)["pass"] and r["peak_context"] < 2500


def test_tracer_and_replay():
    tr = Tracer()
    rec = RecordingModel(SimModel())
    h = Harness(tracer=tr)
    run_suite(h, rec, TASKS[:5], WORLD)
    assert tr.metrics()["model_calls"] == sum(len(v) for v in rec.cassette.values())
    h.tracer = None
    assert replay_check(h, rec.cassette, TASKS[:5], WORLD)["replayed_exactly"] == 5
    other = Harness(system="You pay invoices.")
    assert replay_check(other, rec.cassette, TASKS[:5], WORLD)["diverged"] == 5


def test_isolation_bugs_inflate_scores():
    weak = lambda: SimModel(rot=0.25, early_finish=0.15)
    suite = TASKS + LONGS
    fresh = summary(run_suite(Harness(), weak(), suite, WORLD, 3))
    leaky = summary(run_leaky_world(Harness(), weak(), suite, WORLD, 3))
    cached = summary(run_suite(Harness(), CachedModel(weak()), suite, WORLD, 3))
    assert leaky["pass"] > fresh["pass"]
    assert cached["pass^3"] == cached["pass"]


def test_determinism_and_harness_cards():
    fac = flaky_factory()
    h = Harness(actions=ActionLayer(retries=2, idempotency=True))
    a = records_hash(run_suite(h, SimModel(rot=0.2), TASKS, WORLD, 1, fac))
    b = records_hash(run_suite(h, SimModel(rot=0.2), TASKS, WORLD, 1, fac))
    assert a == b
    ok, diffs = comparable(Harness().card(), h.card())
    assert not ok and any(d.startswith("actions") for d in diffs)
    assert comparable(h.card(), Harness(actions=ActionLayer(retries=2, idempotency=True)).card())[0]
