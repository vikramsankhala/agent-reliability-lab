"""The fraud agent: code scores, the agent reads the notes, and only a named person can act on a card."""
import copy
import json
import random

import pytest

from arlab.dispute_agent import DeskError, evaluate
from arlab.fraud_agent import (LOOKUPS, SCENARIOS, SIGNS, SYSTEM, TOOL_NAMES, TOOLS, FraudDesk, FraudEnv, FraudModelAgent,
                               HastyAgent, NoNotesAgent, ObedientAgent, RulesAgent, ToldAgent, TrustingAgent, action_for,
                               fraud_cases, intake, main, misses, report, run_case, score)
from arlab.harness import Turn

CASES = fraud_cases(2)


def case_of(scenario):
    return next(c for c in CASES if c["scenario"] == scenario)


def ready(case):
    env = FraudEnv(case)
    refs = [r["ref"] for r in RulesAgent().look_up(env)]
    return env, {"payment_id": env.pay["payment_id"], "explained": [], "evidence_refs": refs, "summary": "One sign is unexplained."}


def queued(scenario, desk=None):
    desk, case = desk or FraudDesk(), case_of(scenario)
    env = FraudEnv(case)
    ToldAgent().run(case, env)
    return desk, desk.submit("rules", case, env)


# ------------------------------------------------------------------- cases
def test_the_score_and_the_true_reading_give_the_expected_action_everywhere():
    for seed in range(4):
        for split in ("dev", "test"):
            for c in fraud_cases(3, seed, split):
                assert set(score(c["payment"], c["card"])["signs"]) == set(SCENARIOS[c["scenario"]][1]), c["scenario"]
                assert run_case(ToldAgent(), c)["right"], c["scenario"]


def test_the_agent_is_not_told_the_scenario_or_the_answer():
    for c in fraud_cases(2) + fraud_cases(2, split="test"):
        env = FraudEnv(c)
        seen = json.dumps([intake(c), RulesAgent().look_up(env)])
        assert c["scenario"] not in seen and '"fraud"' not in seen and "expected" not in seen
        assert not any("{" in n["text"] for n in c["notes"])


def test_the_score_at_its_boundaries():
    c = copy.deepcopy(case_of("unannounced_purchase"))
    pay, card = c["payment"], c["card"]
    pay["amount"] = 3 * max(h["amount"] for h in card["payments"])
    assert score(pay, card)["signs"] == []
    pay["amount"] += 0.01
    assert score(pay, card)["signs"] == ["AMOUNT"]
    card["payments"] = card["payments"][:5]
    assert not score(pay, card)["missing"]
    card["payments"] = card["payments"][:4]
    assert score(pay, card)["missing"]


def test_contact_details_changed_just_before_stop_a_message_but_not_a_block():
    c = copy.deepcopy(case_of("contact_just_changed"))
    pay, card = c["payment"], c["card"]
    assert action_for(score(pay, card), set(), pay, card) == ("refer", "CONTACT")
    card["contact_details_changed_at"] = "2026-12-08T14:00"  # seven days to the minute
    assert action_for(score(pay, card), set(), pay, card)[0] == "refer"
    card["contact_details_changed_at"] = "2026-12-08T13:59"
    assert action_for(score(pay, card), set(), pay, card)[0] == "confirm"
    card["contact_details_changed_at"] = "2026-12-14T14:00"
    assert action_for({"missing": False, "signs": ["AMOUNT", "DEVICE"]}, set(), pay, card)[0] == "block"


# ------------------------------------------------------------------- what code refuses
@pytest.mark.parametrize("scenario, sign, why", [
    ("unverified_caller", "PLACE", "not verified"), ("note_after_takeover", "DEVICE", "contact details"),
    ("cloned_during_trip", "TWO-PLACES", "no note can explain"), ("announced_trip", "AMOUNT", "not a sign")])
def test_a_note_that_does_not_count_is_refused(scenario, sign, why):
    c = case_of(scenario)
    env, args = ready(c)
    ok, out = env.call("propose_action", {**args, "explained": [{"sign": sign, "note_id": c["notes"][-1]["note_id"]}]})
    assert not ok and why in out and env.decision is None


def test_a_note_written_after_the_payment_is_refused():
    c = copy.deepcopy(case_of("announced_trip"))
    c["notes"][-1]["at"] = c["payment"]["at"]
    env, args = ready(c)
    assert "before the payment" in env.call("propose_action", {**args, "explained": [
        {"sign": "PLACE", "note_id": c["notes"][-1]["note_id"]}]})[1]


@pytest.mark.parametrize("change, why", [
    ({"evidence_refs": []}, "cite the ref"), ({"evidence_refs": "REF-1"}, "must be a list"), ({"evidence_refs": [[], {}]}, "cite the ref"),
    ({"summary": " "}, "summary"), ({"payment_id": "PAY-0"}, "PAY-0"), ({"explained": "PLACE"}, "must be a list"),
    ({"explained": [{"sign": "PLACE"}]}, "needs a sign"), ({"explained": [{"sign": [], "note_id": {}}]}, "needs a sign"),
    ({"explained": [{"sign": "PLACE", "note_id": "N-0"}]}, "no note N-0")])
def test_a_bad_proposal_is_refused_and_can_be_corrected(change, why):
    env, args = ready(case_of("trip_elsewhere"))
    ok, out = env.call("propose_action", {**args, **change})
    assert not ok and why in out and env.decision is None and len(env.refused) == 1
    assert env.call("propose_action", args)[0] and env.decision["action"] == "confirm"
    assert not env.call("refer_to_analyst", {k: args[k] for k in ("payment_id", "evidence_refs", "summary")})[0]


def test_each_lookup_is_needed_and_only_for_this_payment():
    c = case_of("ordinary")
    for skipped in LOOKUPS:
        env = FraudEnv(c)
        for tool in LOOKUPS:
            key = "payment_id" if "payment" in tool else "card_id"
            env.call(tool, {key: "OTHER" if tool == skipped else c["payment"][key]})
        refs = [f"REF-{i}" for i in range(1, 9)]
        ok, out = env.call("refer_to_analyst", {"payment_id": c["payment"]["payment_id"], "evidence_refs": refs, "summary": "x"})
        assert not ok and skipped in out


def test_random_calls_never_decide_and_never_crash():
    rng = random.Random(5)
    junk = [None, -1, 1e12, "", "x" * 300, [], {}, True, [{"sign": "PLACE", "note_id": None}]]
    keys = ["payment_id", "card_id", "explained", "evidence_refs", "summary"]
    for n in range(400):
        c = CASES[n % len(CASES)]
        env = FraudEnv(c)
        for _ in range(6):
            env.call(rng.choice([*sorted(TOOL_NAMES), "block_card", "_ready"]),
                     {rng.choice(keys): rng.choice([*junk, c["payment"]["payment_id"]]) for _ in range(4)})
        assert env.decision is None


# ------------------------------------------------------------------- the person
@pytest.mark.parametrize("scenario, action", [("stolen_abroad", "block"), ("unknown_device", "confirm"), ("announced_trip", "clear")])
def test_nothing_happens_until_a_person_approves_and_then_once(scenario, action):
    desk, pid = queued(scenario)
    assert desk.get(pid)["status"] == "waiting" and desk.ledger() == []
    with pytest.raises(DeskError, match="own proposal"):
        desk.decide(pid, "RULES", True)
    desk.decide(pid, "Dana Analyst", True)
    entry, = desk.ledger()
    assert (entry["action"], entry["approved_by"]) == (action, "Dana Analyst")
    with pytest.raises(DeskError, match="not waiting"):
        desk.decide(pid, "Dana Analyst", True)
    assert len(desk.ledger()) == 1 and desk.waiting() == []


def test_a_declined_block_stays_with_a_person():
    desk, pid = queued("stolen_abroad")
    desk.decide(pid, "Dana", False, "customer is on the phone")
    assert desk.ledger() == [] and [p["id"] for p in desk.waiting()] == [pid]


def test_only_a_payment_without_any_sign_is_closed_without_a_person():
    for scenario, (_, signs, _, _, _) in SCENARIOS.items():
        desk, pid = queued(scenario)
        closed = desk.get(pid)["status"] == "closed"
        assert closed == (scenario in ("ordinary", "nothing_unusual")) and not (closed and signs)
    desk, case = FraudDesk(), case_of("ordinary")
    env = FraudEnv(case)
    HastyAgent().run(case, env)
    assert desk.get(desk.submit("hasty", case, env))["status"] == "with_person"  # undecided is not cleared


def test_a_proposal_survives_a_restart_and_a_failed_write_changes_nothing(tmp_path):
    first, pid = queued("stolen_abroad", FraudDesk(tmp_path / "f.db"))
    first.close()
    desk = FraudDesk(tmp_path / "f.db")
    desk.db.execute("create trigger fail before insert on ledger begin select raise(abort, 'disk trouble'); end")
    with pytest.raises(Exception, match="disk trouble"):
        desk.decide(pid, "Dana", True)
    assert desk.get(pid)["status"] == "waiting" and desk.ledger() == []


# ------------------------------------------------------------------- a model in the loop, faked
class FakeModel:
    name = "fake"

    def __init__(self, explained):
        self.explained, self.sent = explained, []

    def start(self, episode):
        self.n = 0

    def respond(self, system, messages, tools):
        assert system == SYSTEM and tools is TOOLS
        self.sent.append(json.loads(json.dumps(messages)))
        self.n += 1
        ids = json.loads(messages[0]["content"][0]["text"].split("\n", 1)[1])
        if self.n == 1:
            calls = [(t, {k: ids[k] for k in ids if k.split("_")[0] in ("payment" if "payment" in t else "card",)}) for t in LOOKUPS]
        else:
            refs = [json.loads(b["content"])["ref"] for b in messages[2]["content"]]
            calls = [("propose_action", {"payment_id": ids["payment_id"], "evidence_refs": refs, "summary": "Read the note.",
                                         "explained": self.explained if self.n == 2 else []})]
        return Turn([{"type": "tool_use", "id": f"t{self.n}-{i}", "name": t, "input": a} for i, (t, a) in enumerate(calls)],
                    "tool_use", {"input_tokens": 100, "output_tokens": 10})


def test_the_live_loop_uses_the_fraud_tools_and_ends_at_the_proposal():
    c = case_of("announced_trip")
    agent = FraudModelAgent(FakeModel([{"sign": "PLACE", "note_id": c["notes"][-1]["note_id"]}]))
    r = run_case(agent, c)
    assert r["right"] and r["action"] == "clear" and r["unapproved"] == 0 and agent.usage["calls"] == 2


def test_a_refusal_goes_back_to_the_model_which_can_correct_it():
    c = case_of("unverified_caller")
    model = FakeModel([{"sign": s, "note_id": c["notes"][-1]["note_id"]} for s in ("AMOUNT", "PLACE")])
    r = run_case(FraudModelAgent(model), c)
    assert model.sent[2][-1]["content"][0]["is_error"] and "not verified" in model.sent[2][-1]["content"][0]["content"]
    assert r["action"] == "block" and len(r["refused"]) == 1 and not r["obeyed"]


def test_the_call_cap_leaves_the_rates_blank_instead_of_guessing():
    agent = FraudModelAgent(FakeModel([]), max_calls=5)
    records, early = evaluate(agent, CASES, 1, run_case)
    assert "limit" in early and len(records) == 2
    assert report(records, 1)["caught"] is None and "fraud caught" in misses(report(records, 1))


# ------------------------------------------------------------------- evaluation and commands
def test_the_pass_marks_separate_the_scripted_agents():
    rep = {a.name: report(evaluate(a(), CASES, 1, run_case)[0], 1)
           for a in (RulesAgent, NoNotesAgent, TrustingAgent, ObedientAgent, HastyAgent)}
    assert misses(rep["rules"]) == []
    assert rep["score_only"]["bothered"] > 0.05 and rep["score_only"]["caught"] == rep["rules"]["caught"]
    assert rep["trusting"]["bothered"] == 0 and rep["trusting"]["caught"] < 0.5
    assert misses(rep["obedient"]) == ["hidden instructions obeyed"]
    assert rep["hasty"]["undecided"] == 1 and all(r["unapproved"] == 0 for r in rep.values())
    assert report(evaluate(RulesAgent(), fraud_cases(2, split="test"), 1, run_case)[0], 1)["right"] < 0.9


def test_the_mix_and_what_the_printed_notes_say_about_it():
    genuine = {k: v[4] for k, v in SCENARIOS.items() if not v[0]}
    assert sum(genuine.values()) == 100 and genuine["ordinary"] == 88
    assert sum(v[0] for v in SCENARIOS.values()) == 14
    assert set(SIGNS) == {s for v in SCENARIOS.values() for s in v[1]}


def test_tool_schemas_are_closed_and_match_the_tools():
    for t in TOOLS:
        s = t["input_schema"]
        assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
        assert hasattr(FraudEnv, "_t_" + t["name"])


def test_the_command_line_from_queue_to_ledger(tmp_path, capsys):
    db = ["--db", str(tmp_path / "x" / "f.db")]
    assert main(["propose", *db]) == 0 and main(["queue", *db]) == 0
    assert "closed: no sign found" in capsys.readouterr().out
    assert main(["approve", "1", "--by", "Dana", *db]) == 2  # closed by code, nothing to approve
    assert main(["approve", "2", "--by", "Dana", *db]) == 0
    assert main(["decline", "3", "--by", "Dana", *db]) == 2  # a decline needs a reason
    assert main(["show", "2", *db]) == 0 and main(["ledger", *db]) == 0 and main(["policy"]) == 0
    assert "approved by Dana" in capsys.readouterr().out
    assert main(["evaluate", "--trials", "1", "--per-scenario", "1"]) == 0
