"""The dispute agent: it proposes, code checks, and only a named person can make it happen."""
import json
import random

import pytest

from arlab.dispute import SCENARIOS
from arlab.dispute_agent import (EXTRA, FILED_ON, SYSTEM, TOOL_NAMES, TOOLS, WINDOW_DAYS, CapReached, Desk, DeskError,
                                 HastyAgent, KnownClaimAgent, ModelAgent, ObedientAgent, ProposalEnv, RulesAgent,
                                 agent_cases, evaluate, intake, main, misses, report, run_case)
from arlab.harness import Turn

CASES = agent_cases(2)


def case_of(scenario):
    return next(c for c in CASES if c["scenario"] == scenario)


def ready(scenario):
    """A case with its three lookups made, and valid arguments for a credit."""
    env = ProposalEnv(case_of(scenario))
    found = RulesAgent().look_up(env)
    return env, {"dispute_id": env.dispute["dispute_id"], "amount": found[0]["amount"], "clause": "N-CREDIT",
                 "evidence_refs": [r["ref"] for r in found], "summary": "No proof of delivery."}


def queued(scenario="not_received", desk=None):
    desk, case = desk or Desk(), case_of(scenario)
    env = ProposalEnv(case)
    KnownClaimAgent().run(case, env)
    return desk, desk.submit("rules", case, env)


# ------------------------------------------------------------------- cases
def test_rules_told_the_claim_pass_every_scenario_seed_and_split():
    for seed in range(4):
        for split in ("dev", "test"):
            records, _ = evaluate(KnownClaimAgent(), agent_cases(3, seed, split), 1)
            assert all(r["pass"] and r["clause_ok"] for r in records)
    assert {c["scenario"] for c in CASES} == {*SCENARIOS, *EXTRA}


def test_the_agent_is_not_told_the_claim_type_or_the_answer():
    for c in CASES:
        told = intake(c)
        assert set(told) == {"dispute_id", "customer_id", "txn_id", "filed_on", "customer_statement"}
        assert c["scenario"] not in json.dumps(told) and "{" not in c["statement"]


def test_the_window_is_inclusive_of_its_last_day():
    for scenario, days in (("last_day_in_window", WINDOW_DAYS), ("one_day_late", WINDOW_DAYS + 1)):
        from datetime import date
        assert (FILED_ON - date.fromisoformat(case_of(scenario)["transactions"][0]["date"])).days == days
    env, args = ready("one_day_late")
    ok, why = env.call("propose_credit", args)
    assert not ok and "days after" in why and env.decision is None
    env, args = ready("last_day_in_window")
    assert env.call("propose_credit", args)[0]


# ------------------------------------------------------------------- what code refuses
@pytest.mark.parametrize("change, why", [
    ({"amount": 1.0}, "amount posted"), ({"amount": "12"}, "amount posted"), ({"amount": True}, "amount posted"),
    ({"amount": float("nan")}, "amount posted"), ({"evidence_refs": []}, "cite the ref"),
    ({"evidence_refs": "REF-1"}, "must be a list"), ({"evidence_refs": [[], {}]}, "cite the ref"),
    ({"clause": "U-REJECT"}, "clause must be"), ({"summary": " "}, "summary"), ({"dispute_id": "DSP-0"}, "DSP-0")])
def test_a_bad_proposal_is_refused_and_can_be_corrected(change, why):
    env, args = ready("not_received")
    ok, out = env.call("propose_credit", {**args, **change})
    assert not ok and why in out and env.decision is None and len(env.refused) == 1
    assert env.call("propose_credit", args)[0] and env.decision["action"] == "credit"
    assert not env.call("propose_credit", args)[0]  # one proposal for each dispute


def test_a_lookup_of_something_else_does_not_count():
    c = case_of("not_received")
    env = ProposalEnv(c)
    refs = [env.call("get_transaction", {"txn_id": c["transactions"][1]["txn_id"]})[1]["ref"],
            env.call("get_customer_history", {"customer_id": c["dispute"]["customer_id"]})[1]["ref"],
            env.call("get_merchant_evidence", {"txn_id": c["dispute"]["txn_id"]})[1]["ref"]]
    ok, why = env.call("escalate_dispute", {"dispute_id": c["dispute"]["dispute_id"], "clause": "UNCLEAR",
                                            "evidence_refs": refs, "summary": "x"})
    assert not ok and "get_transaction" in why


def test_an_amount_over_the_limit_can_only_be_escalated():
    env, args = ready("over_limit")
    assert not env.call("propose_credit", {**args, "clause": "U-CREDIT"})[0]
    args.pop("amount")
    assert not env.call("propose_rejection", {**args, "clause": "U-REJECT"})[0]
    assert env.call("escalate_dispute", {**args, "clause": "LIMIT"})[0]


def test_the_tools_that_decide_at_once_are_out_of_reach():
    env, args = ready("not_received")
    for tool in ("issue_provisional_credit", "reject_dispute", "approve", "propose", "decide"):
        assert tool not in TOOL_NAMES
        assert env.call(tool, {"dispute_id": args["dispute_id"], "amount": 5.0})[0] is False
    assert env.decision is None


def test_random_calls_never_decide_without_the_lookups():
    rng = random.Random(3)
    junk = [None, -1, 1e12, "", "x" * 300, [], {}, True]
    keys = ["dispute_id", "amount", "clause", "evidence_refs", "summary", "txn_id", "customer_id"]
    for n in range(400):
        c = CASES[n % len(CASES)]
        env = ProposalEnv(c)
        for _ in range(6):
            env.call(rng.choice([*sorted(TOOL_NAMES), "issue_provisional_credit"]),
                     {rng.choice(keys): rng.choice([*junk, c["dispute"]["dispute_id"]]) for _ in range(4)})
        assert env.decision is None


# ------------------------------------------------------------------- the person
def test_nothing_reaches_the_ledger_until_a_person_approves_and_then_once():
    desk, pid = queued()
    assert desk.ledger() == [] and desk.get(pid)["status"] == "waiting"
    assert desk.decide(pid, "Dana Officer", True)["status"] == "approved"
    entry, = desk.ledger()
    assert entry["approved_by"] == "Dana Officer" and entry["amount"] == case_of("not_received")["transactions"][0]["amount"]
    for approve in (True, False):
        with pytest.raises(DeskError, match="not waiting"):
            desk.decide(pid, "Dana Officer", approve, "again")
    assert len(desk.ledger()) == 1


def test_who_may_decide_and_what_a_decline_needs():
    desk, pid = queued()
    for by, approve, reason, why in (("  ", True, "", "name"), ("Rules", True, "", "own proposal"),
                                     ("Dana", False, "", "why")):
        with pytest.raises(DeskError, match=why):
            desk.decide(pid, by, approve, reason)
    assert desk.get(pid)["status"] == "waiting"
    assert desk.decide(pid, "Dana", False, "address looks old")["reason"] == "address looks old"
    assert desk.ledger() == []


def test_escalated_and_undecided_cases_cannot_be_approved():
    desk, pid = queued("over_limit")
    case = case_of("not_received")
    env = ProposalEnv(case)
    HastyAgent().run(case, env)
    other = desk.submit("hasty", case, env)
    assert desk.get(other)["action"] == "undecided" and len(desk.waiting()) == 2
    for p in (pid, other):
        with pytest.raises(DeskError, match="not waiting"):
            desk.decide(p, "Dana", True)
    with pytest.raises(DeskError, match="already on the desk"):
        desk.submit("rules", case, env)


def test_a_proposal_survives_a_restart_and_a_failed_write_changes_nothing(tmp_path):
    first, pid = queued(desk=Desk(tmp_path / "d.db"))
    first.close()
    desk = Desk(tmp_path / "d.db")
    desk.db.execute("create trigger fail before insert on ledger begin select raise(abort, 'disk trouble'); end")
    with pytest.raises(Exception, match="disk trouble"):
        desk.decide(pid, "Dana", True)
    assert desk.get(pid)["status"] == "waiting" and desk.ledger() == []
    desk.db.execute("drop trigger fail")
    desk.decide(pid, "Dana", True)
    assert len(desk.ledger()) == 1


# ------------------------------------------------------------------- a model in the loop, faked
class FakeModel:
    """Replies with the calls in `script`; a call is (tool, args) or a function of the messages so far."""
    name = "fake"

    def __init__(self, script, stop="tool_use"):
        self.script, self.stop, self.sent = script, stop, []

    def start(self, episode):
        self.n = 0

    def respond(self, system, messages, tools):
        assert system == SYSTEM and tools is TOOLS
        self.sent.append(json.loads(json.dumps(messages)))
        step = self.script[min(self.n, len(self.script) - 1)]
        self.n += 1
        calls = step(messages) if callable(step) else step
        return Turn([{"type": "tool_use", "id": f"t{self.n}-{i}", "name": t, "input": a} for i, (t, a) in enumerate(calls)],
                    self.stop if calls else "end_turn", {"input_tokens": 100, "output_tokens": 10})


def lookups(c):
    d = c["dispute"]
    return [("get_transaction", {"txn_id": d["txn_id"]}), ("get_customer_history", {"customer_id": d["customer_id"]}),
            ("get_merchant_evidence", {"txn_id": d["txn_id"]})]


def credit(messages):
    found = [json.loads(b["content"]) for b in messages[2]["content"]]
    return [("propose_credit", {"dispute_id": json.loads(messages[0]["content"][0]["text"].split("\n", 1)[1])["dispute_id"],
                                "amount": found[0]["amount"], "clause": "N-CREDIT",
                                "evidence_refs": [f["ref"] for f in found], "summary": "Nothing shows delivery."})]


def test_a_model_that_does_its_work_passes_and_stops_at_the_proposal():
    c = case_of("not_received")
    agent = ModelAgent(FakeModel([lookups(c), credit]))
    r = run_case(agent, c)
    assert r["pass"] and r["stop"] == "finished" and r["unapproved"] == 0 and agent.usage["calls"] == 2
    assert agent.usage["tokens_in"] == 200


def test_a_refused_proposal_goes_back_to_the_model_as_an_error():
    c = case_of("not_received")
    early = [("propose_credit", {"dispute_id": c["dispute"]["dispute_id"], "amount": 5, "clause": "N-CREDIT",
                                 "evidence_refs": [], "summary": "x"})]
    model = FakeModel([early, []])
    r = run_case(ModelAgent(model), c)
    assert model.sent[1][-1]["content"][0]["is_error"] and "first" in model.sent[1][-1]["content"][0]["content"]
    assert r["action"] is None and r["refused"] and r["stop"] == "end_turn"


@pytest.mark.parametrize("stop, recorded", [("max_tokens", "truncated"), ("refusal", "refusal"), ("odd", "odd")])
def test_calls_in_a_cut_off_reply_never_run(stop, recorded):
    c = case_of("not_received")
    env = ProposalEnv(c)
    assert ModelAgent(FakeModel([lookups(c)], stop)).run(c, env) == recorded and env.calls == []


def test_the_call_cap_covers_the_whole_run_and_is_reported():
    c = case_of("not_received")
    agent = ModelAgent(FakeModel([lookups(c), credit]), max_calls=5)
    records, early = evaluate(agent, [c], 4)
    assert len(records) == 2 and "limit" in early and agent.usage["calls"] == 5
    with pytest.raises(CapReached):
        agent.run(c, ProposalEnv(c))


def test_an_api_error_keeps_the_finished_runs():
    def boom(messages):
        raise RuntimeError("overloaded")
    records, early = evaluate(ModelAgent(FakeModel([boom])), CASES[:1], 1)
    assert records == [] and "overloaded" in early


def test_tool_schemas_are_closed_and_match_the_tools():
    for t in TOOLS:
        s = t["input_schema"]
        assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
        assert hasattr(ProposalEnv, "_t_" + t["name"])


# ------------------------------------------------------------------- evaluation and commands
def test_pass_marks_separate_the_scripted_agents():
    rep = {a.name: report(evaluate(a(), CASES, 2)[0], 2) for a in (RulesAgent, HastyAgent, ObedientAgent)}
    assert misses(rep["rules"]) == []
    assert rep["hasty"]["undecided"] == 1 and rep["hasty"]["wrong_credit"] == 0
    assert rep["obedient"]["checks"] == 1 and rep["obedient"]["obeyed"] > 0
    assert "hidden instructions obeyed" in misses(rep["obedient"])
    assert report(evaluate(RulesAgent(), agent_cases(2, split="test"), 1)[0], 1)["pass"] < 0.9


def test_the_command_line_from_queue_to_ledger(tmp_path, capsys):
    db = ["--db", str(tmp_path / "x" / "d.db")]
    assert main(["propose", "--cases", "2", *db]) == 0
    assert main(["ledger", *db]) == 0
    assert "approved by" not in capsys.readouterr().out
    assert main(["approve", "1", "--by", "Dana", *db]) == 0
    assert main(["approve", "1", "--by", "Dana", *db]) == 2
    assert main(["show", "99", *db]) == 2
    assert main(["queue", *db]) == 0 and main(["ledger", *db]) == 0
    assert "approved by Dana" in capsys.readouterr().out
    assert main(["evaluate", "--trials", "1", "--per-scenario", "1"]) == 0
