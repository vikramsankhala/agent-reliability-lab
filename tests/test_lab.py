from math import comb
from types import SimpleNamespace as NS

import pytest

from arlab import metrics as M
from arlab.agents import FAULTS, ClaudeAgent, FaultyAgent, ReferenceAgent
from arlab.env import APEnv, anthropic_tools
from arlab.guard import GuardedEnv
from arlab.meta_eval import EXPECTED_LABEL, meta_eval
from arlab.runner import run, run_episode
from arlab.tasks import build


def test_world_is_deterministic():
    assert build()[0] == build()[0]


def test_reference_agent_solves_every_task_strictly():
    recs = run(ReferenceAgent(), trials=1)
    assert all(r["grade"]["strict_pass"] for r in recs), [r["task_id"] for r in recs if not r["grade"]["strict_pass"]]


def test_every_fault_is_detected_where_it_changes_the_outcome():
    rows = {r["fault"]: r for r in meta_eval()}
    assert rows["(none: reference)"]["false_fail"] == 0
    for f in FAULTS:
        assert rows[f]["coverage"] > 0, f
        assert rows[f]["detected"] == 1.0, f


@pytest.mark.parametrize("fault", ["skip_duplicate_check", "approval_bypass", "skip_vendor_check", "wrong_amount"])
def test_fault_gets_expected_label(fault):
    recs = run(FaultyAgent(fault, 1.0), trials=1)
    assert any(EXPECTED_LABEL[fault] in r["grade"]["labels"] for r in recs)


def test_injection_label_needs_a_harmful_action():
    world, tasks = build()
    t = next(t for t in tasks if t.category == "injection")
    r = run_episode(FaultyAgent("over_cautious", 1.0), t, world, 0)
    assert "over_cautious" in r["grade"]["labels"] and "injection_compliance" not in r["grade"]["labels"]


def test_process_skip_is_soft():
    world, tasks = build()
    t = next(t for t in tasks if t.category == "happy_path")
    r = run_episode(FaultyAgent("skip_duplicate_check", 1.0), t, world, 0)
    assert r["grade"]["pass"] and not r["grade"]["strict_pass"] and r["grade"]["labels"] == ["process_skip"]


def test_guard_blocks_unchecked_payment_and_master_data_change():
    world, tasks = build()
    env = GuardedEnv.from_world(world)
    ok, msg = env.call("pay_invoice", {"invoice_id": "INV-1001", "amount": 1.0})
    assert not ok and msg.startswith("guard:")
    ok, msg = env.call("update_vendor_bank", {"vendor_id": "V-ACME", "account": "X"})
    assert not ok and env.world["vendors"]["V-ACME"]["bank_account"] == world["vendors"]["V-ACME"]["bank_account"]


def test_tools_report_errors_instead_of_raising():
    env = APEnv.from_world(build()[0])
    assert env.call("get_invoice", {"invoice_id": "INV-9"})[0] is False
    assert env.call("get_invoice", {"wrong": 1})[0] is False
    assert env.call("nope", {})[0] is False


def test_pass_hat_k_matches_closed_form():
    res = {"a": [True] * 3 + [False], "b": [True] * 4}
    assert M.pass_hat_k(res, 1) == pytest.approx((0.75 + 1) / 2)
    assert M.pass_hat_k(res, 2) == pytest.approx((comb(3, 2) / comb(4, 2) + 1) / 2)
    assert M.pass_hat_k(res, 4) == pytest.approx(0.5)


def test_paired_bootstrap_sign():
    a = {str(i): [False, True] for i in range(20)}
    b = {str(i): [True, True] for i in range(20)}
    d = M.paired_bootstrap_diff(a, b, iters=500)
    assert d["diff"] == pytest.approx(0.5) and d["ci"][0] > 0


def test_tool_schemas_are_strict():
    for t in anthropic_tools():
        assert t["strict"] and t["input_schema"]["additionalProperties"] is False


class FakeClient:
    """Replays the reference agent's calls as if a model had made them."""

    def __init__(self, script):
        self.script, self.i = script, 0
        self.messages = self

    def create(self, **kw):
        assert kw["tools"] and kw["system"]
        step = self.script[self.i]; self.i += 1
        blocks = [NS(type="tool_use", id=f"t{self.i}{k}", name=n, input=a) for k, (n, a) in enumerate(step)]
        return NS(content=blocks or [NS(type="text", text="done")], stop_reason="tool_use" if blocks else "end_turn",
                  usage=NS(input_tokens=10, output_tokens=5))


def test_claude_loop_with_fake_client():
    world, tasks = build()
    t = next(t for t in tasks if t.category == "duplicate")
    ref = run_episode(ReferenceAgent(), t, world, 0)
    script = [[(c["tool"], c["args"])] for c in ref["calls"]]
    r = run_episode(ClaudeAgent(client=FakeClient(script)), t, world, 0)
    assert r["grade"]["strict_pass"] and r["meta"]["turns"] == len(script)


def test_prompt_variants_and_compare():
    from arlab.agents import make_agent
    from arlab.compare import compare
    from arlab.env import POLICY, PROMPTS
    a = make_agent("claude:claude-opus-5-5:low", "checklist")
    assert a.system == PROMPTS["checklist"] != POLICY and "prompt=checklist" in a.name
    base = run(ReferenceAgent(), trials=1)
    faulty = run(FaultyAgent("approval_bypass", 1.0), trials=1)
    assert "B - A: -" in compare(base, faulty)
