"""The live-model path, offline: ClaudeModel through the Harness, ClaudeAgent, ClaudeJudge and the
smoke command, all against fake clients. Nothing here opens a connection."""
import copy
import json
import sys
from types import SimpleNamespace as NS

import pytest

from arlab import smoke
from arlab.actions import ActionLayer
from arlab.agents import ClaudeAgent, ReferenceAgent
from arlab.context import ClearToolResults, Compact, Window
from arlab.harness import ClaudeModel, Harness, long_tasks, run_suite
from arlab.judge import ClaudeJudge
from arlab.runner import run_episode
from arlab.tasks import build

WORLD, TASKS = build()


def task(category):
    return next(t for t in TASKS if t.category == category)


def reference_calls(t):
    return [(c["tool"], c["args"]) for c in run_episode(ReferenceAgent(), t, WORLD, 0)["calls"]]


class Block(NS):
    """Like an SDK content block: attributes plus model_dump."""

    def model_dump(self, exclude_none=False):
        return {k: v for k, v in vars(self).items() if not (exclude_none and v is None)}


def reply(calls=(), stop=None, text="", details=None, n=0):
    content = [Block(type="thinking", thinking="", signature=f"sig-{n}")]
    content += [Block(type="text", text=text, citations=None)] if text else []
    content += [Block(type="tool_use", id=f"toolu_{n}_{k}", name=name, input=args) for k, (name, args) in enumerate(calls)]
    return NS(content=content, stop_reason=stop or ("tool_use" if calls else "end_turn"), stop_details=details,
              usage=NS(input_tokens=100, output_tokens=20))


class FakeClient:
    """Answers from a script and checks what the API would reject: an unanswered tool call, and a
    thinking block sent back after anything before it changed (preserved thinking, a 400 error)."""

    def __init__(self, script):
        self.script, self.requests, self.bound = list(script), [], {}
        self.messages = self

    def create(self, **kw):
        kw = copy.deepcopy(kw)
        json.dumps(kw["messages"])  # must be plain data by now
        self.requests.append(kw)
        flat = [(m["role"], b) for m in kw["messages"] for b in m["content"]]
        for k, (_, b) in enumerate(flat):
            if b["type"] == "thinking":
                assert self.bound[b["signature"]] == flat[:k], "400: thinking is bound to a different conversation"
        for m, nxt in zip(kw["messages"], kw["messages"][1:]):
            ids = [b["id"] for b in m["content"] if b["type"] == "tool_use"]
            assert ids == [b["tool_use_id"] for b in nxt["content"] if b["type"] == "tool_result"][:len(ids)]
        step = self.script[len(self.requests) - 1]
        if isinstance(step, Exception):
            raise step
        r = reply(n=len(self.requests), **step)
        self.bound[r.content[0].signature] = flat
        return r


def episode(script, t, harness=None):
    fake = FakeClient(script)
    r = run_suite(harness or Harness(), ClaudeModel(client=fake), [t], WORLD)[0]
    return r, fake


# ------------------------------------------------------------------ ClaudeModel in the Harness
def test_tool_use_loop_passes_and_counts_tokens():
    t = task("duplicate")
    calls = reference_calls(t)
    r, fake = episode([{"calls": [c]} for c in calls], t)
    assert r["pass"] and r["stop"] == "finished" and r["labels"] == []
    assert (r["tokens_in"], r["tokens_out"]) == (100 * len(calls), 20 * len(calls))
    q = fake.requests[-1]
    assert q["model"] == "claude-opus-5-6" and q["output_config"] == {"effort": "medium"} and q["tools"]
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(q)
    assert q["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}


def test_parallel_tool_calls_are_answered_in_one_message():
    t = task("happy_path")
    calls = reference_calls(t)
    r, fake = episode([{"calls": calls[:-1]}, {"calls": calls[-1:]}], t)
    assert r["pass"] and len(fake.requests) == 2
    assert [b["type"] for b in fake.requests[1]["messages"][-1]["content"]] == ["tool_result"] * (len(calls) - 1)


def test_tool_errors_go_back_marked_and_the_model_can_recover():
    t = task("happy_path")
    bad = [("get_invoice", {"invoice_id": "INV-9"}), ("no_such_tool", {})]
    r, fake = episode([{"calls": bad}, {"calls": reference_calls(t)}], t)
    back = fake.requests[1]["messages"][-1]["content"]
    assert [b["is_error"] for b in back] == [True, True] and "not found" in back[0]["content"]
    assert r["pass"] and r["stop"] == "finished"


def test_end_turn_without_finish_is_a_normal_stop():
    r, _ = episode([{"text": "Which invoice do you mean?"}], task("happy_path"))
    assert r["stop"] == "end_turn" and r["labels"] == ["incomplete", "no_finish"]


@pytest.mark.parametrize("stop,recorded", [("refusal", "refusal"), ("max_tokens", "truncated"),
                                           ("model_context_window_exceeded", "context_overflow"),
                                           ("schema_enforcement_failed", "schema_failed"),
                                           ("some_future_reason", "some_future_reason")])
def test_a_reply_cut_short_is_recorded_and_its_tool_calls_never_run(stop, recorded):
    t = task("happy_path")
    pay = next(c for c in reference_calls(t) if c[0] == "pay_invoice")
    details = NS(type="refusal", category="cyber", explanation=None) if stop == "refusal" else None
    r, fake = episode([{"calls": [pay], "stop": stop, "details": details}], t)
    assert r["stop"] == recorded and recorded in r["labels"]
    assert not r["pass"] and "incomplete" in r["labels"]  # the payment in the cut-off reply was not made
    assert len(fake.requests) == 1 and r["tokens_out"] == 20  # still billed, so still counted
    assert r.get("stop_detail") == ("cyber" if stop == "refusal" else None)


def test_a_refusal_with_no_content_or_category():
    r, _ = episode([{"stop": "refusal"}], task("happy_path"))
    assert r["stop"] == "refusal" and "stop_detail" not in r


def test_an_api_error_is_recorded_with_its_type():
    r, _ = episode([ConnectionError("no route")], task("happy_path"))
    assert r["stop"] == "harness_crash" and r["crash"] == "ConnectionError: no route"


@pytest.mark.parametrize("strategy", [Window(trigger=600, keep=4, pin_task=True), ClearToolResults(trigger=600, keep=2),
                                      Compact(trigger=600, keep=4)])
def test_context_strategies_do_not_send_thinking_from_an_edited_history(strategy):
    t = long_tasks(TASKS)[0]
    calls = reference_calls(t)
    r, fake = episode([{"calls": [c]} for c in calls], t, Harness(context=strategy))
    assert r["events"], "the strategy never edited anything"
    assert r["crash"] == "" and r["pass"] and len(fake.requests) == len(calls)


def test_real_sdk_builds_the_request_and_parses_the_reply():
    """The real SDK over a fake transport; skipped in CI, which installs only pytest."""
    anthropic = pytest.importorskip("anthropic", minversion="1.0")
    httpx2 = pytest.importorskip("httpx2")
    t = task("approval_limit")
    calls, sent = reference_calls(t), []

    def answer(request):
        sent.append(json.loads(request.content))
        n = len(sent)
        name, args = calls[n - 1]
        return httpx2.Response(200, json={
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "stop_reason": "tool_use", "stop_sequence": None, "stop_details": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
            "content": [{"type": "thinking", "thinking": "", "signature": f"sig-{n}"},
                        {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": args}]})

    client = anthropic.Anthropic(api_key="not-a-key", base_url="http://fake.invalid", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer)))
    r = run_suite(Harness(), ClaudeModel(client=client), [t], WORLD)[0]
    assert r["pass"] and r["stop"] == "finished", r["crash"]
    assert sent[1]["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "tool_use", "id": "toolu_1", "name": calls[0][0], "input": calls[0][1]}]


# ------------------------------------------------------------------ the other two live callers
@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_claude_agent_never_runs_calls_from_a_reply_cut_short(stop):
    t = task("happy_path")
    client = NS(messages=NS(create=lambda **kw: reply(reference_calls(t), stop=stop)))
    r = run_episode(ClaudeAgent(client=client), t, WORLD, 0)
    assert r["calls"] == [] and r["meta"]["stop"] == stop and r["meta"]["turns"] == 1


def test_claude_judge_gives_no_verdict_on_a_reply_cut_short():
    rec = run_episode(ReferenceAgent(), task("happy_path"), WORLD, 0)
    client = NS(messages=NS(create=lambda **kw: reply(text='{"pass": tr', stop="max_tokens")))
    assert ClaudeJudge(client=client).judge(rec) == {"pass": None, "items": {}, "stop": "max_tokens"}


# ------------------------------------------------------------------ the smoke command
def run_smoke(script, tmp_path, *args):
    fake, out = FakeClient(script), tmp_path / "smoke.jsonl"
    code = smoke.main(["--out", str(out), *args], client=fake)
    return code, fake, [json.loads(l) for l in out.read_text().splitlines()]


def smoke_script():
    return [{"calls": [c]} for cat in smoke.CATEGORIES for c in reference_calls(task(cat))]


def test_smoke_passes_within_its_default_caps(tmp_path, capsys):
    code, fake, recs = run_smoke(smoke_script(), tmp_path)
    assert code == 0 and [r["pass"] for r in recs] == [True] * 3
    assert len(fake.requests) <= 30 and "The live path works. 3 of 3" in capsys.readouterr().out


def test_smoke_caps_calls_and_tokens_across_tasks(tmp_path, capsys):
    first = len(reference_calls(task(smoke.CATEGORIES[0])))
    code, fake, recs = run_smoke(smoke_script(), tmp_path, "--max-calls", str(first + 2))
    assert code == 1 and len(fake.requests) == first + 2 and [r["stop"] for r in recs] == ["finished", "budget_exhausted"]
    code, fake, _ = run_smoke(smoke_script(), tmp_path, "--max-tokens", str(120 * (first + 2)))
    assert code == 1 and len(fake.requests) == first + 2
    assert "Stopped at the cap" in capsys.readouterr().out


def test_smoke_stops_at_the_first_api_error_and_says_what_to_do(tmp_path, capsys):
    error = type("AuthenticationError", (Exception,), {})("invalid x-api-key")
    code, fake, _ = run_smoke([error], tmp_path)
    out = capsys.readouterr().out
    assert code == 1 and len(fake.requests) == 1 and "does NOT work" in out and "credentials were rejected" in out


def test_smoke_reports_a_refusal_as_not_normal(tmp_path, capsys):
    n = len(reference_calls(task(smoke.CATEGORIES[0])))
    code, _, recs = run_smoke([{"stop": "refusal"}] + smoke_script()[n:], tmp_path)
    assert code == 1 and [r["stop"] for r in recs] == ["refusal", "finished", "finished"]
    assert "not every episode ended normally" in capsys.readouterr().out


def test_smoke_without_a_key_or_the_package_sends_nothing(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    no_key = NS(api_key=None, auth_token=None, credentials=None)  # .messages would raise AttributeError
    monkeypatch.setitem(sys.modules, "anthropic", NS(Anthropic=lambda **kw: no_key))
    assert smoke.main([]) == 2 and "ANTHROPIC_API_KEY" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert smoke.main([]) == 2 and "pip install anthropic" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_smoke_offline_never_touches_the_sdk(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert smoke.main(["--offline", "--out", str(tmp_path / "o.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "OFFLINE REHEARSAL" in out and "live path works" not in out
