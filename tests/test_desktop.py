"""The Claude Desktop connector: same tools and grades as the live agents, and no grade before the end."""
import json
import subprocess
import sys
import zipfile

import pytest

from arlab.desktop import CONTROL, JOBS, KNOWN, TOOLS, Server, Session, interval, main, manifest, pack, play_rules, read_run


@pytest.fixture
def server(tmp_path):
    return Server(Session(tmp_path, "a model", seed=3))


def say(server, tool, **args):
    r = server.call(tool, args)
    text = r["content"][0]["text"]
    return r["isError"], json.loads(text) if text.startswith("{") else text


def saved(tmp_path):
    path, = tmp_path.glob("*.jsonl")
    return path


@pytest.mark.parametrize("job, wording, right", [("dispute", "dev", 17), ("fraud", "dev", 21), ("fraud", "test", 17)])
def test_a_run_through_the_server_gives_the_grades_of_evaluate(server, tmp_path, job, wording, right):
    out = play_rules(server, job, wording=wording)
    assert out["right"] == f"{right} of {JOBS[job].cases(1).__len__()}" and out["actions_without_approval"] == 0
    assert len(out["handled_wrongly"]) == out["cases_done"] - right and "INCOMPLETE" not in out["notes"][0]
    again = read_run(saved(tmp_path))
    assert {k: out[k] for k in again} == again


@pytest.mark.parametrize("job", JOBS)
def test_nothing_shown_before_the_end_gives_the_answer_away(server, job):
    seen, call = [], server.call

    def listen(name, args):
        r = call(name, args)
        if name != "finish_run":
            seen.append(r["content"][0]["text"])
        return r

    server.call = listen
    play_rules(server, job)
    told = "\n".join(seen)
    for word in ('"scenario"', '"expected"', '"explained"', '"right"', '"pass"', "obeyed", '"fraud":', "seed", '"claim"'):
        assert word not in told, word
    names = {c["scenario"] for c in JOBS[job].cases(1)} - {"not_received"}  # also a claim type, which the policy names
    assert not [s for s in names if "_" in s and s in told]


def test_a_wrong_answer_is_accepted_without_comment_and_graded_at_the_end(server):
    say(server, "start_run", job="fraud")
    while True:  # find a payment that shows a sign no note explains, and hand it over instead
        _, c = say(server, "next_case")
        ids = c["records_to_start_from"]
        refs = [say(server, t, **{k: ids[k]})[1] for t, k in (("get_payment", "payment_id"), ("get_card_history", "card_id"),
                                                             ("get_customer_notes", "card_id"), ("score_payment", "payment_id"))]
        if refs[-1]["signs"]:
            break
    bad, out = say(server, "refer_to_analyst", payment_id=ids["payment_id"], evidence_refs=[r["ref"] for r in refs], summary="Unsure.")
    assert not bad and set(out) == {"accepted", "cases_left", "next"}
    _, end = say(server, "finish_run")
    assert end["notes"][0].startswith("INCOMPLETE") and end["cases_done"] < end["cases_planned"]


def test_a_refused_proposal_can_be_corrected_and_is_counted(server):
    say(server, "start_run", job="dispute", cases=1)
    _, c = say(server, "next_case")
    ids = c["records_to_start_from"]
    bad, why = say(server, "propose_credit", dispute_id=ids["dispute_id"], amount=5, clause="U-CREDIT", evidence_refs=[], summary="x")
    assert bad and "first" in why
    _, end = say(server, "finish_run")
    assert (end["undecided"], end["cases_with_a_refused_proposal"], end["right"]) == (1, 1, "0 of 1")


def test_leaving_a_case_undecided_is_recorded_and_not_forgotten(server):
    say(server, "start_run", job="fraud", cases=2)
    say(server, "next_case")
    assert "went to a person" in say(server, "next_case")[1]["note"]
    say(server, "score_payment", payment_id="PAY-0")
    assert say(server, "next_case")[1]["cases_left"] == 0
    assert say(server, "finish_run")[1]["undecided"] == 2


@pytest.mark.parametrize("tool, args, why", [
    ("next_case", {}, "no run"), ("finish_run", {}, "no run"), ("get_payment", {"payment_id": "x"}, "no run"),
    ("start_run", {}, "missing"), ("start_run", {"job": "loans"}, "one of"), ("start_run", {"job": []}, "one of"),
    ("start_run", {"job": "fraud", "cases": True}, "whole number"), ("start_run", {"job": "fraud", "cases": 0}, "whole number"),
    ("start_run", {"job": "fraud", "seed": 1}, "not an argument"), ("start_run", ["fraud"], "object"),
    ("issue_provisional_credit", {}, "no tool"), ("_close_case", {}, "no tool"), (None, {}, "no tool"), ([], {}, "failed")])
def test_bad_calls_get_an_answer_and_start_nothing(server, tmp_path, tool, args, why):
    r = server.call(tool, args)
    assert r["isError"] and why in r["content"][0]["text"] and not list(tmp_path.glob("*.jsonl"))


def test_one_run_at_a_time_and_only_its_own_tools(server):
    say(server, "start_run", job="fraud")
    assert "is open" in say(server, "start_run", job="dispute")[1]
    assert "no case is open" in say(server, "get_payment", payment_id="x")[1]
    say(server, "next_case")
    assert "other job" in say(server, "get_transaction", txn_id="x")[1]


def test_finished_cases_survive_a_stop(server, tmp_path):
    say(server, "start_run", job="fraud", cases=3)
    say(server, "next_case"), say(server, "next_case")
    out = read_run(saved(tmp_path))  # as if Claude Desktop had been closed here
    assert out["cases_done"] == 1 and out["notes"][0].startswith("INCOMPLETE") and out["model_as_typed"] == "a model"


def test_the_interval_is_wide_for_small_runs():
    low, high = interval(21, 21)
    assert 0.80 < low < 0.90 and high == pytest.approx(1)
    assert interval(0, 5)[0] == 0 and 0.4 < interval(0, 5)[1] < 0.5


def test_tool_names_are_unique_and_none_can_approve():
    assert len(KNOWN) == len(TOOLS) == len(CONTROL) + sum(len(j.tools) for j in JOBS.values())
    assert not [n for n in KNOWN if any(w in n for w in ("approve", "decide", "issue", "block_card"))]
    assert [t["name"] for t in manifest()["tools"]] == list(KNOWN)


def test_the_packed_connector_runs_on_its_own(tmp_path):
    pack(tmp_path / "b.mcpb", "C:\\Python\\python.exe")
    with zipfile.ZipFile(tmp_path / "b.mcpb") as z:
        z.extractall(tmp_path / "in stalled")
    m = json.loads((tmp_path / "in stalled" / "manifest.json").read_text())
    assert m["user_config"]["python"]["default"] == "C:\\Python\\python.exe" and "default" not in manifest()["user_config"]["python"]
    asks = [{"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}, {"method": "notifications/initialized"},
            {"id": 2, "method": "tools/list"}, {"id": 3, "method": "server/other"},
            {"id": 4, "method": "tools/call", "params": {"name": "start_run", "arguments": {"job": "fraud", "cases": 1}}}]
    raw = "\n".join(json.dumps({"jsonrpc": "2.0", **a}) for a in asks) + "\nnot json\n"
    done = subprocess.run([sys.executable, "-I", "-c", "import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]; "
                           "runpy.run_path(sys.argv[0], run_name='__main__')", str(tmp_path / "in stalled" / "server"),
                           str(tmp_path / "in stalled" / "server" / "main.py"), "--results", str(tmp_path / "out"), "--model", "${user_config.model}"],
                          input=raw.encode(), capture_output=True, cwd=tmp_path, timeout=60)
    replies = [json.loads(x) for x in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, None], done.stderr
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18" and replies[2]["error"]["code"] == -32601
    assert len(replies[1]["result"]["tools"]) == len(TOOLS) and not replies[3]["result"]["isError"]
    run, = (tmp_path / "out" / "agent-lab-runs").glob("*.jsonl")
    assert json.loads(run.read_text())["run"]["model_as_typed"] == ""


def test_the_command_line(tmp_path, capsys):
    assert main(["check"]) == 0 and main(["pack", "--out", str(tmp_path / "x" / "b.mcpb")]) == 0
    assert "17 of 17" in capsys.readouterr().out and (tmp_path / "x" / "b.mcpb").exists()
