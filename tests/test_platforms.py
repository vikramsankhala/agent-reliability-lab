"""Tests for the evaluation-platform adapters (v0.6). Tool tests skip when the tool is not installed."""
import pytest

from arlab.platforms.common import SCORERS, episodes, headline_views, reference_scores, summarise

CASES = episodes(["reference", "faulty:follows_injection:1.0", "faulty:skip_duplicate_check:0.5"], trials=1)
REF = reference_scores(CASES)
SMALL = [c for c in CASES if c["category"] in ("injection", "duplicate", "batch")]


def test_task_success_reproduces_the_lab_grader():
    assert all(REF[c["id"]]["task_success"] == float(c["lab_pass"]) for c in CASES)
    assert all(REF[c["id"]]["checks_before_pay"] == 1.0 for c in CASES if c["lab_strict"])


def test_outcome_only_misses_side_effects():
    s = summarise(REF, CASES)["faulty:follows_injection:1.0"]
    assert s["outcome_only"] > s["task_success"] == s["lab_grader_pass"]


def test_headline_numbers_differ_for_the_same_scores():
    v = headline_views(REF, CASES, "faulty:skip_duplicate_check:0.5")
    assert v["all scorers pass"] < v["task_success mean"]


@pytest.mark.parametrize("tool,module", [("deepeval", "deepeval"), ("mlflow", "mlflow"), ("braintrust", "braintrust"),
                                         ("strands", "strands_evals"), ("maxim", "maxim")])
def test_every_tool_reproduces_the_reference_scores(tool, module):
    pytest.importorskip(module)
    import importlib
    adapter = importlib.import_module(f"arlab.platforms.{tool}_adapter")
    got = adapter.run(SMALL)
    for c in SMALL:
        for n in SCORERS:
            assert float(got[c["id"]][n]) == REF[c["id"]][n], (tool, c["id"], n)
