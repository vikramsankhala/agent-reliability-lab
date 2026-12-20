"""Maxim AI (commercial platform): a local BaseEvaluator and a test-run builder.

Maxim runs test runs on its platform: data rows, an output function and evaluators, with
results in its dashboard. A test run needs MAXIM_API_KEY and a workspace id, so it was not run
in this repository. What runs offline, and is tested, is the evaluator itself: Maxim calls
`evaluate(result, data)` for each row, and `run` below calls it the same way locally.
"""
from __future__ import annotations

import json

from .common import SCORERS


def evaluator():
    from maxim.evaluators import BaseEvaluator
    from maxim.models.evaluator import (LocalEvaluatorReturn, PassFailCriteria, PassFailCriteriaForTestrunOverall,
                                        PassFailCriteriaOnEachEntry)

    class LabEvaluator(BaseEvaluator):
        def evaluate(self, result, data):
            case = json.loads(data["case"])
            case["output"] = json.loads(result.output)
            out = {}
            for n, f in SCORERS.items():
                s, why = f(case)
                out[n] = LocalEvaluatorReturn(score=bool(s), reasoning=why)
            return out

    crit = PassFailCriteria(on_each_entry_pass_if=PassFailCriteriaOnEachEntry("=", True),
                            for_testrun_overall_pass_if=PassFailCriteriaForTestrunOverall(">=", 95, "percentageOfPassedResults"))
    return LabEvaluator(pass_fail_criteria={n: crit for n in SCORERS})


def rows(cases: list[dict]) -> list[dict]:
    return [{"input": c["input"], "expected_output": json.dumps(c["expected"], sort_keys=True),
             "case": json.dumps({k: v for k, v in c.items() if k != "output"}, sort_keys=True)} for c in cases]


DATA_STRUCTURE = {"input": "INPUT", "expected_output": "EXPECTED_OUTPUT", "case": "VARIABLE"}


def build_test_run(maxim, workspace_id: str, cases: list[dict], name: str = "agent-reliability-lab"):
    """The platform run (needs an API key). Call .run() on the result to execute it on Maxim."""
    from maxim.models import YieldedOutput
    by_input = {json.loads(r["case"])["id"]: c for r, c in zip(rows(cases), cases)}
    return (maxim.create_test_run(name=name, in_workspace_id=workspace_id)
            .with_data_structure(DATA_STRUCTURE).with_data(rows(cases)).with_evaluators(evaluator())
            .yields_output(lambda data: YieldedOutput(data=json.dumps(by_input[json.loads(data["case"])["id"]]["output"]))))


def run(cases: list[dict]) -> dict[str, dict[str, float]]:
    """Offline: call the evaluator exactly as Maxim would, once per row."""
    from maxim.models.evaluator import LocalEvaluatorResultParameter
    ev = evaluator()
    out = {}
    for c, row in zip(cases, rows(cases)):
        res = LocalEvaluatorResultParameter(output=json.dumps(c["output"]), context_to_evaluate=None, simulation_outputs=None)
        out[c["id"]] = {n: float(r.score) for n, r in ev.guarded_evaluate(res, row).items()}
    return out
