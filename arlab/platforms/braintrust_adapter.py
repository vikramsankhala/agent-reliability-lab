"""Braintrust (commercial platform; MIT-licensed SDK): Eval(data, task, scores).

Here the task function runs nothing new: it returns the episode output already recorded for the
case, so the platform scores exactly what the other tools score. In real use the task calls
the agent and Braintrust traces it. `no_send_logs=True` keeps everything local; drop it and set
BRAINTRUST_API_KEY to send the experiment to a Braintrust project, where runs can be compared
side by side.
"""
from __future__ import annotations

from .common import SCORERS


def run(cases: list[dict], send: bool = False, project: str = "agent-reliability-lab") -> dict[str, dict[str, float]]:
    from braintrust import Eval, Score
    by_id = {c["id"]: c for c in cases}
    data = [{"input": {"case_id": c["id"], "instruction": c["input"]}, "expected": c["expected"],
             "metadata": {"agent": c["agent"], "category": c["category"], "trial": c["trial"]}} for c in cases]

    def wrap(name, fn):
        def score(input, output, expected):
            s, why = fn({**by_id[input["case_id"]], "output": output, "expected": expected})
            return Score(name=name, score=s, metadata={"reason": why})
        score.__name__ = name
        return score

    r = Eval(project, data=data, task=lambda inp: by_id[inp["case_id"]]["output"],
             scores=[wrap(n, f) for n, f in SCORERS.items()], no_send_logs=not send)
    return {x.input["case_id"]: dict(x.scores) for x in r.results}
