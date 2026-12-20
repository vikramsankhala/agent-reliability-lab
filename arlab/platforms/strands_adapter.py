"""AWS Strands Evals (open-source SDK from AWS, Apache-2.0): Case + Experiment + Evaluator.

Strands Evals compares an agent's actual environment state with the expected one, which is
exactly how this lab grades, so the expected end state goes in `expected_environment_state`
and the task returns the actual state, the output and the trajectory. Its built-in evaluators
(helpfulness, trajectory, goal success and others) use an LLM judge on Amazon Bedrock by
default; the lab's evaluators are deterministic subclasses and run offline.
"""
from __future__ import annotations

from .common import SCORERS


def run(cases: list[dict]) -> dict[str, dict[str, float]]:
    from strands_evals import Case, Experiment
    from strands_evals.evaluators import Evaluator
    from strands_evals.types.evaluation import EnvironmentState, EvaluationOutput
    by_id = {c["id"]: c for c in cases}

    def make(name, fn):
        class Lab(Evaluator):
            def evaluate(self, ev):
                state = {s.name: s.state for s in ev.actual_environment_state or []}
                exp = {s.name: s.state for s in ev.expected_environment_state or []}
                s, why = fn({**by_id[ev.name], "output": state["episode"], "expected": exp["final"]})
                return [EvaluationOutput(score=s, test_pass=s >= 1.0, reason=why)]

            async def evaluate_async(self, ev):
                return self.evaluate(ev)
        return Lab(name=name)

    sc = [Case(name=c["id"], input=c["input"], metadata={"agent": c["agent"], "category": c["category"]},
               expected_trajectory=None,
               expected_environment_state=[EnvironmentState(name="final", state=c["expected"])]) for c in cases]

    def task(case):
        out = by_id[case.name]["output"]
        return {"output": f"final state: {out['final']}", "trajectory": [k["tool"] for k in out["calls"]],
                "environment_state": [EnvironmentState(name="episode", state=out)]}

    rep = Experiment(cases=sc, evaluators=[make(n, f) for n, f in SCORERS.items()]).run_evaluations(task)
    out: dict[str, dict[str, float]] = {}
    for row, score in zip(rep.cases, rep.scores):
        out.setdefault(row["name"], {})[row["evaluator"]] = score
    return out
