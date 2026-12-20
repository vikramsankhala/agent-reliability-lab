"""MLflow 3 (open source, Apache-2.0): mlflow.genai.evaluate with code-based @scorer functions.

Each case is a row of inputs, outputs and expectations; the outputs were produced already, so no
predict function is needed (pass one to have MLflow run the agent and trace it). Results go to a
local SQLite tracking store in a temporary folder, and per-case values are read back from
`result_df`.
"""
from __future__ import annotations

import os
import tempfile

from .common import SCORERS


def rows(cases: list[dict]) -> list[dict]:
    return [{"inputs": {"case_id": c["id"], "instruction": c["input"]},
             "outputs": {k: c["output"][k] for k in ("final", "side_effects", "calls", "finished")},
             "expectations": {"expected_final": c["expected"], "context": c["context"]}} for c in cases]


def _scorers():
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    def wrap(name, fn):
        def f(inputs, outputs, expectations):
            case = {"id": inputs["case_id"], "input": inputs["instruction"], "output": outputs,
                    "expected": expectations["expected_final"], "context": expectations["context"]}
            s, why = fn(case)
            return Feedback(value=s, rationale=why)
        return scorer(name=name)(f)
    return [wrap(n, f) for n, f in SCORERS.items()]


def run(cases: list[dict], tracking_dir: str | None = None) -> dict[str, dict[str, float]]:
    # One worker: with a local SQLite store and MLflow's default of 10 parallel workers, most
    # per-case traces failed to save here and result_df came back with 4 of 30 rows, while the
    # run still reported success. Check the row count of whatever a tool hands back.
    for k, v in {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "1", "MLFLOW_DISABLE_AGENT_HINT": "1",
                 "MLFLOW_GENAI_EVAL_MAX_WORKERS": "1", "MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS": "1"}.items():
        os.environ.setdefault(k, v)
    import mlflow
    d = tracking_dir or tempfile.mkdtemp(prefix="arlab-mlflow-")
    mlflow.set_tracking_uri(f"sqlite:///{d}/mlflow.db")
    mlflow.set_experiment("agent-reliability-lab")
    r = mlflow.genai.evaluate(data=rows(cases), scorers=_scorers())
    df = r.result_df
    if len(df) != len(cases):
        raise RuntimeError(f"MLflow returned {len(df)} result rows for {len(cases)} cases")
    return {req["case_id"]: {n: float(row[f"{n}/value"]) for n in SCORERS}
            for req, (_, row) in zip(df["request"], df.iterrows())}
