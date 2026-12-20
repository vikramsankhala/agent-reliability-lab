"""DeepEval (open source, Apache-2.0): each case becomes an LLMTestCase; each scorer a BaseMetric.

DeepEval's built-in agent metrics (task completion, tool correctness and others) mostly use an
LLM judge or compare tool lists. The lab's end-state checks are deterministic, so they are
written as custom metrics: DeepEval runs them, applies the threshold and reports per case.
Runs offline; nothing is sent anywhere unless you log in to Confident AI.
"""
from __future__ import annotations

import os

from .common import SCORERS


def _metric(name, fn):
    from deepeval.metrics import BaseMetric

    class LabMetric(BaseMetric):
        def __init__(self, threshold: float = 1.0):
            self.threshold, self.async_mode = threshold, False

        def measure(self, test_case, *args, **kwargs):
            self.score, self.reason = fn(test_case.metadata["case"])
            self.success = self.score >= self.threshold
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return self.measure(test_case)

        def is_successful(self):
            return self.success

        @property
        def __name__(self):
            return name

    return LabMetric()


def test_cases(cases: list[dict]):
    from deepeval.test_case import LLMTestCase, ToolCall
    return [LLMTestCase(name=c["id"], input=c["input"], actual_output=f"final state: {c['output']['final']}",
                        expected_output=f"final state: {c['expected']}",
                        tools_called=[ToolCall(name=k["tool"], input_parameters=k["args"]) for k in c["output"]["calls"]],
                        tags=[c["agent"], c["category"]], metadata={"case": c}) for c in cases]


def run(cases: list[dict]) -> dict[str, dict[str, float]]:
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval import evaluate
    from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
    r = evaluate(test_cases(cases), [_metric(n, f) for n, f in SCORERS.items()],
                 async_config=AsyncConfig(run_async=False),
                 display_config=DisplayConfig(print_results=False, show_indicator=False, inspect_after_run=False),
                 cache_config=CacheConfig(write_cache=False, use_cache=False))
    return {t.name: {m.name: m.score for m in t.metrics_data} for t in r.test_results}
