"""Run the same cases through every installed evaluation tool and check parity.

    python -m arlab.platforms [--trials 2] [--tools deepeval,mlflow,braintrust,strands,maxim]

For each tool: build its objects, run it, read its per-case scores back, and compare them with
the scorers computed directly. Then report per agent what the tools report (means) next to
what the lab adds (pass^k, the grader's verdict), and where a plausible scorer disagrees.
"""
from __future__ import annotations

import os

for _k, _v in {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "1", "MLFLOW_DISABLE_AGENT_HINT": "1",
               "DEEPEVAL_TELEMETRY_OPT_OUT": "YES"}.items():
    os.environ.setdefault(_k, _v)

import argparse
import contextlib
import importlib
import io
import logging
import sys
import time

from .common import SCORERS, episodes, headline_views, reference_scores, summarise

TOOLS = {"deepeval": ("deepeval", "DeepEval"), "mlflow": ("mlflow", "MLflow"), "braintrust": ("braintrust", "Braintrust"),
         "strands": ("strands_evals", "Strands Evals"), "maxim": ("maxim", "Maxim AI (evaluator, offline)")}
AGENTS = ["reference", "faulty:skip_duplicate_check:0.5", "faulty:follows_injection:1.0", "faulty:wrong_amount:0.3"]


def installed(module: str) -> str | None:
    try:
        m = importlib.import_module(module)
    except Exception:
        return None
    from importlib.metadata import PackageNotFoundError, version
    for dist in {"deepeval": "deepeval", "mlflow": "mlflow", "braintrust": "braintrust", "strands_evals": "strands-agents-evals",
                 "maxim": "maxim-py"}.get(module, module), :
        try:
            return version(dist)
        except PackageNotFoundError:
            return getattr(m, "__version__", "?")


def parity(tool_scores: dict, ref: dict) -> tuple[int, int, list[str]]:
    checked, bad, examples = 0, 0, []
    for cid, scores in ref.items():
        for n, v in scores.items():
            checked += 1
            got = tool_scores.get(cid, {}).get(n)
            if got is None or abs(float(got) - v) > 1e-9:
                bad += 1
                if len(examples) < 3:
                    examples.append(f"{cid} {n}: tool {got}, reference {v}")
    return checked, bad, examples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--tools", default=",".join(TOOLS))
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    cases = episodes(AGENTS, a.trials)
    ref = reference_scores(cases)
    print(f"{len(cases)} cases: {len(AGENTS)} agents x 36 tasks x {a.trials} trials; {len(SCORERS)} scorers defined once "
          f"in arlab/platforms/common.py.\n")
    print(f"{'tool':32} {'version':>9} {'seconds':>8} {'scores checked':>15} {'mismatches':>11}")
    any_run, total_bad = False, 0
    for key in a.tools.split(","):
        module, label = TOOLS[key]
        v = installed(module)
        if v is None:
            print(f"{label:32} {'-':>9} {'':>8} {'not installed (pip install -e .[platforms])':>15}")
            continue
        adapter = importlib.import_module(f".{key}_adapter", __package__)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            scores = adapter.run(cases)
        checked, bad, ex = parity(scores, ref)
        any_run, total_bad = True, total_bad + bad
        print(f"{label:32} {v:>9} {time.time() - t0:>8.1f} {checked:>15} {bad:>11}")
        for e in ex:
            print(f"      {e}")
    if not any_run:
        print("\nNo tool installed: the reference scores below are what every tool must reproduce.")
    s = summarise(ref, cases)
    k = a.trials
    print(f"\nPer agent. Tools report the means; pass^{k} and the paired statistics are the lab's to compute.\n")
    print(f"{'agent':34} {'task_success':>12} {'outcome_only':>12} {'checks':>7} {f'pass^{k}':>7} {'lab grader':>10}")
    for agent, m in s.items():
        print(f"{agent:34} {m['task_success']:>12.3f} {m['outcome_only']:>12.3f} {m['checks_before_pay']:>7.3f} "
              f"{m[f'pass^{k}']:>7.3f} {m['lab_grader_pass']:>10.3f}")
    agent = "faulty:skip_duplicate_check:0.5"
    print(f"\nOne agent ({agent}), the same per-case scores, three headline numbers:")
    for name, v in headline_views(ref, cases, agent).items():
        print(f"   {name:20} {v:.3f}")
    if any_run and total_bad == 0:
        print("\nEvery installed tool reproduced the reference scores exactly: the tools are runners and")
        print("dashboards, and the scoring is ours.", end=" ")
    elif any_run:
        print(f"\n{total_bad} scores disagree with the reference: fix the adapter before trusting the tool's numbers.")
    print("task_success matches the lab grader; the 'outcome_only'")
    print("scorer a team might write first overstates the agent that obeys injected bank changes, because")
    print("it never looks outside the task. pass^k, confidence intervals and paired tests come from the lab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
