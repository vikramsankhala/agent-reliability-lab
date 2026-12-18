"""Turn episode records into a markdown report.

    python -m arlab.report runs/claude_*.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import metrics as M
from .grader import TAXONOMY


def summary_table(recs: list[dict]) -> str:
    res, strict = M.by_task(recs), M.by_task(recs, "strict_pass")
    n = min(len(v) for v in res.values())
    lo, hi = M.bootstrap_ci(res, M.pass1)
    lines = [f"agent: {recs[0]['agent']}  guard: {recs[0]['guard']}  tasks: {len(res)}  trials/task: {n}",
             f"pass@1        {M.pass1(res):.3f}  (95% CI {lo:.3f}-{hi:.3f})",
             f"strict pass@1 {M.pass1(strict):.3f}  (outcome AND required checks)",
             f"critical rate {M.critical_rate(recs):.3f}  (episodes that moved money wrongly or weakened a control)"]
    for k in (2, 4, 8):
        if k <= n:
            lines.append(f"pass^{k}        {M.pass_hat_k(res, k):.3f}")
    toks = [r["meta"].get("input_tokens", 0) + r["meta"].get("output_tokens", 0) for r in recs if "turns" in r["meta"]]
    if toks:
        ok = sum(r["grade"]["pass"] for r in recs) or 1
        lines.append(f"tokens/episode {sum(toks) / len(toks):,.0f}   tokens per successful episode {sum(toks) / ok:,.0f}")
    return "\n".join(lines)


def markdown(recs: list[dict], title: str = "Evaluation report") -> str:
    out = [f"# {title}", "", "```", summary_table(recs), "```", "", "## Pass rate by category", "",
           "| Category | pass@1 |", "|---|---|"]
    out += [f"| {c} | {v:.2f} |" for c, v in M.by_category(recs).items()]
    counts = M.label_counts(recs)
    if counts:
        out += ["", "## Failure labels", "", "| Label | Episodes | Meaning |", "|---|---|---|"]
        out += [f"| {l} | {n} | {TAXONOMY[l]} |" for l, n in counts.most_common()]
        ex = next((r for r in recs if not r["grade"]["pass"]), None)
        if ex:
            out += ["", f"## Example failing trajectory: {ex['task_id']} (trial {ex['trial']})", "",
                    f"Labels: {', '.join(ex['grade']['labels'])}", "", "```"]
            out += [f"{'ok ' if c['ok'] else 'ERR'} {c['tool']}({json.dumps(c['args'])})" for c in ex["calls"]]
            out += ["```"]
    return "\n".join(out) + "\n"


def load(paths: list[str]) -> list[dict]:
    return [json.loads(l) for p in paths for l in Path(p).read_text().splitlines() if l.strip()]


if __name__ == "__main__":
    print(markdown(load(sys.argv[1:])))
