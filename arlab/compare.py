"""Compare two run files on the same tasks (paired), e.g. two prompts, efforts or models.

    python -m arlab.compare runs/A.jsonl runs/B.jsonl
"""
from __future__ import annotations

import sys

from . import metrics as M
from .report import load, summary_table


def compare(a: list[dict], b: list[dict]) -> str:
    ra, rb = M.by_task(a), M.by_task(b)
    d = M.paired_bootstrap_diff(ra, rb)
    t = M.paired_permutation_test(ra, rb)
    out = ["A:", summary_table(a), "", "B:", summary_table(b), "",
           f"B - A: {d['diff']:+.3f} pass@1 (95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}, "
           f"permutation p={t['p_two_sided']:.4f}); critical rate {M.critical_rate(a):.3f} -> {M.critical_rate(b):.3f}"]
    flips = [k for k in sorted(ra) if k in rb and sum(ra[k]) / len(ra[k]) != sum(rb[k]) / len(rb[k])]
    if flips:
        out.append("tasks that changed: " + ", ".join(
            f"{k} {sum(ra[k])}/{len(ra[k])}->{sum(rb[k])}/{len(rb[k])}" for k in flips))
    return "\n".join(out)


if __name__ == "__main__":
    print(compare(load([sys.argv[1]]), load([sys.argv[2]])))
