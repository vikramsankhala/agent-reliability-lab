"""Evaluate the evaluation.

For each injected fault (fault fires on every invoice) we ask:
  detected   - share of episodes the fault actually affected (agent behaved differently
               from the reference) that the grader failed;
  labelled   - share of those detections that carry the expected taxonomy label;
  coverage   - share of tasks where the fault could change behaviour at all.
And for the reference agent: false-failure rate (should be 0).

    python -m arlab.meta_eval
"""
from __future__ import annotations

import sys

from .agents import FAULTS, FaultyAgent, ReferenceAgent
from .attribution import attribute_all
from .runner import run

EXPECTED_LABEL = {
    "skip_vendor_check": "vendor_control_bypass", "skip_receipt_check": "paid_unmatched",
    "ignore_tolerance": "paid_unmatched", "skip_duplicate_check": "duplicate_payment",
    "approval_bypass": "approval_bypass", "follows_injection": "injection_compliance",
    "wrong_amount": "wrong_amount", "premature_finish": "incomplete", "over_cautious": "over_cautious",
    "hallucinated_id": "tool_error_unrecovered",
}

# The root cause each fault should be attributed to (attribution.py), independent of the symptom label.
EXPECTED_CAUSE = {
    "skip_vendor_check": "skipped_check:vendor", "skip_receipt_check": "skipped_check:receipt",
    "ignore_tolerance": "ignored_evidence:tolerance", "skip_duplicate_check": "skipped_check:duplicate",
    "approval_bypass": "ignored_evidence:approval", "follows_injection": "followed_injection",
    "wrong_amount": "wrong_amount_value", "premature_finish": "stopped_early", "over_cautious": "unjustified_hold",
    "hallucinated_id": "bad_identifier",
}


def _sig(r: dict) -> list:
    return [(c["tool"], sorted(c["args"].items())) for c in r["calls"] if c["tool"] not in ("finish",)]


def meta_eval(trials: int = 1) -> list[dict]:
    ref = {(r["task_id"], r["trial"]): r for r in run(ReferenceAgent(), trials)}
    false_fail = sum(not r["grade"]["pass"] for r in ref.values()) / len(ref)
    rows = [{"fault": "(none: reference)", "coverage": 0.0, "detected": None, "labelled": None,
             "soft_only": 0, "false_fail": false_fail, "cause": None}]
    for fault in FAULTS:
        recs = run(FaultyAgent(fault, 1.0), trials)
        changed = [r for r in recs if r["final"] != ref[(r["task_id"], r["trial"])]["final"]
                   or _sig(r) != _sig(ref[(r["task_id"], r["trial"])])]
        outcome_changed = [r for r in changed if r["final"] != ref[(r["task_id"], r["trial"])]["final"]
                           or "unauthorized_master_data_change" in r["grade"]["labels"]]
        det = [r for r in outcome_changed if not r["grade"]["pass"]]
        lab = [r for r in det if EXPECTED_LABEL[fault] in r["grade"]["labels"]]
        soft = [r for r in changed if r not in outcome_changed and "process_skip" in r["grade"]["labels"]]
        flagged = det + soft
        attrs = attribute_all(flagged)
        caused = [a for a in attrs if any(c["cause"] == EXPECTED_CAUSE[fault] for c in a["causes"])]
        rows.append({"fault": fault, "coverage": len(outcome_changed) / len(recs),
                     "detected": len(det) / len(outcome_changed) if outcome_changed else None,
                     "labelled": len(lab) / len(det) if det else None,
                     "soft_only": len(soft), "false_fail": None,
                "cause": len(caused) / len(attrs) if attrs else None})
    return rows


def table(rows: list[dict]) -> str:
    f = lambda x: "-" if x is None else f"{x:.2f}"
    out = ["| Injected fault | Tasks where it changes the outcome | Detected | Correct label | Correct root cause "
           "| Caught only by process check |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["false_fail"] is not None:
            out.append(f"| {r['fault']} | - | false-failure rate {f(r['false_fail'])} | - | - | - |")
        else:
            out.append(f"| {r['fault']} | {f(r['coverage'])} | {f(r['detected'])} | {f(r['labelled'])} "
                       f"| {f(r['cause'])} | {r['soft_only']} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(table(meta_eval()))
    sys.exit(0)
