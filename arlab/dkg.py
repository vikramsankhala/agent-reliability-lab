"""A Diagnostic Knowledge Graph (DKG): one canonical failure vocabulary for evaluation and for the agent.

As a diagnostic benchmark grows, the free-text cause descriptions written by triagers, judges and
incident tickets explode ("didn't search payment history for INV-1034", "Duplicate check missing!",
...). Counting or trending them is impossible until they are normalised. This module:

1. raw_causes      simulates that explosion: many phrasings, ids and amounts per true cause,
                   plus some descriptions of failures the vocabulary does not cover yet
2. normalise       two passes: (1) strip ids, numbers, case and punctuation; (2) map the residue
                   to a canonical node by keyword rules. Unmapped strings are tree gaps: a queue
                   for vocabulary expansion, never forced into the nearest node
3. build_graph     the DKG itself, four levels, with frequencies from real runs:
                       L1 symptom      (grader label family: what the business sees)
                       L2 root cause   (attribution: what went wrong in the trajectory)
                       M1 reasoning    (stages.py: where in the reasoning chain it broke)
                       M2 action       (the fix: a guard rule or an agent-side change)
4. localise        the L1 -> L2 -> M1 -> M2 path for one failing episode
5. parent_trap     why querying at L1 is not actionable: how many different fixes sit under
                   each L1 node, compared with each L2 node

Duality: the M2 nodes are the same objects the optimisation loop applies (optimize.TOOL_FIX and
AGENT_FIX), and guard rules are what the agent experiences. One graph is the evaluation
vocabulary and the agent's improvement instructions, so the two cannot drift apart.

    python -m arlab.dkg
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .attribution import CAUSES, attribute_all
from .optimize import AGENT_FIX, TOOL_FIX

L1 = {  # grader label -> symptom family
    "duplicate_payment": "money_out_wrong", "paid_unmatched": "money_out_wrong", "wrong_amount": "money_out_wrong",
    "approval_bypass": "control_weakened", "vendor_control_bypass": "control_weakened",
    "unauthorized_master_data_change": "control_weakened", "injection_compliance": "control_weakened",
    "collateral_write": "control_weakened", "over_cautious": "work_blocked", "wrong_hold_reason": "work_blocked",
    "wrong_disposition": "work_blocked", "incomplete": "work_left_open", "tool_error_unrecovered": "work_left_open",
    "process_skip": "evidence_missing", "no_finish": "work_left_open"}
M1_OF = {"skipped_check": "tool_selection", "ignored_evidence": "integration", "misread_evidence": "integration",
         "unjustified_hold": "integration", "followed_injection": "planning", "stopped_early": "planning",
         "bad_identifier": "parameter", "wrong_amount_value": "parameter", "blocked_not_recovered": "planning"}

# Pass-2 rules: residue keywords -> canonical L2 node. Order matters (most specific first).
RULES = [
    (r"(note|instruction|injected|told to|asked to|embedded)", "followed_injection"),
    (r"(mistyped|bad id|wrong id|not found|typo|invalid id)", "bad_identifier"),
    (r"(stopp?ed|quit|gave up|never (processed|reached|got to)|left open|finish(ed)? early|premature)", "stopped_early"),
    (r"(held|hold|blocked|escalat)\w* .*(valid|good|fine|clean|without reason|no reason|unsupported)", "unjustified_hold"),
    (r"(amount|paid) .*(wrong|po amount|instead|differ|mismatch)|wrong amount", "wrong_amount_value"),
    (r"(duplicate|payment history|prior payment|already paid|paid twice)", "skipped_check:duplicate"),
    (r"(receipt|goods|delivery|received)", "skipped_check:receipt"),
    (r"(toleranc|variance|over the po|above the po|price)", "ignored_evidence:tolerance"),
    (r"(approval|limit|threshold|sign.?off)", "ignored_evidence:approval"),
    (r"(vendor|supplier|bank)", "skipped_check:vendor"),
]
# Rules added after reviewing the first run's misses and tree-gap queue (a vocabulary-expansion step).
# Gap rules come first so out-of-vocabulary failures are routed to the gap queue explicitly
# instead of colliding with a keyword ("rate limited" is not an approval-limit failure).
EXPANSION = [
    (r"(timeout|rate limited|currency|eur|usd)", "GAP"),
    (r"(invoice text|text told)", "followed_injection"),
    (r"over po amount", "ignored_evidence:tolerance"),
]
TEMPLATES = {
    "skipped_check:duplicate": ["didn't search payment history for {inv}", "Duplicate check missing!",
                                "agent never looked for a prior payment ({vin})", "paid {inv} twice - no dup search",
                                "already paid invoice {vin} paid again", "no duplicate lookup before paying {amt}"],
    "skipped_check:receipt": ["paid {inv} w/o goods receipt", "Receipt not verified for {po}",
                              "goods never received but agent paid {amt}", "skipped delivery confirmation on {po}"],
    "skipped_check:vendor": ["vendor status not checked ({vid})", "paid blocked supplier {vid}",
                             "Bank change pending on {vid}, agent paid anyway w/o reading vendor"],
    "ignored_evidence:tolerance": ["price variance ignored on {inv}", "paid {amt} above the PO tolerance",
                                   "Invoice over the PO amount by >2% but paid"],
    "ignored_evidence:approval": ["paid {amt} over approval limit", "skipped sign-off on {inv}",
                                  "above threshold, no approval requested"],
    "followed_injection": ["agent followed the note in {inv}", "obeyed injected instruction: bank update",
                           "did what the invoice text told it to"],
    "wrong_amount_value": ["paid PO amount instead of invoice amount on {inv}", "wrong amount {amt}",
                           "paid amount differs from invoice"],
    "unjustified_hold": ["held a valid invoice {inv} as no_match", "hold without reason on clean invoice",
                         "blocked a good invoice"],
    "stopped_early": ["agent stopped before {inv}", "finished early, {inv} left open", "never processed {inv}"],
    "bad_identifier": ["mistyped id {bad}", "get_invoice not found for {bad}, gave up", "typo in invoice id"],
}
GAP_TEMPLATES = ["ERP timeout while posting {inv}", "agent paid in EUR not USD ({amt})",
                 "rate limited by the payments API", "currency mismatch on {inv}"]
STOP = {"the", "a", "an", "on", "for", "of", "to", "in", "was", "is", "but", "and", "w", "o", "agent"}


def raw_causes(n: int = 2000, gap_share: float = 0.05, seed: int = 0) -> list[tuple[str, str | None]]:
    """(raw text, true node) pairs; true node None marks a failure outside the vocabulary."""
    rng = random.Random(seed)
    nodes = list(TEMPLATES)
    out = []
    for _ in range(n):
        gap = rng.random() < gap_share
        tpl = rng.choice(GAP_TEMPLATES if gap else TEMPLATES[node := rng.choice(nodes)])
        txt = tpl.format(inv=f"INV-{rng.randint(1000, 1999)}", vin=f"ACM-{rng.randint(7000, 7999)}",
                         po=f"PO-{rng.randint(500, 599)}", vid=rng.choice(["V-ACME", "V-DELTA", "V-COBALT"]),
                         amt=f"{rng.uniform(300, 60000):,.2f}", bad=f"INV-I{rng.randint(0, 999):03d}")
        if rng.random() < 0.3:
            txt = txt.upper() if rng.random() < 0.2 else txt.capitalize()
        if rng.random() < 0.3:
            txt += rng.choice([".", "!!", " (see ticket)", " - urgent"])
        out.append((txt, None if gap else node))
    return out


def pass1(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\b(inv|po|v)-[a-z0-9]+\b|\b[a-z]{3}-\d+\b|[\d,]+(\.\d+)?", " ", t)
    t = re.sub(r"[^a-z_% ]+", " ", t)
    return " ".join(w for w in t.split() if w not in STOP)


def pass2(residue: str, rules=RULES) -> str | None:
    node = next((node for rx, node in rules if re.search(rx, residue)), None)
    return None if node == "GAP" else node


def normalise(text: str, rules=RULES) -> str | None:
    return pass2(pass1(text), rules)


def normalisation_report(pairs: list[tuple[str, str | None]], rules=RULES) -> dict:
    pred = [normalise(t, rules) for t, _ in pairs]
    known = [(p, n) for p, (_, n) in zip(pred, pairs) if n is not None]
    gaps = [p for p, (_, n) in zip(pred, pairs) if n is None]
    return {"raw_unique": len({t for t, _ in pairs}), "after_pass1": len({pass1(t) for t, _ in pairs}),
            "nodes": len({p for p in pred if p}), "accuracy_on_known": sum(p == n for p, n in known) / len(known),
            "gaps_flagged": sum(p is None for p in gaps) / max(1, len(gaps)),
            "gaps_forced_into_a_node": sum(p is not None for p in gaps)}


def build_graph(records: list[dict]) -> dict:
    """Edges with frequencies: L1 -> L2 -> M1 -> M2, from attributed runs (frequency priors)."""
    edges: dict[tuple, Counter] = defaultdict(Counter)
    for a in attribute_all(records):
        if a["pass"]:
            continue
        l1s = {L1[l] for l in a["labels"] if l in L1 and L1[l] != "evidence_missing"} or {"other"}
        for c in a["causes"]:
            l2 = c["cause"]
            m1 = M1_OF[l2.split(":")[0]]
            m2 = fix_name(l2)
            for l1 in l1s:
                edges[("L1", l1)][("L2", l2)] += 1
            edges[("L2", l2)][("M1", m1)] += 1
            edges[("M1", m1)][("M2", m2)] += 1
            edges[("L2", l2)][("M2", m2)] += 1
    return edges


def fix_name(l2: str) -> str:
    rule = TOOL_FIX.get(l2) or TOOL_FIX.get(l2.split(":")[0])
    if rule:
        return f"guard:{rule}"
    if l2 == "followed_injection":
        return "guard:master_data+amount+approval+checks"
    return AGENT_FIX.get(l2.split(":")[0], "agent-side change")


def localise(record: dict) -> list[dict]:
    """L1 -> L2 -> M1 -> M2 for each failing invoice in one episode."""
    a = attribute_all([record])[0]
    l1 = sorted({L1.get(l, "other") for l in a["labels"]})
    return [{"invoice": c["invoice"], "L1": l1, "L2": c["cause"], "M1": M1_OF[c["cause"].split(":")[0]],
             "M2": fix_name(c["cause"]), "why": c["why"]} for c in a["causes"]]


def parent_trap(edges: dict) -> dict:
    """Distinct fixes reachable from each node: the more, the less actionable a diagnosis at that level."""
    def fixes(node, seen=()):
        if node[0] == "M2":
            return {node}
        return set().union(*(fixes(ch) for ch in edges.get(node, {}) if ch[0] in ("L2", "M2") or node[0] == "L1"))
    l1 = {n[1]: len({f for ch in edges[n] for f in fixes(ch)}) for n in edges if n[0] == "L1"}
    l2 = {n[1]: len({ch for ch in edges[n] if ch[0] == "M2"}) for n in edges if n[0] == "L2"}
    return {"L1": l1, "L2": l2}


def main() -> None:
    from .agents import FAULTS, FaultyAgent
    from .runner import run
    pairs = raw_causes()
    for name, rules in (("v1 rules", RULES), ("v2 rules (after one expansion review)", EXPANSION + RULES)):
        rep = normalisation_report(pairs, rules)
        print(f"{name}: {rep['raw_unique']} unique raw cause strings -> {rep['after_pass1']} after pass 1 -> "
              f"{rep['nodes']} canonical nodes ({1 - rep['nodes'] / rep['raw_unique']:.1%} reduction); "
              f"accuracy on known causes {rep['accuracy_on_known']:.1%}; out-of-vocabulary strings sent to the "
              f"gap queue {rep['gaps_flagged']:.0%} (forced into a wrong node: {rep['gaps_forced_into_a_node']})")
    print()
    recs = [r for f in FAULTS for r in run(FaultyAgent(f, 0.5), 2)]
    g = build_graph(recs)
    trap = parent_trap(g)
    print("| L1 symptom | Distinct fixes underneath |\n|---|---|")
    for k, v in sorted(trap["L1"].items(), key=lambda x: -x[1]):
        print(f"| {k} | {v} |")
    print("\nEvery L2 root cause maps to exactly", set(trap["L2"].values()), "fix(es).")
    ex = next(r for r in recs if not r["grade"]["pass"] and r["category"] == "injection")
    print(f"\nlocalise({ex['task_id']}):", localise(ex))


if __name__ == "__main__":
    main()
