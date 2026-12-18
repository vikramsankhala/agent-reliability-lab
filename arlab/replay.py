"""Synchronised persistence, replay and counterfactual debugging.

Every episode record pairs the activity log (tool calls) with environment state: the world can be
rebuilt exactly at any step, because only successful writes change it. From there:

* state_at / snapshots   rebuild the world after the first i calls; each snapshot is hashed so a
                         replay can be checked against what was recorded (synchronised persistence)
* branch                 restore the state after i calls, then let a corrected policy (the reference
                         procedure) finish whatever is still open: "same state, different action"
* counterfactual_debug   find the decisive step: the earliest call after which no correct
                         continuation can save the episode. Substituting the corrected action there,
                         from the same state, flips the outcome to a pass (checked, not assumed)
* interrupt_and_resume   crash mid-episode, persist state + log to disk, reload; compare a log-aware
                         resume with a naive restart from the beginning
* same_progress_branching  run several policies from one snapshot, so a comparison controls for
                         everything that happened before it

    python -m arlab.replay
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
from pathlib import Path

from .agents import FaultyAgent, ReferenceAgent
from .env import APEnv, Call
from .grader import grade
from .tasks import Task, build

WRITES = {"pay_invoice", "hold_invoice", "request_approval", "update_vendor_bank"}


def state_hash(world: dict) -> str:
    return hashlib.sha256(json.dumps(world, sort_keys=True, default=str).encode()).hexdigest()[:16]


def state_at(record: dict, i: int, world0: dict) -> APEnv:
    """The environment exactly as it was after the first i calls (log included)."""
    env = APEnv.from_world(world0)
    for c in record["calls"][:i]:
        if c["ok"] and c["tool"] in WRITES:
            getattr(env, c["tool"])(**c["args"])
        if c["tool"] == "finish" and c["ok"]:
            env.finished, env.summary = True, c["args"].get("summary", "")
    env.calls = [Call(c["tool"], dict(c["args"]), c["ok"], copy.deepcopy(c["result"])) for c in record["calls"][:i]]
    return env


def snapshots(record: dict, world0: dict) -> list[str]:
    """State hash after every call: the env-snapshot half of a synchronised log."""
    return [state_hash(state_at(record, i, world0).world) for i in range(len(record["calls"]) + 1)]


def branch(record: dict, i: int, world0: dict, task: Task, policy=None, rng_seed: str = "branch") -> dict:
    """Restore state after i calls, let `policy` (default: the reference procedure) finish every
    target invoice still open, then grade. Returns the grade."""
    env = state_at(record, i, world0)
    env.finished = False
    policy = policy or ReferenceAgent()
    rng = random.Random(rng_seed)
    for inv_id in task.expected:
        if env.world["invoices"][inv_id]["status"] == "open":
            policy.process(env, inv_id, rng)
    env.call("finish", {"summary": "resumed"})
    return grade(task, world0, env)


def counterfactual_debug(record: dict, world0: dict, task: Task, strict: bool = False) -> dict | None:
    """Earliest irrecoverable step, or None if the episode already passes."""
    key = "strict_pass" if strict else "pass"
    if record["grade"][key]:
        return None
    n = len(record["calls"])
    last_ok = next((i for i in range(n, -1, -1) if branch(record, i, world0, task)[key]), None)
    if last_ok is None:
        return {"decisive": None, "why": "no prefix can be rescued"}
    k = last_ok  # the call at index k is the first one that cannot be undone
    c = record["calls"][k] if k < n else None
    after = branch(record, k + 1, world0, task) if k < n else None
    return {"decisive": k, "tool": c["tool"] if c else None, "args": c["args"] if c else None,
            "flips_to_pass": True, "still_fails_if_kept": after is not None and not after[key],
            "labels": record["grade"]["labels"]}


def debug_table(records: list[dict]) -> str:
    world0, tasks = build()
    tmap = {t.id: t for t in tasks}
    from collections import Counter
    cnt, pos = Counter(), []
    for r in records:
        d = counterfactual_debug(r, world0, tmap[r["task_id"]])
        if d and d["decisive"] is not None:
            cnt[d["tool"] or "none: nothing wrong was written, work was left open"] += 1
            pos.append(d["decisive"] / max(1, len(r["calls"])))
    rows = ["| Decisive step (tool) | Failing episodes |", "|---|---|"]
    rows += [f"| {t} | {n} |" for t, n in cnt.most_common()]
    if pos:
        rows.append(f"\nMean position of the decisive step: {sum(pos) / len(pos):.0%} of the way through the trajectory")
    return "\n".join(rows)


def interrupt_and_resume(task: Task, world0: dict, cut: int, rng_seed: str = "crash") -> dict:
    """Run the reference agent, crash after `cut` calls, persist, reload, then resume two ways."""
    full = APEnv.from_world(world0)
    ReferenceAgent().run(full, task, random.Random(rng_seed))
    rec = {"calls": [dict(tool=c.tool, args=c.args, ok=c.ok, result=c.result) for c in full.calls]}
    crashed = state_at(rec, cut, world0)
    path = Path(tempfile.mkdtemp()) / "checkpoint.json"
    path.write_text(json.dumps({"world": crashed.world, "calls": rec["calls"][:cut],
                                "state_hash": state_hash(crashed.world)}, default=str))
    saved = json.loads(path.read_text())
    assert state_hash(saved["world"]) == saved["state_hash"], "checkpoint corrupted"
    # Log-aware resume: restore world and log, finish only what is still open.
    g_resume = branch({"calls": saved["calls"]}, len(saved["calls"]), world0, task)
    # Naive restart: rerun the whole task on the persisted world, as if nothing had happened.
    env = APEnv.from_world(saved["world"])
    ReferenceAgent().run(env, task, random.Random(rng_seed))
    return {"cut": cut, "resume": g_resume, "restart_errors": sum(not c.ok for c in env.calls),
            "restart": grade(task, world0, env)}


def same_progress_branching(record: dict, i: int, world0: dict, task: Task, policies: dict) -> dict:
    """Run several policies from one snapshot: differences are due to the policy alone."""
    return {name: branch(record, i, world0, task, p) for name, p in policies.items()}


def main() -> None:
    from .agents import FAULTS
    from .runner import run
    world0, tasks = build()
    tmap = {t.id: t for t in tasks}
    recs = [r for f in FAULTS for r in run(FaultyAgent(f, 0.5), 2)]
    fails = [r for r in recs if not r["grade"]["pass"]]
    print(f"Counterfactual debugging on {len(fails)} failing episodes (every fault at 50%, 2 trials):\n")
    print(debug_table(fails))
    ex = next(r for r in fails if r["category"] == "batch")
    d = counterfactual_debug(ex, world0, tmap[ex["task_id"]])
    print(f"\nexample {ex['task_id']} trial {ex['trial']} labels {ex['grade']['labels']}: decisive step {d['decisive']} "
          f"{d['tool']}({d['args']}); corrected from there -> pass")
    rec = run(ReferenceAgent(), 1)[0]
    h = snapshots(rec, world0)
    print(f"\nsynchronised log for {rec['task_id']}: {len(rec['calls'])} calls, {len(set(h))} distinct states")
    batch = tmap["batch-02"]
    r = interrupt_and_resume(batch, world0, cut=9)
    print(f"crash after 9 calls of batch-02: log-aware resume pass={r['resume']['pass']}; naive restart "
          f"pass={r['restart']['pass']} with {r['restart_errors']} tool errors")


if __name__ == "__main__":
    main()
