"""Run agents on the benchmark and write one JSON line per episode.

    python -m arlab.runner --agent reference --trials 4
    python -m arlab.runner --agent faulty:skip_duplicate_check:0.5 --trials 8 --guard
    python -m arlab.runner --agent claude:claude-opus-5-5:medium --trials 4 --tasks batch,injection
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

from .agents import Agent, make_agent
from .env import APEnv
from .grader import grade
from .guard import GuardedEnv
from .tasks import Task, build, split


def env_class(guard) -> type[APEnv]:
    """guard: False (none), True (all rules), or an iterable of rule names (see guard.RULES)."""
    if guard is True:
        return GuardedEnv
    if not guard:
        return APEnv
    return GuardedEnv.with_rules(guard)


def guard_tag(guard) -> bool | list[str]:
    return guard if isinstance(guard, bool) else sorted(guard)


def run_episode(agent: Agent, task: Task, world: dict, trial: int, seed: int = 0, guard=False) -> dict:
    env = env_class(guard).from_world(world)
    rng = random.Random(f"{seed}:{task.id}:{trial}")
    meta = agent.run(env, task, rng) or {}
    g = grade(task, world, env)
    return {"agent": agent.name, "guard": guard_tag(guard), "task_id": task.id, "category": task.category,
            "trial": trial, "grade": g, "meta": meta,
            "calls": [asdict(c) for c in env.calls],
            "final": {i: {k: env.world["invoices"][i].get(k) for k in ("status", "paid_amount", "hold_reason")}
                      for i in task.expected}}


def run(agent: Agent, trials: int, guard=False, categories: set[str] | None = None,
        seed: int = 0, split_name: str = "all") -> list[dict]:
    world, tasks = build()
    if split_name != "all":
        tasks = split(tasks)[split_name]
    tasks = [t for t in tasks if not categories or t.category in categories]
    return [run_episode(agent, t, world, k, seed, guard) for t in tasks for k in range(trials)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="reference")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--tasks", default="", help="comma-separated categories")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="base", help="system prompt variant: base | checklist")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"],
                    help="dev/test split (tasks.split): tune on dev, report on test once")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    recs = run(make_agent(a.agent, a.prompt), a.trials, a.guard, set(filter(None, a.tasks.split(","))), a.seed, a.split)
    tag = (f"{a.agent.replace(':', '_')}{'_' + a.prompt if a.prompt != 'base' else ''}"
           f"{'_guard' if a.guard else ''}{'_' + a.split if a.split != 'all' else ''}")
    out = Path(a.out or f"runs/{tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, default=str) + "\n" for r in recs))
    from .report import summary_table
    print(summary_table(recs))
    print(f"\nwrote {len(recs)} episodes to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
