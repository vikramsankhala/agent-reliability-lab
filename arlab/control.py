"""Control: when the loop may continue, when it must stop, and how work is divided.

A model decides its next step; the harness decides whether there is a next step. Each control
hooks the loop (Harness.controls) at three points: before a model call, before a tool call,
and after the tool results.

* TokenBudget / TurnBudget: hard limits per episode, so a confused run costs a bounded amount.
* LoopDetector: the same failing call repeated `k` times is blocked, with a message saying so.
* FinishVerifier: a stop hook. `finish` is refused while any invoice in the task is still open
  in the system of record (the harness checks the world, not the model's claim).
* run_subagents: an orchestrator that gives each invoice to a worker with a fresh context and
  collects the results, instead of one long conversation.

    python -m arlab.control            # loops, early stops, budgets and sub-agents
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

from .env import dumps
from .harness import INV_RE, Harness, RunState


class Control:
    def card(self) -> dict:
        return {"control": type(self).__name__, **{k: v for k, v in vars(self).items() if not k.startswith("_")}}

    def reset(self, st: RunState) -> None:
        pass

    def before_model(self, st: RunState) -> bool:
        return False  # True stops the loop

    def before_tool(self, st: RunState, tool: str, args: dict) -> str | None:
        return None  # a string blocks the call and is returned to the model as an error

    def after_tools(self, st: RunState, uses: list[dict], results: list[dict]) -> list[str]:
        return []  # text notes appended to the next user message


@dataclass
class TokenBudget(Control):
    max_tokens: int = 200_000

    def before_model(self, st: RunState) -> bool:
        if st.tokens_in + st.tokens_out >= self.max_tokens:
            st.stop = "budget_exhausted"
            st.note("budget_stop")
            return True
        return False


@dataclass
class TurnBudget(Control):
    max_turns: int = 60

    def before_model(self, st: RunState) -> bool:
        if st.turn >= self.max_turns:
            st.stop = "budget_exhausted"
            st.note("budget_stop")
            return True
        return False


@dataclass
class LoopDetector(Control):
    k: int = 3
    _streak: dict = field(default_factory=dict)

    def reset(self, st: RunState) -> None:
        self._last, self._count = None, 0

    def before_tool(self, st: RunState, tool: str, args: dict) -> str | None:
        key = (tool, dumps(args))
        if key == self._last and self._count >= self.k:
            st.note("loop_blocked", tool=tool)
            return (f"[harness] blocked: you have made this identical call {self._count} times and it failed "
                    "each time. It will not succeed. Choose a different action for this item.")
        return None

    def after_tools(self, st: RunState, uses: list[dict], results: list[dict]) -> list[str]:
        for u, r in zip(uses, results):
            key = (u["name"], dumps(u["input"]))
            if r.get("is_error") and key == self._last:
                self._count += 1
            elif r.get("is_error"):
                self._last, self._count = key, 1
            else:
                self._last, self._count = None, 0
        return []


@dataclass
class FinishVerifier(Control):
    max_rejections: int = 3

    def reset(self, st: RunState) -> None:
        self._rejections = 0

    def before_tool(self, st: RunState, tool: str, args: dict) -> str | None:
        if tool != "finish" or self._rejections >= self.max_rejections:
            return None
        inv = st.env.world["invoices"]
        pending = getattr(st.env, "unsettled", {})
        left = [i for i in INV_RE.findall(st.task.instruction) if inv[i]["status"] == "open" and i not in pending]
        if not left:
            return None
        self._rejections += 1
        st.note("finish_rejected")
        return f"[harness] not finished: {', '.join(left)} still open in the ledger. Process them, then finish."


def run_subagents(harness: Harness, model, env, task, episode: str = "0") -> dict:
    """Orchestrator-worker: one fresh worker conversation per invoice, then a deterministic finish.

    Each worker starts from a one-line instruction, so its context stays short; the cost is the
    system prompt and tool definitions paid again by every worker.
    """
    from .tasks import Task
    total = {"stop": "finished", "crash": "", "turns": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0,
             "seconds": 0.0, "peak_context": 0, "events": {}}
    for k, inv_id in enumerate(INV_RE.findall(task.instruction)):
        sub = Task(f"{task.id}/{inv_id}", task.category, f"Process invoice {inv_id}.", {inv_id: task.expected[inv_id]})
        env.finished = False
        r = harness.run(model, env, sub, f"{episode}/w{k}")
        for f in ("turns", "tokens_in", "tokens_out", "seconds"):
            total[f] += r[f]
        total["cost"] = round(total["cost"] + r["cost"], 4)
        total["peak_context"] = max(total["peak_context"], r["peak_context"])
        if r["stop"] not in ("finished",):
            total["stop"] = r["stop"]
    env.call("finish", {"summary": f"Orchestrator: {len(INV_RE.findall(task.instruction))} workers ran."})
    return total


def experiments(trials: int = 3) -> dict:
    from .context import Compact
    from .harness import SimModel, long_tasks, run_suite, score, summary
    from .env import APEnv
    from .tasks import build
    world, tasks = build()
    out = {}
    stuck = SimModel("sim-stuck", stuck=True)
    nopo = [t for t in tasks if t.category in ("missing_po", "batch")] + long_tasks(tasks)
    out["loops"] = {label: summary(run_suite(h, stuck, nopo, world, 1))
                    for label, h in [("no loop control", Harness("bare")),
                                     ("turn budget 60", Harness("tb", controls=[TurnBudget(60)])),
                                     ("loop detector k=3", Harness("ld", controls=[LoopDetector(3)]))]}
    early = SimModel("sim-early", early_finish=0.25)
    multi = [t for t in tasks if len(t.expected) > 1] + long_tasks(tasks)
    out["finish"] = {label: summary(run_suite(h, early, multi, world, trials))
                     for label, h in [("model decides when it is done", Harness("bare")),
                                      ("finish verifier (stop hook)", Harness("fv", controls=[FinishVerifier()]))]}
    rot = SimModel("sim-rot", rot=0.25)
    longs = long_tasks(tasks)
    sub = []
    for t in longs:
        for k in range(trials):
            env = APEnv.from_world(world)
            r = run_subagents(Harness("worker"), rot, env, t, f"0:{t.id}:{k}")
            sub.append({**score(t, world, env, r), "trial": k})
    out["subagents"] = {"one conversation": summary(run_suite(Harness("one"), rot, longs, world, trials)),
                        "one conversation + compaction": summary(run_suite(Harness("c", context=Compact(trigger=3000)), rot,
                                                                           longs, world, trials)),
                        "orchestrator + one worker per invoice": summary(sub)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args(argv)
    r = experiments(a.trials)
    print("1. Loops. A model that repeats a call after a permanent 'not found' error (missing-PO, batch")
    print("   and long-batch tasks).\n")
    for label, s in r["loops"].items():
        print(f"   {label:40} pass {s['pass']:.3f}  tokens/episode {s['tokens_per_episode']:>7}  labels {s['labels']}")
    print("\n2. Stopping early. A model that, after each invoice, calls finish with probability 0.25.\n")
    for label, s in r["finish"].items():
        print(f"   {label:40} pass {s['pass']:.3f}  labels {s['labels']}")
    print("\n3. Sub-agents. Long batches, a model with context rot.\n")
    for label, s in r["subagents"].items():
        print(f"   {label:40} pass {s['pass']:.3f}  critical {s['critical']:.3f}  tokens/episode {s['tokens_per_episode']:>7}")
    print("\nA budget only caps the damage of a loop; a detector ends it and tells the model why. The stop")
    print("hook checks the system of record, so a premature finish costs one extra turn instead of an open")
    print("invoice. Workers with fresh contexts avoid rot by never letting one conversation grow long.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
