"""Context engineering: which part of the history the model sees on each turn.

A long task outgrows any context window, and well before it does, a long context makes a
model less careful (simulated here as context rot, an assumption: see SimModel). The harness
has to choose what to keep. Every strategy below runs only once the context passes `trigger`
tokens; below that the model sees everything.

* Full: send everything. Fails when the request passes the window, and rots before that.
* Window: keep the last `keep` messages. `pin_task` decides whether the original task survives.
* ClearToolResults: keep every call, but blank the content of all but the last `keep` results.
* Compact: replace old history with a note. With `source="ledger"` the note is built from the
  state the harness tracked itself (what was paid, held or escalated); with `source="summary"`
  it imitates a model-written summary that drops each item with probability `loss`.

    python -m arlab.context            # strategies on long batches: pass rate, tokens, failure labels
"""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass

from .harness import INV_RE, ntokens

CLEARED = "[cleared by harness: re-run the tool if you need this]"


def _size(messages: list[dict]) -> int:
    return ntokens(messages)


def _tail(messages: list[dict], keep: int) -> list[dict]:
    """The last `keep` messages, starting at an assistant turn so every tool result keeps its call."""
    tail = messages[-keep:] if keep < len(messages) else messages[1:]
    while tail and tail[0]["role"] != "assistant":
        tail = tail[1:]
    return tail


@dataclass
class Full:
    def card(self) -> dict:
        return {"strategy": "full"}

    def apply(self, messages: list[dict], st) -> list[dict]:
        return messages


@dataclass
class Window:
    trigger: int = 5000
    keep: int = 12
    pin_task: bool = False

    def card(self) -> dict:
        return {"strategy": "window", "trigger": self.trigger, "keep": self.keep, "pin_task": self.pin_task}

    def apply(self, messages: list[dict], st) -> list[dict]:
        if _size(messages) <= self.trigger:
            return messages
        st.note("window")
        head = st.task.instruction if self.pin_task else "Continue with the task."
        return [{"role": "user", "content": [{"type": "text", "text": head}]}] + _tail(messages, self.keep)


@dataclass
class ClearToolResults:
    trigger: int = 5000
    keep: int = 6

    def card(self) -> dict:
        return {"strategy": "clear_tool_results", "trigger": self.trigger, "keep": self.keep}

    def apply(self, messages: list[dict], st) -> list[dict]:
        if _size(messages) <= self.trigger:
            return messages
        st.note("clear")
        idx = [(m, b) for m, msg in enumerate(messages) for b, blk in enumerate(msg["content"])
               if isinstance(msg["content"], list) and blk["type"] == "tool_result"]
        out = [dict(m, content=list(m["content"])) if isinstance(m["content"], list) else m for m in messages]
        for m, b in idx[:-self.keep] if self.keep else idx:
            out[m]["content"][b] = dict(out[m]["content"][b], content=CLEARED)
        return out


@dataclass
class Compact:
    trigger: int = 5000
    keep: int = 6
    source: str = "ledger"  # "ledger" (harness state) or "summary" (lossy, model-written)
    loss: float = 0.0

    def card(self) -> dict:
        return {"strategy": "compact", "trigger": self.trigger, "keep": self.keep, "source": self.source,
                "loss": self.loss}

    def apply(self, messages: list[dict], st) -> list[dict]:
        if _size(messages) <= self.trigger:
            return messages
        st.note("compact")
        ids = INV_RE.findall(st.task.instruction)
        done = dict(st.ledger)
        left = [i for i in ids if i not in done]
        if self.source == "summary":  # a summary is prose written by a model: it can drop things
            rng = random.Random(f"summary:{st.episode}:{st.turn}")
            done = {i: a for i, a in done.items() if rng.random() >= self.loss}
            left = [i for i in left if rng.random() >= self.loss]
            head = "Summary of the work so far."
        else:
            head = f"Task: {st.task.instruction}"
        note = "\n".join([f"[harness] The earlier conversation was compacted. {head}",
                          "DONE: " + ", ".join(f"{i} ({a})" for i, a in done.items()),
                          "REMAINING: " + ", ".join(left)])
        return [{"role": "user", "content": [{"type": "text", "text": note}]}] + _tail(messages, self.keep)


def experiments(trials: int = 4) -> dict:
    from .harness import Harness, SimModel, long_tasks, run_suite, summary
    from .tasks import build
    world, tasks = build()
    longs = long_tasks(tasks, 14) + long_tasks(tasks, 9)  # 2 batches of 14 invoices, 3 of 9
    model = SimModel("sim-rot", rot=0.3, comfort=3000)
    rows = [("full history", Full()),
            ("window, task dropped", Window(trigger=3000, keep=6)),
            ("window, task pinned", Window(trigger=3000, keep=6, pin_task=True)),
            ("clear old tool results", ClearToolResults(trigger=3000, keep=6)),
            ("compact: model-written summary", Compact(trigger=3000, keep=6, source="summary", loss=0.1)),
            ("compact: harness ledger", Compact(trigger=3000, keep=6, source="ledger"))]
    out = {}
    for label, strat in rows:
        h = Harness(label, context=strat, context_limit=8000)
        recs = run_suite(h, model, longs, world, trials)
        out[label] = {**summary(recs), "peak_context": max(r["peak_context"] for r in recs)}
    clean = SimModel("sim-no-rot", rot=0.0)
    out["_no_rot_full"] = summary(run_suite(Harness("full", context=Full(), context_limit=8000), clean, longs, world, trials))
    out["_no_rot_full"]["peak_context"] = 0
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=4)
    a = ap.parse_args(argv)
    r = experiments(a.trials)
    print("Long batches (2 of 14 invoices, 3 of 9). Window 8,000 tokens; strategies start at 3,000.")
    print("Simulated model with context rot (assumed): checks start slipping past 3,000 tokens.\n")
    print(f"   {'strategy':34} {'pass':>5} {'crit':>5} {'peak ctx':>8} {'tokens/ep':>9}  top labels")
    for label, s in r.items():
        if label.startswith("_"):
            continue
        labels = ", ".join(f"{k} {v}" for k, v in list(s["labels"].items())[:3])
        print(f"   {label:34} {s['pass']:.3f} {s['critical']:.3f} {s['peak_context']:>8} {s['tokens_per_episode']:>9}  {labels}")
    n = r["_no_rot_full"]
    print(f"\n   Control: the same tasks, full history, a model WITHOUT rot: pass {n['pass']:.3f}, labels {n['labels']}")
    print("\nFull history fails twice: rot makes the model skip checks, and the 14-invoice batches overflow")
    print("the window (the control row shows the overflow without rot). A window that drops the task loses the")
    print("work. Clearing results saves little here, because calls and reasoning, not results, fill the context.")
    print("Pinning the task works but re-reads finished invoices; compaction from the harness ledger gets the")
    print("same pass rate with fewer tokens, and a model-written summary that drops items leaves invoices open.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
