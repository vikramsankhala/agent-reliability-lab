"""Observability for the harness: traces, and record/replay of model calls.

* Tracer records one event per model call, tool call and harness decision, with simulated
  time and tokens, in the shape of OpenTelemetry spans (episode > turn > model | tool). From
  the trace come the numbers a dashboard needs: where time goes, retry and error rates,
  tokens per invoice.
* RecordingModel saves every request and response to a cassette. ReplayModel answers from the
  cassette, so a harness change can be regression-tested without calling a model, and it
  reports the first turn at which the harness sent the model something different. Replay is
  how you know whether a harness change touched what the model saw (replay.py, Chapter 12,
  replayed an agent's trajectory; this replays the model under a new harness).

    python -m arlab.trace              # a trace timeline, trace metrics, and replay of three harness changes
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .harness import Harness, Turn, ntokens


class Tracer:
    def __init__(self):
        self.spans: list[dict] = []

    def event(self, st, kind: str, name: str, **kw) -> None:
        self.spans.append({"episode": st.episode, "task": st.task.id, "turn": st.turn, "t": round(st.clock, 3),
                           "kind": kind, "name": name, **kw})

    def jsonl(self) -> str:
        return "\n".join(json.dumps(s, sort_keys=True) for s in self.spans)

    def timeline(self, episode: str, limit: int = 14) -> list[str]:
        rows = [s for s in self.spans if s["episode"] == episode][:limit]
        out = []
        for s in rows:
            extra = (f"in {s.get('tokens_in', 0):>5} out {s.get('tokens_out', 0):>3}" if s["kind"] == "model"
                     else ("ok" if s.get("ok") else f"ERROR {s.get('note', '')}"))
            out.append(f"t={s['t']:7.2f}s  turn {s['turn']:>2}  {s['kind']:7} {s['name']:20} {extra}")
        return out

    def metrics(self) -> dict:
        tools = [s for s in self.spans if s["kind"] == "tool"]
        models = [s for s in self.spans if s["kind"] == "model"]
        by_ep = defaultdict(list)
        for s in self.spans:
            by_ep[s["episode"]].append(s)
        tool_time = sum(s.get("seconds", 0) for s in tools)
        model_time = sum(0.4 + 0.02 * s.get("tokens_out", 0) + 0.0002 * s.get("tokens_in", 0) for s in models)
        def code(n: str) -> str:
            return next((c for c in ("503", "504", "not found", "invalid", "denied", "not open") if c in n), "other")
        errs = Counter(code(s.get("note", "")) for s in tools if not s.get("ok"))
        return {"episodes": len(by_ep), "model_calls": len(models), "tool_calls": len(tools),
                "tool_error_rate": round(sum(not s.get("ok") for s in tools) / max(1, len(tools)), 3),
                "errors_by_code": dict(errs.most_common(4)),
                "share_of_time_in_tools": round(tool_time / max(1e-9, tool_time + model_time), 3),
                "input_tokens_per_model_call": round(sum(s.get("tokens_in", 0) for s in models) / max(1, len(models))),
                "harness_interventions": sum(s["kind"] == "harness" for s in self.spans)}


def request_key(system: str, messages: list[dict], tools: list[dict]) -> str:
    return hashlib.sha256(json.dumps([system, messages, tools], sort_keys=True, default=str).encode()).hexdigest()


class RecordingModel:
    def __init__(self, model):
        self.model, self.name = model, model.name
        self.cassette: dict[str, list[dict]] = {}

    def start(self, episode: str) -> None:
        self.ep = episode
        self.cassette[episode] = []
        self.model.start(episode)

    def respond(self, system, messages, tools) -> Turn:
        t = self.model.respond(system, messages, tools)
        self.cassette[self.ep].append({"key": request_key(system, messages, tools), "messages": copy.deepcopy(messages),
                                       "turn": {"content": t.content, "stop_reason": t.stop_reason, "usage": t.usage,
                                                "detail": t.detail}})
        return t


class Divergence(Exception):
    def __init__(self, episode: str, turn: int, where: str):
        super().__init__(f"{episode}: request differs at turn {turn} ({where})")
        self.episode, self.turn, self.where = episode, turn, where


def first_difference(old: list[dict], new: list[dict]) -> str:
    for k, (a, b) in enumerate(zip(old, new)):
        if a != b:
            return f"message {k} ({a['role']})"
    return f"length {len(old)} -> {len(new)}"


class ReplayModel:
    """Answers from a cassette. No model is called; a request it has not seen raises Divergence."""

    def __init__(self, cassette: dict[str, list[dict]], name: str = "replay"):
        self.cassette, self.name = cassette, name
        self.calls = 0

    def start(self, episode: str) -> None:
        self.ep, self.k = episode, 0

    def respond(self, system, messages, tools) -> Turn:
        tape = self.cassette.get(self.ep, [])
        if self.k >= len(tape):
            raise Divergence(self.ep, self.k, "past the end of the recording")
        rec = tape[self.k]
        if rec["key"] != request_key(system, messages, tools):
            where = "system prompt" if messages == rec["messages"] else first_difference(rec["messages"], messages)
            raise Divergence(self.ep, self.k, where)
        self.k += 1
        self.calls += 1
        t = rec["turn"]
        return Turn(t["content"], t["stop_reason"], t["usage"], t.get("detail", ""))


def replay_check(harness: Harness, cassette: dict, tasks, world) -> dict:
    """Run a harness against a recording: how many episodes replay exactly, and where others diverge."""
    from .env import APEnv
    rm = ReplayModel(cassette)
    same, diverged = 0, []
    for t in tasks:
        ep = f"0:{t.id}:0"
        env = APEnv.from_world(world)
        rm.start(ep)
        try:
            # Harness.run catches exceptions as harness crashes; replay wants the reason, so call parts directly.
            r = harness.run(rm, env, t, ep)
            if r["crash"].startswith("Divergence"):
                diverged.append((t.id, r["crash"].split(": ", 1)[1]))
            else:
                same += 1
        except Divergence as d:
            diverged.append((t.id, str(d)))
    return {"replayed_exactly": same, "diverged": len(diverged), "examples": diverged[:3], "model_calls": rm.calls}


def experiments() -> dict:
    from .actions import ActionLayer
    from .context import Compact
    from .control import FinishVerifier, LoopDetector
    from .env import APEnv, POLICY
    from .harness import SimModel, long_tasks, run_suite, summary
    from .tasks import build
    world, tasks = build()
    suite = tasks + long_tasks(tasks)
    tracer = Tracer()
    base = Harness("base", actions=ActionLayer(validate=True), context=Compact(trigger=5000),
                   controls=[LoopDetector(3), FinishVerifier()], tracer=tracer)
    rec = RecordingModel(SimModel("sim", early_finish=0.05, arg_noise=0.05))
    recs = run_suite(base, rec, suite, world, 1)
    base.tracer = None
    out = {"recorded": summary(recs), "trace_metrics": tracer.metrics(),
           "timeline": tracer.timeline("0:batch-02:0"), "spans": len(tracer.spans)}
    changes = {
        "same harness (control)": base,
        "new loop-detector threshold (k=5)": Harness("k5", actions=base.actions, context=base.context,
                                                     controls=[LoopDetector(5), FinishVerifier()]),
        "compaction trigger 5,000 -> 4,000 tokens": Harness("c4", actions=base.actions, context=Compact(trigger=4000),
                                                         controls=base.controls),
        "one sentence added to the system prompt": Harness("p", system=POLICY + "\nBe concise.", actions=base.actions,
                                                           context=base.context, controls=base.controls),
    }
    out["replay"] = {label: replay_check(h, rec.cassette, suite, world) for label, h in changes.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    r = experiments()
    print(f"Recorded {r['recorded']['episodes']} episodes ({r['spans']} trace events). One batch task's trace:\n")
    for line in r["timeline"]:
        print("   " + line)
    print("\nTrace metrics:")
    for k, v in r["trace_metrics"].items():
        print(f"   {k:30} {v}")
    print("\nReplaying the recording under changed harnesses (no model calls):\n")
    for label, s in r["replay"].items():
        ex = f"  e.g. {s['examples'][0][1]}" if s["examples"] else ""
        print(f"   {label:42} exact {s['replayed_exactly']:>2}  diverged {s['diverged']:>2}{ex}")
    print("\nA change that never alters a request replays exactly (the loop threshold, because no recorded episode")
    print("repeated a failing call): it can ship without new model runs, for these episodes.")
    print("A change that alters what the model sees diverges, and replay names the")
    print("turn and message where it did, so you know which episodes need a fresh evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
