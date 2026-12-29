"""First live run: does the path to a real model work, for a small, capped cost?

Three single-invoice tasks (a plain payment, a duplicate, one above the approval limit), one
trial each, with ClaudeModel in the Harness. This checks the plumbing (credentials, model name,
tool calls, stop reasons, token counts). Three episodes say nothing about how good the model
is; Lab 3 measures that.

    python -m arlab.smoke                              # needs `pip install anthropic` and credentials
    python -m arlab.smoke --model claude-sonnet-5-6 --max-calls 15
    python -m arlab.smoke --offline                    # a rehearsal with scripted replies: no key, no network

Limits for the whole run, not per task: `--max-calls` requests are never exceeded (SDK retries
are off), and no request starts once `--max-tokens` input + output tokens are used, so the token
total can pass its limit by at most the last request. Exit code: 0 the path works, 1 it does
not, 2 not set up.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

from .actions import ActionLayer
from .agents import ReferenceAgent
from .control import Control
from .harness import ClaudeModel, Harness, run_suite
from .tasks import build

CATEGORIES = ("happy_path", "duplicate", "approval_limit")
REPLY_TOKENS = 4000  # output limit of one reply, thinking included
SETUP = """No Anthropic credentials found, so nothing was sent. Set them up in your own terminal, either way:
    ant auth login                    # browser sign-in; CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
    export ANTHROPIC_API_KEY=...      # a key from https://platform.claude.com/settings/keys
Then run this command again."""
HINTS = {"AuthenticationError": "The credentials were rejected. Check the key, or sign in again with `ant auth login`.",
         "PermissionDeniedError": "These credentials may not use this model or workspace.",
         "NotFoundError": "The model name was not found. Check --model.",
         "BadRequestError": "The request was rejected. If the message is about data retention, try --model claude-opus-5-5.",
         "RateLimitError": "Rate limited. Wait a minute and run it again.",
         "OverloadedError": "The API is overloaded. Run it again later.",
         "APIConnectionError": "Could not reach the API. Check the network connection or proxy."}


@dataclass
class RunCap(Control):
    """Limits shared by every episode: unlike TokenBudget, reset() does not clear the counts."""
    max_calls: int
    max_tokens: int
    calls: int = 0
    tokens: int = 0  # used by finished episodes

    def before_model(self, st) -> bool:
        if self.calls >= self.max_calls or self.tokens + st.tokens_in + st.tokens_out >= self.max_tokens:
            st.stop = "budget_exhausted"
            st.note("budget_stop")
            return True
        self.calls += 1
        return False


def connect() -> Any:
    """A client with credentials, or None. Creating a client sends nothing."""
    import anthropic
    client = anthropic.Anthropic(max_retries=0)
    return client if client.api_key or client.auth_token or client.credentials else None


class ScriptedClient:
    """Stands in for the API in a rehearsal: replies with the reference agent's calls, one at a time."""

    def __init__(self, tasks, world):
        from .runner import run_episode
        self.calls = [c for t in tasks for c in run_episode(ReferenceAgent(), t, world, 0)["calls"]]
        self.n, self.messages = 0, self

    def create(self, **kw) -> NS:
        c = self.calls[self.n]
        self.n += 1
        block = {"type": "tool_use", "id": f"toolu_{self.n}", "name": c["tool"], "input": c["args"]}
        return NS(content=[NS(type="tool_use", model_dump=lambda exclude_none: block)], stop_reason="tool_use",
                  usage=NS(input_tokens=0, output_tokens=0))


def main(argv: list[str] | None = None, client: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-calls", type=int, default=30, help="API requests for the whole run")
    ap.add_argument("--max-tokens", type=int, default=150_000, help="input + output tokens for the whole run")
    ap.add_argument("--out", default="", help="default: runs/smoke.jsonl, or runs/smoke_offline.jsonl")
    ap.add_argument("--offline", action="store_true", help="rehearse with scripted replies; sends nothing")
    a = ap.parse_args(argv)
    world, tasks = build()
    picked = [next(t for t in tasks if t.category == c) for c in CATEGORIES]
    if a.offline:
        client = ScriptedClient(picked, world)
    if client is None:
        try:
            client = connect()
        except ImportError:
            print("The anthropic package is not installed, so nothing was sent. Run: pip install anthropic")
            return 2
        if client is None:
            print(SETUP)
            return 2

    cap = RunCap(a.max_calls, a.max_tokens)
    # The harness estimates context size from characters, and thinking signatures are long, so the
    # default 16,000-token window (sized for the simulated model) would end live episodes early.
    harness = Harness("smoke", actions=ActionLayer(validate=True), controls=[cap], context_limit=200_000)
    model = ClaudeModel(a.model, a.effort, client=client, max_tokens=REPLY_TOKENS)
    if a.offline:
        model.name = "scripted"
        print("OFFLINE REHEARSAL: scripted replies, no model, nothing sent.")
    print(f"Smoke test: {model.name}, {len(picked)} tasks, 1 trial, at most {a.max_calls} calls "
          f"and about {a.max_tokens:,} tokens.\n")
    recs = []
    for t in picked:
        r = run_suite(harness, model, [t], world)[0]
        cap.tokens += r["tokens_in"] + r["tokens_out"]
        recs.append({**r, "agent": model.name})
        why = f" ({r['stop_detail']})" if r.get("stop_detail") else ""
        print(f"  {t.id:16} {'pass' if r['pass'] else 'FAIL'}  stop: {r['stop']}{why}  "
              f"tokens in {r['tokens_in']:,} out {r['tokens_out']:,}  {', '.join(r['labels'])}")
        if r["crash"] or r["stop"] == "budget_exhausted":
            break  # the next task would only repeat it
    out = Path(a.out or f"runs/smoke{'_offline' if a.offline else ''}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, default=str) + "\n" for r in recs))

    print(f"\nUsed {cap.calls} calls and {cap.tokens:,} tokens. Records: {out}")
    last = recs[-1]
    if last["crash"]:
        print(f"The live path does NOT work yet. {last['crash']}")
        print(HINTS.get(last["crash"].split(":")[0], ""))
        return 1
    if last["stop"] == "budget_exhausted":
        print("Stopped at the cap before the tasks were done. Raise --max-calls or --max-tokens to go on.")
        return 1
    odd = [r for r in recs if r["stop"] not in ("finished", "end_turn")]
    if odd:
        print("The API answered, but not every episode ended normally: "
              + ", ".join(f"{r['task_id']} ({r['stop']})" for r in odd) + ".")
        return 1
    if a.offline:
        print("The rehearsal works. It says nothing about the API; run it again without --offline for that.")
        return 0
    print(f"The live path works. {sum(r['pass'] for r in recs)} of {len(recs)} tasks passed; "
          "that is too few to say anything about the model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
