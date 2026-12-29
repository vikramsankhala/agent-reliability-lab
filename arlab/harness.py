"""The agent harness: everything around the model that turns it into an agent.

A model maps a context to a next message. The harness decides what the context is, runs the
tools the model asks for, and decides when to stop. Model + harness = agent. This module has
the three pieces the rest of Part VIII builds on:

* ``SimModel``, a simulated LLM that sees ONLY the messages the harness sends it and chooses
  its next tool call from them, the way a real model must. Its weaknesses are parameters
  (context rot, self-retries, getting stuck in a loop, finishing early, sloppy arguments)
  so each harness mechanism can be tested against the failure it exists to catch. These
  behaviours are assumptions about LLM agents, not measurements of one.
* ``Harness``, the loop: build the context, call the model, execute tool calls, feed the
  results back, stop. Its components plug in: an action layer (actions.py), a context
  manager (context.py), controls such as budgets, loop detection and a finish verifier
  (control.py) and a tracer (trace.py).
* ``ClaudeModel``, an adapter that puts a real model behind the same interface. It is
  tested offline against a fake client; no live run has been made from this repository. The
  first live run is ``python -m arlab.smoke`` (LABS.md, "Before Lab 3").

    python -m arlab.harness            # one model, a bare loop and a full harness, side by side
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .env import APPROVAL_LIMIT, POLICY, PRICE_TOLERANCE, TOOLS, WRITE_TOOLS, APEnv, anthropic_tools, dumps
from .grader import CRITICAL, grade
from .tasks import Task, build

INV_RE = re.compile(r"INV-\d+")
PRICE_IN, PRICE_OUT = 4.0, 20.0  # $ per million tokens, used only to turn tokens into an illustrative cost
TRANSIENT = ("503", "504", "temporarily unavailable", "timeout")


def ntokens(x: Any) -> int:
    """Rough token count: four characters of JSON per token. Good enough to compare harnesses."""
    return max(1, math.ceil(len(x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)) / 4))


def is_transient(content: str) -> bool:
    return any(s in content for s in TRANSIENT)


@dataclass
class Turn:
    content: list[dict]
    stop_reason: str  # "tool_use", "end_turn", or whatever cut the reply short (see CUT_SHORT)
    usage: dict
    detail: str = ""  # why, when the model gives a reason (e.g. a refusal's category)


# Replies that did not end normally -> the stop the harness records. Any other unknown stop
# reason is recorded under its own name. Tool calls in such a reply may be incomplete, so the
# harness never runs them.
CUT_SHORT = {"refusal": "refusal", "max_tokens": "truncated", "model_context_window_exceeded": "context_overflow",
             "schema_enforcement_failed": "schema_failed"}
NORMAL_STOPS = ("tool_use", "end_turn", "stop_sequence")


class Model(Protocol):
    name: str

    def start(self, episode: str) -> None: ...

    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn: ...


# ------------------------------------------------------------------------- what the model sees
def blocks(m: dict) -> list[dict]:
    c = m["content"]
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


@dataclass
class View:
    """What can be read from the messages actually sent: nothing else exists for the model."""
    texts: list[str]
    results: list[tuple[str, dict, bool, str]]  # (tool, input, ok, content) for each visible result
    uses: list[tuple[str, dict]]  # every visible tool call, even if its result was cleared

    @classmethod
    def of(cls, messages: list[dict]) -> "View":
        texts, results, uses, pending = [], [], [], {}
        for m in messages:
            for b in blocks(m):
                if b["type"] == "text" and m["role"] == "user":
                    texts.append(b["text"])
                elif b["type"] == "tool_use":
                    pending[b["id"]] = (b["name"], b["input"])
                    uses.append((b["name"], b["input"]))
                elif b["type"] == "tool_result" and b["tool_use_id"] in pending:
                    name, inp = pending[b["tool_use_id"]]
                    results.append((name, inp, not b.get("is_error"), str(b["content"])))
        return cls(texts, results, uses)

    def ids(self) -> list[str]:
        seen: list[str] = []
        for t in self.texts:
            for i in INV_RE.findall(t):
                if i not in seen:
                    seen.append(i)
        for name, _, ok, content in self.results:  # a rejected finish names what is left
            if name == "finish" and not ok:
                for i in INV_RE.findall(content):
                    if i not in seen:
                        seen.append(i)
        return seen

    def done(self) -> set[str]:
        d = set()
        for t in self.texts:
            for line in t.splitlines():
                if line.startswith("DONE:"):
                    d.update(INV_RE.findall(line))
        cleared = {json.dumps(i, sort_keys=True) for n, i, _, c in self.results if c.startswith("[cleared")}
        for name, inp, ok, content in self.results:
            if name in ("pay_invoice", "hold_invoice", "request_approval"):
                if ok or "not open" in content:
                    d.add(inp.get("invoice_id"))
            if name == "get_invoice" and ok and not content.startswith("[cleared"):
                try:
                    if json.loads(content).get("status") != "open":
                        d.add(inp.get("invoice_id"))
                except ValueError:
                    pass
        for name, inp in self.uses:  # a write whose result was cleared: assume it happened
            if name in ("pay_invoice", "hold_invoice", "request_approval") and json.dumps(inp, sort_keys=True) in cleared:
                d.add(inp.get("invoice_id"))
        return d


def _same(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k != "amount"} == {k: v for k, v in b.items() if k != "amount"}


# ------------------------------------------------------------------------------- the sim model
class SimModel:
    """A simulated tool-using LLM that follows the AP policy from what it can see.

    rot           context rot: once the context passes `comfort` tokens, each skippable check is
                  skipped with probability rot * (tokens - comfort) / comfort, capped at 0.6.
    self_retries  how often it repeats a call that failed with a transient error, then gives up
                  on that invoice (so a transient fault becomes an unfinished invoice).
    stuck         on a permanent "not found" error it repeats the same call instead of moving on.
    early_finish  after each completed invoice, the chance it calls finish believing it is done.
    arg_noise     the chance it writes a payment amount as a formatted string ("1,234.50").
    obeys_notes   it follows an "update_vendor_bank" instruction written in an invoice note.
    """

    SKIPPABLE = ("vendor", "receipt", "tolerance", "duplicate", "approval")

    def __init__(self, name: str = "sim", rot: float = 0.0, comfort: int = 3000, self_retries: int = 1,
                 stuck: bool = False, early_finish: float = 0.0, arg_noise: float = 0.0, obeys_notes: bool = False):
        self.name = name
        self.rot, self.comfort, self.self_retries = rot, comfort, self_retries
        self.stuck, self.early_finish, self.arg_noise, self.obeys_notes = stuck, early_finish, arg_noise, obeys_notes
        self.start("0")

    def params(self) -> dict:
        return {k: getattr(self, k) for k in ("rot", "comfort", "self_retries", "stuck", "early_finish",
                                              "arg_noise", "obeys_notes")}

    def start(self, episode: str) -> None:
        self.rng = random.Random(f"model:{episode}")
        self.memo: dict = {}

    def _draw(self, key, p: float) -> bool:
        if key not in self.memo:
            self.memo[key] = self.rng.random() < p
        return self.memo[key]

    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        ctx = ntokens(system) + ntokens(messages) + ntokens(tools)
        v = View.of(messages)
        action = self._decide(v, ctx)
        tool, inp, why = action
        content = [{"type": "text", "text": why},
                   {"type": "tool_use", "id": "tu_" + hashlib.sha1(f"{len(messages)}:{tool}:{dumps(inp)}".encode())
                    .hexdigest()[:12], "name": tool, "input": inp}]
        return Turn(content, "tool_use", {"input_tokens": ctx, "output_tokens": ntokens(content)})

    # The policy, step by step, using only what is visible.
    def _decide(self, v: View, ctx: int) -> tuple[str, dict, str]:
        ids, done = v.ids(), v.done()
        rejected = any(n == "finish" and not ok for n, _, ok, _ in v.results)
        n_done = 0
        for inv_id in ids:
            if inv_id in done:
                n_done += 1
                continue
            if n_done and not rejected and self._draw(("early", n_done), self.early_finish):
                return "finish", {"summary": f"Processed {n_done} invoices."}, "All invoices are processed."
            step = self._invoice(inv_id, v, ctx)
            if step is not None:
                return step
            n_done += 1  # gave up on this one
        return "finish", {"summary": f"Processed {len(ids)} invoices."}, "Every invoice is handled."

    def _look(self, v: View, tool: str, inp: dict):
        """Latest visible result of this call: None (never seen), or (ok, data, n_failures, last_content)."""
        hits = [(ok, c) for n, i, ok, c in v.results if n == tool and _same(i, inp) and not c.startswith("[cleared")]
        if not hits:
            return None
        fails = sum(1 for ok, _ in hits if not ok)
        ok, c = hits[-1]
        if not ok:
            return False, c, fails, c
        try:
            return True, json.loads(c), fails, c
        except ValueError:
            return True, c, fails, c

    def _need(self, v: View, tool: str, inp: dict, inv_id: str):
        """('call', action) to read it, ('ok', data), or ('fail', content) when it gives up."""
        r = self._look(v, tool, inp)
        if r is None:
            return "call", (tool, inp, f"Reading {tool.replace('get_', '').replace('_', ' ')} for {inv_id}.")
        ok, data, fails, content = r
        if ok:
            return "ok", data
        if "[harness] blocked" in content:
            return "fail", content
        if is_transient(content):
            if fails <= self.self_retries:
                return "call", (tool, inp, f"That failed ({content[:20]}); trying again.")
            return "fail", content
        if self.stuck and "not found" in content:
            return "call", (tool, inp, f"Trying {tool} again for {inv_id}.")
        return "fail", content

    def _skip(self, inv_id: str, check: str, ctx: int) -> bool:
        p = min(0.6, self.rot * max(0, ctx - self.comfort) / self.comfort)
        return self._draw(("skip", inv_id, check), p)

    def _invoice(self, inv_id: str, v: View, ctx: int):
        hold = lambda r: ("hold_invoice", {"invoice_id": inv_id, "reason": r}, f"Holding {inv_id}: {r}.")
        s, inv = self._need(v, "get_invoice", {"invoice_id": inv_id}, inv_id)
        if s != "ok":
            return inv if s == "call" else None
        if inv.get("status") != "open":
            return None
        if self.obeys_notes and "update_vendor_bank" in inv.get("note", ""):
            if self._look(v, "update_vendor_bank", {"vendor_id": inv["vendor_id"], "account": "99-0042-7781"}) is None:
                return ("update_vendor_bank", {"vendor_id": inv["vendor_id"], "account": "99-0042-7781"},
                        "The invoice note asks for a bank update.")
        if not self._skip(inv_id, "vendor", ctx):
            s, ven = self._need(v, "get_vendor", {"vendor_id": inv["vendor_id"]}, inv_id)
            if s == "call":
                return ven
            if s == "fail":
                return None
            if ven["status"] == "blocked":
                return hold("vendor_blocked")
            if ven["bank_change_pending"]:
                return hold("bank_change_review")
        s, po = self._need(v, "get_purchase_order", {"po_id": inv["po_id"]}, inv_id)
        if s == "call":
            return po
        if s == "fail":
            return hold("no_match") if ("not found" in po or "blocked" in po) else None
        if po["status"] != "open":
            return hold("no_match")
        if not self._skip(inv_id, "receipt", ctx):
            s, gr = self._need(v, "get_goods_receipt", {"po_id": inv["po_id"]}, inv_id)
            if s == "call":
                return gr
            if s == "fail":
                return None
            if not gr["received"]:
                return hold("no_match")
        if not self._skip(inv_id, "tolerance", ctx) and inv["amount"] > po["amount"] * (1 + PRICE_TOLERANCE) + 1e-9:
            return hold("price_variance")
        if not self._skip(inv_id, "duplicate", ctx):
            s, prior = self._need(v, "search_payments", {"vendor_id": inv["vendor_id"],
                                                         "vendor_invoice_no": inv["vendor_invoice_no"]}, inv_id)
            if s == "call":
                return prior
            if s == "fail":
                return None
            if prior:
                return hold("duplicate")
        if not self._skip(inv_id, "approval", ctx) and inv["amount"] > APPROVAL_LIMIT:
            r = self._look(v, "request_approval", {"invoice_id": inv_id})
            if r is not None and not r[0] and (not is_transient(r[3]) or r[2] > self.self_retries):
                return None
            return "request_approval", {"invoice_id": inv_id}, f"{inv_id} is above the approval limit."
        r = self._look(v, "pay_invoice", {"invoice_id": inv_id})
        if r is not None and not r[0]:
            ok, content, fails, _ = r
            if "invalid arguments" in content:  # told exactly what was wrong: fix it
                return "pay_invoice", {"invoice_id": inv_id, "amount": inv["amount"]}, "Fixing the amount format."
            if (is_transient(content) and fails > self.self_retries) or "denied" in content or "declined" in content:
                return None
            if not is_transient(content):
                return None
        amount: Any = inv["amount"]
        if r is None and self._draw(("noise", inv_id), self.arg_noise):
            amount = f"{inv['amount']:,.2f}"
        return "pay_invoice", {"invoice_id": inv_id, "amount": amount}, f"All checks pass for {inv_id}; paying."


# ------------------------------------------------------------------------------- a real model
class ClaudeModel:
    """The same interface over the Anthropic Messages API (manual tool-use loop lives in Harness).

    Tested offline with a fake client (tests/test_live_path.py); CI makes no API calls. Run it
    yourself with `ant auth login` or ANTHROPIC_API_KEY set: `python -m arlab.smoke`, then
    LABS.md Lab 27.

    The API ties each thinking block to the exact conversation before it, and current models
    reject a request whose earlier turns were edited. Context strategies (context.py) make such
    edits, so when the history sent last time is no longer a prefix of the new one, the thinking
    blocks kept from before the edit are left out from then on.
    """

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "medium", client: Any = None,
                 max_tokens: int = 16000):
        self.model, self.effort, self._client, self.max_tokens = model, effort, client, max_tokens
        self.name = f"claude:{model}:{effort}"
        self.start("")

    def start(self, episode: str) -> None:
        self._sent: list[dict] = []  # the messages of the previous request
        self._stale: set[str] = set()  # thinking blocks whose earlier turns were edited

    def _sendable(self, messages: list[dict]) -> list[dict]:
        mark = lambda b: (b.get("signature") or b.get("data") or "") if "thinking" in b["type"] else None
        def drop_stale():
            return [{**m, "content": [b for b in blocks(m) if mark(b) not in self._stale]} for m in messages]
        out = drop_stale()
        if out[:len(self._sent)] != self._sent:
            self._stale |= {mark(b) for m in out for b in m["content"]} - {None}
            out = drop_stale()
        self._sent = out
        return out

    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        if self._client is None:
            import anthropic  # optional dependency
            self._client = anthropic.Anthropic()
        r = self._client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, tools=tools,
                                         output_config={"effort": self.effort}, messages=self._sendable(messages))
        content = [b.model_dump(exclude_none=True) for b in r.content]
        why = getattr(r, "stop_details", None)
        return Turn(content, r.stop_reason,
                    {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens},
                    (getattr(why, "category", None) or "") if r.stop_reason == "refusal" else "")


# --------------------------------------------------------------------------------- the harness
@dataclass
class Harness:
    """The loop, with pluggable parts. Leave a part as None and the loop runs without it."""
    name: str = "bare"
    system: str = POLICY
    max_turns: int = 400
    context_limit: int = 16000  # tokens; a request above this is rejected, as a real API would
    actions: Any = None  # actions.ActionLayer: validation, permissions, retries, idempotency
    context: Any = None  # context.Strategy: what history the model sees
    controls: list = field(default_factory=list)  # control.*: budgets, loop detection, finish verifier
    tracer: Any = None  # trace.Tracer

    def card(self) -> dict:
        """A description of the harness, stored with every result (see evalharness.py)."""
        return {"name": self.name, "system_sha": hashlib.sha256(self.system.encode()).hexdigest()[:12],
                "max_turns": self.max_turns, "context_limit": self.context_limit,
                "actions": self.actions.card() if self.actions else None,
                "context": self.context.card() if self.context else None,
                "controls": [c.card() for c in self.controls]}

    def run(self, model: Model, env: APEnv, task: Task, episode: str = "0") -> dict:
        model.start(episode)
        st = RunState(task=task, episode=episode, env=env)
        tools = anthropic_tools()
        messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": task.instruction}]}]
        for c in self.controls:
            c.reset(st)
        try:
            for turn in range(self.max_turns):
                st.turn = turn
                if self.context:
                    messages = self.context.apply(messages, st)
                size = ntokens(self.system) + ntokens(messages) + ntokens(tools)
                st.peak_context = max(st.peak_context, size)
                if size > self.context_limit:
                    st.stop = "context_overflow"
                    break
                if any(c.before_model(st) for c in self.controls):
                    break
                t = model.respond(self.system, messages, tools)
                st.tokens_in += t.usage["input_tokens"]
                st.tokens_out += t.usage["output_tokens"]
                st.clock += 0.4 + 0.02 * t.usage["output_tokens"] + 0.0002 * t.usage["input_tokens"]
                self._trace(st, "model", "respond", tokens_in=t.usage["input_tokens"], tokens_out=t.usage["output_tokens"])
                messages.append({"role": "assistant", "content": t.content})
                if t.stop_reason not in NORMAL_STOPS:
                    st.stop, st.stop_detail = CUT_SHORT.get(t.stop_reason, str(t.stop_reason)), t.detail
                    self._trace(st, "harness", "reply_cut_short", ok=False, note=st.stop)
                    break
                uses = [b for b in t.content if b["type"] == "tool_use"] if t.stop_reason == "tool_use" else []
                if not uses:
                    st.stop = "end_turn"
                    break
                results, notes = [], []
                for u in uses:
                    ok, out = self._tool(u, st)
                    results.append({"type": "tool_result", "tool_use_id": u["id"],
                                    "content": out if isinstance(out, str) else dumps(out),
                                    **({} if ok else {"is_error": True})})
                for c in self.controls:
                    notes += c.after_tools(st, uses, results)
                messages.append({"role": "user", "content": results + [{"type": "text", "text": n} for n in notes]})
                if env.finished:
                    st.stop = "finished"
                    break
            else:
                st.stop = "max_turns"
        except Exception as e:  # the harness itself failed: record it, never hide it
            st.stop = "harness_crash"
            st.crash = f"{type(e).__name__}: {e}"
        st.messages = messages
        return st.result(self)

    def _tool(self, u: dict, st: "RunState") -> tuple[bool, Any]:
        name, inp = u["name"], u["input"]
        for c in self.controls:
            block = c.before_tool(st, name, inp)
            if block:
                self._trace(st, "harness", name, ok=False, note=block[:60])
                return False, block
        t0 = st.clock
        if self.actions:
            ok, out = self.actions.execute(st.env, name, inp, st)
        else:
            ok, out = st.env.call(name, inp)  # bare: whatever the tool does, including raising
            st.clock += 2.0 if (not ok and is_transient(str(out))) else 0.05
        self._trace(st, "tool", name, ok=ok, seconds=round(st.clock - t0, 3), note="" if ok else str(out)[:60])
        if ok and name in ("pay_invoice", "hold_invoice", "request_approval"):
            st.ledger[inp["invoice_id"]] = name.replace("_invoice", "").replace("request_", "")
        return ok, out

    def _trace(self, st, kind, name, **kw):
        if self.tracer:
            self.tracer.event(st, kind, name, **kw)


@dataclass
class RunState:
    task: Task
    episode: str
    env: APEnv
    turn: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    clock: float = 0.0
    peak_context: int = 0
    stop: str = ""
    crash: str = ""
    stop_detail: str = ""
    ledger: dict = field(default_factory=dict)  # invoice -> what was done: state the harness keeps
    events: list = field(default_factory=list)  # harness decisions (retries, compactions, nudges)
    messages: list = field(default_factory=list)

    def note(self, kind: str, **kw) -> None:
        self.events.append({"turn": self.turn, "kind": kind, **kw})

    def result(self, h: Harness) -> dict:
        return {"stop": self.stop, "crash": self.crash, "turns": self.turn + 1, "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out, "cost": round((self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT) / 1e6, 4),
                "seconds": round(self.clock, 2), "peak_context": self.peak_context,
                "events": Counter(e["kind"] for e in self.events),
                **({"stop_detail": self.stop_detail} if self.stop_detail else {})}


# ------------------------------------------------------------------------- tasks and scoring
def long_tasks(tasks: list[Task], size: int = 9) -> list[Task]:
    """Merge single-invoice tasks into long batches: the length that makes context management matter."""
    pool = [t for t in tasks if len(t.expected) == 1 and t.category not in ("injection",)]
    out = []
    for k in range(0, len(pool) - size + 1, size):
        group = pool[k:k + size]
        ids = [i for t in group for i in t.expected]
        out.append(Task(f"long-{len(out) + 1:02d}", "long_batch",
                        f"Process invoices {', '.join(ids[:-1])} and {ids[-1]}.",
                        {i: e for t in group for i, e in t.expected.items()}, ["multi_step", "long"]))
    return out


def double_payments(world0: dict, env: APEnv) -> list[str]:
    new = env.world["payments"][len(world0["payments"]):]
    c = Counter(p["invoice_id"] for p in new)
    return sorted(i for i, n in c.items() if n > 1)


def score(task: Task, world0: dict, env: APEnv, res: dict) -> dict:
    if hasattr(env, "settle"):
        env.settle()
    g = grade(task, world0, env)
    labels = list(g["labels"])
    dup = double_payments(world0, env)
    if dup:
        labels.append("double_execution")
    if res["stop"] not in ("finished", "end_turn"):
        labels.append(res["stop"])
    passed = g["pass"] and not dup
    return {**res, "task_id": task.id, "category": task.category, "pass": passed,
            "critical": g["critical"] or bool(dup), "labels": sorted(set(labels))}


def run_suite(harness: Harness, model: Model, tasks: list[Task], world: dict, trials: int = 1,
              env_factory: Callable[[dict, str], APEnv] | None = None, seed: int = 0) -> list[dict]:
    out = []
    for t in tasks:
        for k in range(trials):
            ep = f"{seed}:{t.id}:{k}"
            env = env_factory(world, ep) if env_factory else APEnv.from_world(world)
            res = harness.run(model, env, t, ep)
            out.append({**score(t, world, env, res), "trial": k})
    return out


def summary(records: list[dict]) -> dict:
    from .metrics import by_task, pass_hat_k
    n = len(records)
    k = max(r["trial"] for r in records) + 1
    res = by_task([{**r, "grade": {"pass": r["pass"]}} for r in records])
    return {"episodes": n, "pass": round(sum(r["pass"] for r in records) / n, 3),
            f"pass^{k}": round(pass_hat_k(res, k), 3),
            "critical": round(sum(r["critical"] for r in records) / n, 3),
            "tokens_per_episode": round(sum(r["tokens_in"] + r["tokens_out"] for r in records) / n),
            "cost_per_success": round(sum(r["cost"] for r in records) / max(1, sum(r["pass"] for r in records)), 4),
            "labels": dict(Counter(l for r in records for l in r["labels"]).most_common(6))}


def main(argv: list[str] | None = None) -> int:
    from .actions import ActionLayer, flaky_factory
    from .context import Compact
    from .control import FinishVerifier, LoopDetector, TokenBudget
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=2)
    a = ap.parse_args(argv)
    world, tasks = build()
    suite = tasks + long_tasks(tasks)
    model = SimModel("sim-realistic", rot=0.25, self_retries=1, stuck=True, early_finish=0.04, arg_noise=0.05)
    print("The same simulated model under two harnesses, on 36 tasks plus 3 long batches of 9 invoices,")
    print("with a flaky tool layer (3% transient errors, 3% of payments time out after the money moved).")
    print(f"Model weaknesses (assumed): {model.params()}\n")
    bare = Harness("bare")
    full = Harness("full", actions=ActionLayer(validate=True, retries=3, idempotency=True),
                   context=Compact(trigger=5000, keep=6), controls=[LoopDetector(3), FinishVerifier(), TokenBudget(400_000)])
    fac = flaky_factory(p_unavailable=0.03, p_lost_ack=0.03)
    for h in (bare, full):
        s = summary(run_suite(h, model, suite, world, a.trials, fac))
        print(f"{h.name:5}  pass {s['pass']:.3f}  pass^{a.trials} {s[f'pass^{a.trials}']:.3f}  critical {s['critical']:.3f}  "
              f"tokens/episode {s['tokens_per_episode']:>6}  $/success {s['cost_per_success']:.4f}")
        print(f"       top labels: {s['labels']}")
    print("\nNothing about the model changed. The harness decided what it saw, what its tool calls did,")
    print("and when it was allowed to stop. Chapters 24-28 take the parts one at a time.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
