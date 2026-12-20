"""The evaluation harness: the harness that runs the benchmark is part of the measurement.

Chapters 23-27 built the agent harness. This module turns to the harness that evaluates it,
and to the uncomfortable fact that both change the number you report:

* Isolation. Each trial must start from a fresh world and a fresh model state. A shared world
  lets a later trial inherit the earlier trial's work; a response cache makes trials copies of
  each other. Both make a weak agent look better, and neither shows up as an error.
* Sensitivity. The same model under different agent harnesses gives different scores, so a
  score belongs to a (model, harness) pair, and comparisons must hold the harness fixed.
* Determinism. Same seeds, same records, bit for bit; different seeds, a real spread.
* The harness card: a machine-readable description stored with every result, and a check that
  refuses to compare results whose cards differ.

    python -m arlab.evalharness        # isolation bugs, sensitivity, determinism, harness cards
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys

from .env import APEnv
from .harness import Harness, SimModel, long_tasks, run_suite, score, summary
from .tasks import build


class CachedModel:
    """A response cache in front of the model, keyed on the request: an isolation bug in disguise."""

    def __init__(self, model):
        self.model, self.name = model, model.name + "+cache"
        self.cache: dict[str, object] = {}
        self._started = False

    def start(self, episode: str) -> None:
        self.task = episode.rsplit(":", 1)[0]
        if not self._started:
            self.model.start(episode)
            self._started = True

    def respond(self, system, messages, tools):
        from .trace import request_key
        k = self.task + request_key(system, messages, tools)
        if k not in self.cache:
            self.cache[k] = self.model.respond(system, messages, tools)
        return self.cache[k]


def run_leaky_world(harness: Harness, model, tasks, world, trials: int) -> list[dict]:
    """The bug: one world per task, reused by every trial of that task."""
    out = []
    for t in tasks:
        shared = APEnv.from_world(world).world
        for k in range(trials):
            env = APEnv(world=shared)
            res = harness.run(model, env, t, f"0:{t.id}:{k}")
            out.append({**score(t, world, env, res), "trial": k})
    return out


def records_hash(records: list[dict]) -> str:
    keep = [{k: r[k] for k in ("task_id", "trial", "pass", "labels", "tokens_in", "tokens_out")} for r in records]
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def card_diff(a: dict, b: dict, prefix: str = "") -> list[str]:
    diffs = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            diffs += card_diff(x, y, f"{prefix}{k}.")
        elif x != y:
            diffs.append(f"{prefix}{k}: {x!r} -> {y!r}")
    return diffs


def comparable(card_a: dict, card_b: dict, allow: tuple[str, ...] = ()) -> tuple[bool, list[str]]:
    """Two result sets may be compared only if their harness cards match (except fields in `allow`)."""
    d = [x for x in card_diff(card_a, card_b) if not x.startswith(allow)]
    return not d, d


def harnesses() -> list[Harness]:
    from .actions import ActionLayer
    from .context import Compact
    from .control import FinishVerifier, LoopDetector, TokenBudget
    return [Harness("bare"),
            Harness("+actions", actions=ActionLayer(validate=True, retries=3, idempotency=True)),
            Harness("+actions+context", actions=ActionLayer(validate=True, retries=3, idempotency=True),
                    context=Compact(trigger=5000)),
            Harness("+actions+controls", actions=ActionLayer(validate=True, retries=3, idempotency=True),
                    controls=[LoopDetector(3), FinishVerifier(), TokenBudget(400_000)]),
            Harness("full", actions=ActionLayer(validate=True, retries=3, idempotency=True),
                    context=Compact(trigger=5000), controls=[LoopDetector(3), FinishVerifier(), TokenBudget(400_000)])]


def realistic_model() -> SimModel:
    return SimModel("sim-realistic", rot=0.25, self_retries=1, stuck=True, early_finish=0.04, arg_noise=0.05)


def experiments(trials: int = 4) -> dict:
    from .actions import flaky_factory
    world, tasks = build()
    suite = tasks + long_tasks(tasks)
    out = {}
    weak = SimModel("sim-weak", rot=0.25, early_finish=0.15)
    h = Harness("bare")
    fresh = summary(run_suite(h, weak, suite, world, trials))
    leaky = summary(run_leaky_world(h, weak, suite, world, trials))
    cached = summary(run_suite(h, CachedModel(SimModel("sim-weak", rot=0.25, early_finish=0.15)), suite, world, trials))
    out["isolation"] = {"fresh world and model per trial": fresh, "world shared across trials": leaky,
                        "response cache across trials": cached}
    fac = flaky_factory(0.03, 0.03)
    model = realistic_model()
    sens = {}
    for hh in harnesses():
        s = summary(run_suite(hh, model, suite, world, trials, fac))
        sens[hh.name] = s
    out["sensitivity"] = sens
    full = harnesses()[-1]
    a = records_hash(run_suite(full, model, suite, world, 2, fac, seed=0))
    b = records_hash(run_suite(full, model, suite, world, 2, fac, seed=0))
    c = records_hash(run_suite(full, model, suite, world, 2, fac, seed=1))
    seeds = [summary(run_suite(full, model, suite, world, 2, fac, seed=s))["pass"] for s in range(5)]
    out["determinism"] = {"same_seed_identical": a == b, "other_seed_differs": a != c, "hashes": [a, b, c],
                          "pass_by_seed": seeds}
    cards = {hh.name: hh.card() for hh in harnesses()}
    out["cards"] = {"full": cards["full"], "bare_vs_full": comparable(cards["bare"], cards["full"])[1],
                    "full_vs_full": comparable(cards["full"], harnesses()[-1].card())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--card", action="store_true", help="print the full harness card as JSON")
    a = ap.parse_args(argv)
    r = experiments(a.trials)
    k = a.trials
    print(f"1. Isolation. A weak simulated model (context rot, finishes early), {k} trials per task.\n")
    for label, s in r["isolation"].items():
        print(f"   {label:36} pass {s['pass']:.3f}  pass^{k} {s[f'pass^{k}']:.3f}  tokens/episode {s['tokens_per_episode']:>6}")
    print("\n   A shared world lets later trials inherit finished work; a response cache makes every trial a")
    print("   copy of the first, so pass^k collapses onto pass^1. Neither raises an error.\n")
    print(f"2. Sensitivity. One model, five agent harnesses, flaky tools, {k} trials.\n")
    for name, s in r["sensitivity"].items():
        print(f"   {name:20} pass {s['pass']:.3f}  pass^{k} {s[f'pass^{k}']:.3f}  critical {s['critical']:.3f}  "
              f"$/success {s['cost_per_success']:.4f}")
    lo = min(s["pass"] for s in r["sensitivity"].values())
    hi = max(s["pass"] for s in r["sensitivity"].values())
    print(f"\n   The harness alone moves pass from {lo:.3f} to {hi:.3f}. A score belongs to a model AND a harness.\n")
    d = r["determinism"]
    print(f"3. Determinism. Same seed twice: identical records = {d['same_seed_identical']}; another seed differs = "
          f"{d['other_seed_differs']}.")
    print(f"   Pass by seed (0-4): {d['pass_by_seed']}\n")
    print("4. Harness cards. Comparing 'bare' with 'full' is refused; the differences are:")
    for line in r["cards"]["bare_vs_full"]:
        print(f"   - {line}")
    print(f"   Comparing 'full' with a fresh 'full': allowed = {r['cards']['full_vs_full'][0]}")
    if a.card:
        print(json.dumps(r["cards"]["full"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
