"""Reliability metrics.

pass@1   mean success over all trials.
pass^k   probability that k independent trials of the same task ALL succeed
         (Yao et al., 2024, tau-bench). Unbiased estimate per task: C(c,k)/C(n,k)
         for c successes in n trials, then averaged over tasks.
CIs      percentile bootstrap over tasks (tasks are the unit of sampling, trials are not).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from math import comb


def by_task(records: list[dict], key: str = "pass") -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        out[r["task_id"]].append(bool(r["grade"][key]))
    return dict(out)


def pass_hat_k(results: dict[str, list[bool]], k: int) -> float:
    vals = []
    for trials in results.values():
        n, c = len(trials), sum(trials)
        if n < k:
            raise ValueError(f"need at least {k} trials per task, got {n}")
        vals.append(comb(c, k) / comb(n, k))
    return sum(vals) / len(vals)


def bootstrap_ci(results: dict[str, list[bool]], stat, iters: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = random.Random(seed)
    keys = list(results)
    samples = []
    for _ in range(iters):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        samples.append(stat({f"{i}": results[k] for i, k in enumerate(draw)}))
    samples.sort()
    return samples[int(alpha / 2 * iters)], samples[int((1 - alpha / 2) * iters) - 1]


def paired_bootstrap_diff(a: dict[str, list[bool]], b: dict[str, list[bool]], iters: int = 5000,
                          seed: int = 0) -> dict:
    """Difference in pass@1 (b - a) on the same tasks, resampling tasks jointly."""
    keys = sorted(set(a) & set(b))
    rate = lambda r, k: sum(r[k]) / len(r[k])
    d = [rate(b, k) - rate(a, k) for k in keys]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(iters))
    p = sum(m <= 0 for m in means) / iters
    return {"diff": sum(d) / len(d), "ci": (means[int(0.025 * iters)], means[int(0.975 * iters) - 1]),
            "p_one_sided": p}


def pass1(results: dict[str, list[bool]]) -> float:
    return sum(sum(t) / len(t) for t in results.values()) / len(results)


def label_counts(records: list[dict]) -> Counter:
    return Counter(l for r in records for l in r["grade"]["labels"])


def by_category(records: list[dict]) -> dict[str, float]:
    acc: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        acc[r["category"]].append(r["grade"]["pass"])
    return {c: sum(v) / len(v) for c, v in sorted(acc.items())}


def critical_rate(records: list[dict]) -> float:
    """Share of episodes with at least one critical (money-moving or control-weakening) failure."""
    return sum(r["grade"]["critical"] for r in records) / len(records)
