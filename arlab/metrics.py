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
    """Difference in pass@1 (b - a) on the same tasks, resampling tasks jointly.

    `p_one_sided` is the share of bootstrap means at or below zero: a rough bootstrap indicator,
    not a hypothesis test. Use `paired_permutation_test` for a p-value and this for the CI.
    """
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


# ----------------------------------------------------------------- experimental design
def task_diffs(a: dict[str, list[bool]], b: dict[str, list[bool]]) -> list[float]:
    """Per-task difference in success rate (b - a) on the tasks both runs share."""
    keys = sorted(set(a) & set(b))
    return [sum(b[k]) / len(b[k]) - sum(a[k]) / len(a[k]) for k in keys]


def paired_permutation_test(a: dict[str, list[bool]], b: dict[str, list[bool]], iters: int = 10000,
                            seed: int = 0) -> dict:
    """Two-sided sign-flip permutation test on per-task differences.

    Under the null (A and B are exchangeable on every task) each task's difference is as likely
    to be +d as -d. Unlike the bootstrap share used in `paired_bootstrap_diff`, this is a proper
    p-value. Tasks are the unit, as everywhere else.
    """
    d = task_diffs(a, b)
    obs = abs(sum(d))
    if obs == 0:
        return {"diff": 0.0, "p_two_sided": 1.0, "tasks": len(d), "tasks_changed": 0}
    rng = random.Random(seed)
    nz = [x for x in d if x != 0]  # zero differences cannot change the statistic
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs - 1e-12 for _ in range(iters))
    return {"diff": sum(d) / len(d), "p_two_sided": (hits + 1) / (iters + 1), "tasks": len(d),
            "tasks_changed": len(nz)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values: control the family-wise error rate when one
    experiment compares several arms (or several metrics) against the same baseline."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def cost_per_success(records: list[dict]) -> dict:
    """Cost of a correct result. Live runs: tokens. Offline: tool calls, as a proxy for latency/cost."""
    ok = sum(r["grade"]["pass"] for r in records) or 1
    toks = [r["meta"].get("input_tokens", 0) + r["meta"].get("output_tokens", 0)
            for r in records if "turns" in r["meta"]]
    calls = sum(len(r["calls"]) for r in records)
    return {"unit": "tokens" if toks else "tool_calls",
            "per_success": (sum(toks) if toks else calls) / ok,
            "per_episode": (sum(toks) if toks else calls) / len(records)}
