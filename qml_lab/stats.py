"""Shared summary statistics, paired inference, and Holm-Bonferroni correction utilities.

Single source of truth replacing copy-pasted ``_stats`` / ``_paired`` / ``_paired_test`` /
``_apply_holm_bonferroni`` helpers across ``experiments/``. Pairs Student-t confidence
intervals with exact sign-flip (randomization) permutation p-values so small-n discrete
separation (``se == 0``) never fabricates ``p_value = 0.0``: for ``n`` seeds, the exact
two-sided discrete floor is ``2 / 2**n = 1 / 2**(n-1)`` (``0.0625`` at ``n = 5``) and the
one-sided floor is ``1 / 2**n`` (``0.03125`` at ``n = 5``).
"""
from __future__ import annotations

from itertools import product
import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import t as student_t

__all__ = [
    "summary_stats",
    "summary_stats_prec",
    "exact_sign_flip_test",
    "paired_test_pt",
    "apply_holm_bonferroni",
]


def summary_stats(values: Sequence[float], *, digits: int = 4) -> dict[str, Any]:
    """Return rounded mean, Bessel std (ddof=1), min, max, values, and count."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), digits),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, digits),
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
        "values": [round(float(v), digits) for v in arr],
        "n": int(arr.size),
    }


def summary_stats_prec(values: Sequence[float], *, digits: int = 6) -> dict[str, Any]:
    """Return high-precision mean, Bessel std (ddof=1), values, and count."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), digits),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, digits),
        "values": [round(float(v), digits) for v in arr],
        "n": int(arr.size),
    }


def exact_sign_flip_test(diffs: Sequence[float], *, tol: float = 1e-12) -> dict[str, float | int]:
    """Exact paired sign-flip (randomization) permutation test over all ``2**n`` sign flips."""
    d = np.asarray(diffs, dtype=float).reshape(-1)
    n = int(d.size)
    if n == 0:
        raise ValueError("diffs must be non-empty")
    if n > 20:
        raise ValueError(f"exact_sign_flip_test enumerates 2**n assignments; got n={n} > 20")

    total = 1 << n
    floor_one = 1.0 / float(total)
    floor_two = min(1.0, 2.0 / float(total))

    obs = float(d.sum())
    abs_obs = abs(obs)
    if abs_obs <= tol:
        return {
            "n": n,
            "n_permutations": total,
            "p_perm_two_sided": 1.0,
            "p_perm_one_sided": 1.0,
            "p_perm_floor_two_sided": floor_two,
            "p_perm_floor_one_sided": floor_one,
        }

    direction = 1.0 if obs > 0.0 else -1.0
    n_ge_two = 0
    n_ge_one = 0
    for signs in product((-1.0, 1.0), repeat=n):
        stat = float(np.dot(signs, d))
        if abs(stat) >= abs_obs - tol:
            n_ge_two += 1
        if direction * stat >= abs_obs - tol:
            n_ge_one += 1

    return {
        "n": n,
        "n_permutations": total,
        "p_perm_two_sided": float(n_ge_two / total),
        "p_perm_one_sided": float(n_ge_one / total),
        "p_perm_floor_two_sided": floor_two,
        "p_perm_floor_one_sided": floor_one,
    }


def paired_test_pt(a_vals: Sequence[float], b_vals: Sequence[float]) -> dict[str, Any]:
    """Compute paired percentage-point difference ``(a - b) * 100`` with 95% t-CI and exact permutation p.

    When ``sd == 0`` and ``mean != 0`` (degenerate zero-variance separation), ``p_value`` uses the
    exact two-sided sign-flip permutation p-value (``2 / 2**n``, i.e. ``0.0625`` at ``n = 5``)
    instead of fabricating ``0.0``, and explicitly sets ``degenerate_zero_variance = True``.
    """
    diff = (np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)) * 100.0
    n = int(diff.size)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0

    perm = exact_sign_flip_test(diff)
    p_perm_2s = float(perm["p_perm_two_sided"])
    p_perm_1s = float(perm["p_perm_one_sided"])
    floor_2s = float(perm["p_perm_floor_two_sided"])
    floor_1s = float(perm["p_perm_floor_one_sided"])

    se_tol = 1e-12 * max(1.0, abs(mean))
    degenerate_sep = False
    if n > 1 and se > se_tol:
        t_stat: float | None = float(mean / se)
        crit = float(student_t.ppf(0.975, n - 1))
        half = crit * se
        p_t: float | None = float(2.0 * student_t.sf(abs(t_stat), n - 1))
        p_val = p_t
        method = "paired_student_t"
    elif n > 1 and abs(mean) > 1e-12:
        degenerate_sep = True
        t_stat = None
        half = 0.0
        p_t = None
        p_val = p_perm_2s
        method = "exact_sign_flip_permutation"
    else:
        t_stat = 0.0
        half = 0.0
        p_t = 1.0
        p_val = 1.0
        method = "exact_tie" if n > 1 else "insufficient_n"

    ci_lo = round(mean - half, 2)
    ci_hi = round(mean + half, 2)
    return {
        "mean_pt": round(mean, 2),
        "std_pt": round(sd, 2),
        "ci95_pt": [ci_lo, ci_hi],
        "ci_includes_zero": bool(mean - half <= 0.0 <= mean + half),
        "t_stat": None if t_stat is None else round(t_stat, 3),
        "p_value": round(float(p_val), 6),
        "p_t": None if p_t is None else round(float(p_t), 6),
        "p_value_method": method,
        "p_perm_two_sided": round(p_perm_2s, 6),
        "p_perm_one_sided": round(p_perm_1s, 6),
        "p_perm_floor_two_sided": round(floor_2s, 6),
        "p_perm_floor_one_sided": round(floor_1s, 6),
        "degenerate_zero_variance": degenerate_sep,
        "n_positive": int(np.sum(diff > 0)),
        "per_seed_pt": [round(float(v), 2) for v in diff],
    }


def apply_holm_bonferroni(
    tests: dict[str, dict[str, Any]],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down correction to ``tests`` in place and return ``tests``."""
    keys = list(tests.keys())
    m = len(keys)
    order = sorted(range(m), key=lambda idx: float(tests[keys[idx]]["p_value"]))
    running_max = 0.0
    for rank, idx in enumerate(order):
        key = keys[idx]
        adj = min(1.0, float(tests[key]["p_value"]) * (m - rank))
        running_max = max(running_max, adj)
        tests[key]["p_holm"] = round(float(running_max), 6)
        tests[key]["holm_significant"] = bool(running_max < alpha)

    if keys and all("p_perm_two_sided" in tests[k] for k in keys):
        perm_order = sorted(range(m), key=lambda idx: float(tests[keys[idx]]["p_perm_two_sided"]))
        running_perm = 0.0
        for rank, idx in enumerate(perm_order):
            key = keys[idx]
            adj_p = min(1.0, float(tests[key]["p_perm_two_sided"]) * (m - rank))
            running_perm = max(running_perm, adj_p)
            tests[key]["p_holm_perm_two_sided"] = round(float(running_perm), 6)

    return tests
