"""Rates with raw counts, and bootstrap intervals that resample tasks.

Rollouts of one task are not independent, so a task's rollouts always move together.
"""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000

Counts = dict[str, tuple[float, float]]  # task_id -> (numerator, denominator)


def _draws(num: np.ndarray, den: np.ndarray, index: np.ndarray) -> np.ndarray:
    top, bottom = num[index].sum(axis=1), den[index].sum(axis=1)
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)


def _interval(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def rate(counts: Counts, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, object]:
    """``{"num", "den", "rate", "ci95"}`` for one metric."""
    num = np.array([n for n, _ in counts.values()], dtype=float)
    den = np.array([d for _, d in counts.values()], dtype=float)
    total = float(den.sum())
    if not total:
        return {"num": 0.0, "den": 0.0, "rate": None, "ci95": None}
    index = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    return {
        "num": round(float(num.sum()), 4),
        "den": total,
        "rate": round(float(num.sum()) / total, 4),
        "ci95": _interval(_draws(num, den, index)),
    }


def rate_difference(a: Counts, b: Counts, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, object] | None:
    """Rate of ``a`` minus rate of ``b`` with a 95% interval, resampling the same tasks in both."""
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return None
    na, da = (np.array([a[t][i] for t in tasks], dtype=float) for i in (0, 1))
    nb, db = (np.array([b[t][i] for t in tasks], dtype=float) for i in (0, 1))
    if not da.sum() or not db.sum():
        return None
    index = np.random.default_rng(seed).integers(0, len(tasks), size=(n_boot, len(tasks)))
    return {
        "difference": round(float(na.sum() / da.sum() - nb.sum() / db.sum()), 4),
        "ci95": _interval(_draws(na, da, index) - _draws(nb, db, index)),
    }
