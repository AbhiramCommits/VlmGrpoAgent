"""Counts, intervals and the results table."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from vlmgrpo.stats import rate, rate_difference


def _table_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_results_table.py"
    spec = importlib.util.spec_from_file_location("make_results_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rate_reports_raw_counts():
    r = rate({"a": (2, 4), "b": (0, 4)})
    assert (r["num"], r["den"], r["rate"]) == (2, 8, 0.25)
    assert r["ci95"] == [0.0, 0.5]
    assert rate({"a": (0, 0)})["rate"] is None


def test_interval_resamples_tasks_not_rollouts():
    # 400 rollouts from two tasks carry two tasks' worth of information.
    assert rate({"a": (200, 200), "b": (0, 200)})["ci95"] == [0.0, 1.0]


def test_difference_is_paired():
    a = {str(i): (i % 2, 1) for i in range(40)}
    assert rate_difference(a, a) == {"difference": 0.0, "ci95": [0.0, 0.0]}
    better = {t: (1, 1) for t in a}
    d = rate_difference(better, a)
    assert d["difference"] == 0.5 and d["ci95"][0] > 0
    assert rate_difference(a, {"other": (1, 1)}) is None


@pytest.mark.parametrize("before, shown", [(2, False), (0, False), (20, True)])
def test_relative_change_needs_counts(before, shown):
    table = _table_script()
    tasks = {str(i): (1, 1) for i in range(40)}
    old = {t: (1 if int(t) < before else 0, 1) for t in tasks}
    metrics = {"SFT": old, "GRPO": tasks}
    results = {
        "metrics": {k: {"test": {"rates": {"pass@1": rate(c)}}} for k, c in metrics.items()},
        "deltas": {
            "test": {
                "GRPO": {
                    "vs_SFT": {
                        "relative": {"pass@1": 40 / before - 1 if before else None},
                        "paired": {"pass@1": rate_difference(tasks, old)},
                    }
                }
            }
        },
    }
    assert ("%)" in table.delta_table(results)) is shown


def test_cell_shows_counts():
    table = _table_script()
    assert table.cell(rate({"a": (1, 4), "b": (1, 4)})) == "0.250 (2/8) [0.250, 0.250]"
    assert table.cell(None) == "n/a (0/0)"
