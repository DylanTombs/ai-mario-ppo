"""Tests for evaluation summaries and the results table."""
from types import SimpleNamespace

import pytest

from results import summarise, table


def attempt(cleared, frames, furthest):
    return SimpleNamespace(cleared=cleared, frames=frames, furthest=furthest)


def test_summarise_counts_clears_distance_and_median_time():
    s = summarise([attempt(True, 600, 3000), attempt(True, 1200, 3000), attempt(False, 300, 900)])
    assert s["runs"] == 3
    assert s["clear_rate"] == pytest.approx(2 / 3)
    assert s["mean_x"] == pytest.approx(2300)
    assert s["median_clear_s"] == pytest.approx(15.0)


def test_summarise_without_clears_has_no_time():
    assert summarise([attempt(False, 100, 10)])["median_clear_s"] is None


def test_summarise_empty():
    assert summarise([])["clear_rate"] == 0.0


def test_table_has_a_row_per_agent():
    rows = [("pretrained", attempt(False, 300, 1240), summarise([attempt(False, 300, 1240)])),
            ("yours", attempt(True, 900, 3100), summarise([attempt(True, 900, 3100)]))]
    md = table(rows, "1-3", 1, 0.5)
    assert "| pretrained | dies at x=1240 | 0% | 1240 | - |" in md
    assert "| yours | clears | 100% | 3100 | 15.0 s |" in md
