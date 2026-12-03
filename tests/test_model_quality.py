"""Regression tests on model quality: fail if a retrained model gets worse."""
import json
from pathlib import Path

import pytest

METRICS = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"


@pytest.fixture(scope="module")
def m():
    return json.loads(METRICS.read_text())


def test_model_beats_majority_baseline(m):
    assert m["test"]["macro_f1"] > m["test_majority_baseline"]["macro_f1"] + 0.15


def test_macro_f1_floor(m):
    assert m["test"]["macro_f1"] >= 0.45


def test_model_finds_some_critical_bugs(m):
    assert m["test"]["critical_recall"] > 0.10


def test_high_recall_mode_catches_more_critical_bugs(m):
    assert m["test_high_critical_recall_mode"]["critical_recall"] > m["test"]["critical_recall"]


def test_high_recall_mode_costs_little_overall(m):
    assert m["test"]["macro_f1"] - m["test_high_critical_recall_mode"]["macro_f1"] < 0.03


def test_confusion_matrix_matches_test_size(m):
    total = sum(map(sum, m["test_confusion_matrix"]["matrix"]))
    assert total == m["dataset"]["test"]
