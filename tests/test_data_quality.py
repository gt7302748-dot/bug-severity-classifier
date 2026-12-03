"""Data-validation tests: catch problems in the dataset before they reach the model."""
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


@pytest.fixture(scope="module")
def splits():
    return {n: pd.read_csv(DATA / f"{n}.csv.gz") for n in ["train", "val", "test"]}


def test_required_columns_present(splits):
    for df in splits.values():
        assert {"issue_id", "project", "priority", "severity", "text"} <= set(df.columns)


def test_only_expected_labels(splits):
    for df in splits.values():
        assert set(df["severity"]) == {"Critical", "Major", "Minor"}


def test_no_empty_text(splits):
    for df in splits.values():
        assert df["text"].notna().all()
        assert (df["text"].str.len() >= 10).all()


def test_no_duplicate_reports_inside_a_split(splits):
    for df in splits.values():
        assert not df["text"].duplicated().any()


def test_no_leakage_between_splits(splits):
    """The same bug report must never be in both train and test."""
    train_ids = set(zip(splits["train"]["project"], splits["train"]["issue_id"]))
    for name in ["val", "test"]:
        other = set(zip(splits[name]["project"], splits[name]["issue_id"]))
        assert train_ids.isdisjoint(other), f"train and {name} share bug reports"
    assert set(splits["train"]["text"]).isdisjoint(splits["test"]["text"])


def test_split_sizes_are_70_15_15(splits):
    total = sum(len(d) for d in splits.values())
    assert len(splits["train"]) / total == pytest.approx(0.70, abs=0.01)
    assert len(splits["test"]) / total == pytest.approx(0.15, abs=0.01)


def test_class_balance_is_preserved_across_splits(splits):
    shares = {n: d["severity"].value_counts(normalize=True) for n, d in splits.items()}
    for label in ["Critical", "Major", "Minor"]:
        assert shares["train"][label] == pytest.approx(shares["test"][label], abs=0.01)


def test_label_mapping_is_correct(splits):
    expected = {"Blocker": "Critical", "Critical": "Critical", "Major": "Major", "Minor": "Minor", "Trivial": "Minor"}
    for df in splits.values():
        assert (df["priority"].map(expected) == df["severity"]).all()
