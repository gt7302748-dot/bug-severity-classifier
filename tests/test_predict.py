"""Functional, negative and boundary tests for the prediction function."""
import pytest

from predict import MAX_INPUT_CHARS, MIN_CHARS, InvalidBugReport, predict

LABELS = {"Critical", "Major", "Minor"}


# ---------- happy path ----------
def test_returns_valid_label_and_probabilities():
    r = predict("NullPointerException when writing parquet files", "Job fails on every run")
    assert r["severity"] in LABELS
    assert set(r["probabilities"]) == LABELS
    assert sum(r["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0 <= r["confidence"] <= 1
    assert r["confidence"] == pytest.approx(r["probabilities"][r["severity"]])


def test_title_only_is_accepted():
    assert predict("Fix typo in configuration docs")["severity"] in LABELS


def test_prediction_is_deterministic():
    a = predict("Region server crashes during split and data is lost")
    b = predict("Region server crashes during split and data is lost")
    assert a == b


def test_case_and_extra_spaces_do_not_change_result():
    a = predict("Region server crashes during split")
    b = predict("   REGION   server CRASHES during   split   ")
    assert a == b


# ---------- sanity checks on obvious cases ----------
def test_typo_fix_is_minor():
    assert predict("Fix typo in documentation", "Spelling mistake in the README")["severity"] == "Minor"


def test_data_loss_crash_is_not_minor():
    r = predict("Data loss after region server crash",
                "Rows written during split are lost and the cluster cannot recover")
    assert r["severity"] != "Minor"


def test_high_recall_mode_never_lowers_critical_probability_rank():
    title = "Cluster fails to start after upgrade, all queries blocked"
    normal = predict(title)
    boosted = predict(title, high_critical_recall=True)
    assert normal["probabilities"] == boosted["probabilities"]  # same model output
    if normal["severity"] == "Critical":
        assert boosted["severity"] == "Critical"


# ---------- negative tests ----------
@pytest.mark.parametrize("title", ["", "   ", "\n\t"])
def test_empty_title_is_rejected(title):
    with pytest.raises(InvalidBugReport, match="title is required"):
        predict(title, "some description")


def test_too_short_is_rejected():
    with pytest.raises(InvalidBugReport, match="too short"):
        predict("x" * (MIN_CHARS - 1))


@pytest.mark.parametrize("bad", [None, 123, ["list"], {"a": 1}])
def test_non_string_title_raises_type_error(bad):
    with pytest.raises(TypeError):
        predict(bad)


def test_non_string_description_raises_type_error():
    with pytest.raises(TypeError):
        predict("valid bug title here", None)


# ---------- boundary tests ----------
def test_input_at_max_length_is_accepted():
    title = "Query is slow "
    desc = "a" * (MAX_INPUT_CHARS - len(title))
    assert predict(title, desc)["severity"] in LABELS


def test_input_over_max_length_is_rejected():
    with pytest.raises(InvalidBugReport, match="too long"):
        predict("Query is slow", "a" * MAX_INPUT_CHARS)


def test_exactly_min_length_is_accepted():
    assert predict("a" * MIN_CHARS)["severity"] in LABELS


# ---------- unusual inputs ----------
@pytest.mark.parametrize("title", [
    "डेटा सेव नहीं हो रहा है",                       # Hindi
    "🔥🔥 crash crash crash 🔥🔥",                    # emoji
    "<script>alert('x')</script> in table name",     # HTML/script
    "'; DROP TABLE users; -- in query parser",       # SQL-injection-like text
    "Error in writer {code}at Foo.bar(Foo.java:1){code}",  # Jira markup
])
def test_unusual_inputs_do_not_crash(title):
    assert predict(title)["severity"] in LABELS


def test_title_that_is_only_markup_gives_clear_error():
    """After removing the code block only 'error' is left: reject it cleanly, don't crash."""
    with pytest.raises(InvalidBugReport, match="too short"):
        predict("Error {code}at Foo.bar(Foo.java:1){code}")
