"""UI tests for the Streamlit app using Streamlit's built-in AppTest runner."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_loads_without_errors():
    at = run_app()
    assert not at.exception
    assert at.title[0].value.endswith("Bug Severity Classifier")


def test_prediction_shows_a_severity():
    at = run_app()
    at.text_input[0].input("Region server crash causes data loss after split").run()
    at.button[0].click().run()
    assert not at.exception
    assert any(s in at.subheader[0].value for s in ["Critical", "Major", "Minor"])


def test_empty_title_shows_warning_not_crash():
    at = run_app()
    at.text_input[0].input("").run()
    at.button[0].click().run()
    assert not at.exception
    assert "title is required" in at.warning[0].value


def test_example_fills_the_form():
    at = run_app()
    at.selectbox[0].select("Typo in docs").run()
    assert at.text_input[0].value == "Fix typo in configuration documentation"
