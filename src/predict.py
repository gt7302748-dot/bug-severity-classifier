"""Load the trained model and predict the severity of a bug report.

Usage:
    python src/predict.py "NullPointerException when saving table, all data lost"
    python src/predict.py --high-recall "Cluster crashes on startup"
"""
from functools import lru_cache
from pathlib import Path
import argparse
import sys

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import clean_text  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "severity_model.joblib"
MIN_CHARS = 10
MAX_INPUT_CHARS = 20_000


class InvalidBugReport(ValueError):
    """Raised when the input cannot be classified."""


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run: python src/train.py")
    return joblib.load(path)


def validate(title, description="") -> str:
    """Check inputs and return the cleaned text the model will see."""
    if not isinstance(title, str) or not isinstance(description, str):
        raise TypeError("title and description must be strings")
    if len(title) + len(description) > MAX_INPUT_CHARS:
        raise InvalidBugReport(f"Bug report is too long (max {MAX_INPUT_CHARS:,} characters)")
    if not title.strip():
        raise InvalidBugReport("Bug title is required")
    text = clean_text(f"{title}. {description}" if description.strip() else title)
    if len(text) < MIN_CHARS:
        raise InvalidBugReport(f"Bug report is too short (min {MIN_CHARS} characters after cleaning)")
    return text


def predict(title: str, description: str = "", high_critical_recall: bool = False) -> dict:
    """Return {'severity': str, 'confidence': float, 'probabilities': {label: float}}."""
    text = validate(title, description)
    bundle = load_model()
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba([text])[0]
    classes = list(pipe.classes_)
    probs = dict(zip(classes, proba))
    scored = dict(probs)
    if high_critical_recall:
        scored["Critical"] *= bundle["critical_boost"]
    severity = max(scored, key=scored.get)
    return {
        "severity": severity,
        "confidence": float(probs[severity]),
        "probabilities": {k: float(probs[k]) for k in bundle["labels"]},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predict bug severity")
    ap.add_argument("title")
    ap.add_argument("description", nargs="?", default="")
    ap.add_argument("--high-recall", action="store_true", help="flag more bugs as Critical")
    a = ap.parse_args()
    r = predict(a.title, a.description, a.high_recall)
    print(f"Severity: {r['severity']}  (confidence {r['confidence']:.0%})")
    for k, v in r["probabilities"].items():
        print(f"  {k:8s} {v:.1%}")
