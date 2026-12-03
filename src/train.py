"""Train and compare severity classifiers; save the best one and its evaluation.

Model selection uses the VALIDATION set only. The TEST set is scored once, at the end.

Run:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
LABELS = ["Critical", "Major", "Minor"]
SEED = 42

# Chart colours (validated default data-viz palette)
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=150_000)


def word_char_tfidf():
    return FeatureUnion([
        ("word", word_tfidf()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=150_000)),
    ])


def candidates():
    """name -> (pipeline factory, text column, grid of C values)."""
    return {
        "Majority-class baseline": (lambda c: Pipeline([("tfidf", word_tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]), "text", [None]),
        "TF-IDF + Logistic Regression (summary only)": (lambda c: Pipeline([("tfidf", word_tfidf()), ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=3000))]), "summary_clean", [0.5, 1, 2, 4]),
        "TF-IDF + Complement Naive Bayes": (lambda c: Pipeline([("tfidf", word_tfidf()), ("clf", ComplementNB(alpha=c))]), "text", [0.1, 0.3, 1.0]),
        "TF-IDF + Logistic Regression": (lambda c: Pipeline([("tfidf", word_tfidf()), ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=3000))]), "text", [0.5, 1, 2, 4]),
        "TF-IDF + Linear SVM": (lambda c: Pipeline([("tfidf", word_tfidf()), ("clf", LinearSVC(C=c, class_weight="balanced"))]), "text", [0.05, 0.1, 0.3, 1]),
        "Word + char TF-IDF + Logistic Regression": (lambda c: Pipeline([("tfidf", word_char_tfidf()), ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=3000))]), "text", [0.5, 1, 2]),
    }


def predict_with_boost(pipe, texts, boost):
    proba = pipe.predict_proba(texts)
    classes = list(pipe.classes_)
    proba[:, classes.index("Critical")] *= boost
    return np.array(classes)[proba.argmax(axis=1)]


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "critical_recall": recall_score(y_true, y_pred, labels=["Critical"], average="macro", zero_division=0),
    }


def main():
    train = pd.read_csv(DATA / "train.csv.gz").fillna("")
    val = pd.read_csv(DATA / "val.csv.gz").fillna("")
    test = pd.read_csv(DATA / "test.csv.gz").fillna("")

    results = []
    best = None
    for name, (make, col, grid) in candidates().items():
        best_for_model = None
        for c in grid:
            pipe = make(c).fit(train[col], train["severity"])
            s = scores(val["severity"], pipe.predict(val[col]))
            if best_for_model is None or s["macro_f1"] > best_for_model[1]["macro_f1"]:
                best_for_model = (c, s, pipe)
        c, s, pipe = best_for_model
        results.append({"model": name, "input": col, "best_param": c, **{f"val_{k}": round(v, 4) for k, v in s.items()}})
        print(f"{name:45s} param={c!s:5s} val macro-F1={s['macro_f1']:.3f} acc={s['accuracy']:.3f} critical recall={s['critical_recall']:.3f}")
        if name != "Majority-class baseline" and (best is None or s["macro_f1"] > best[2]["macro_f1"]):
            best = (name, col, s, c, make, pipe)

    name, col, _, c, make, val_pipe = best
    print(f"\nBest on validation: {name} (param={c})")

    # Critical boost: multiply P(Critical) by w. Pick the largest w (on VALIDATION) that costs
    # at most 0.02 macro-F1 - catches more critical bugs for a small overall cost.
    boost_table, base_f1 = [], None
    for w in [1, 1.5, 2, 2.5, 3, 4, 5]:
        s_w = scores(val["severity"], predict_with_boost(val_pipe, val[col], w))
        base_f1 = s_w["macro_f1"] if w == 1 else base_f1
        boost_table.append({"boost": w, **{k: round(v, 4) for k, v in s_w.items()}})
    critical_boost = max(r["boost"] for r in boost_table if r["macro_f1"] >= base_f1 - 0.02)
    print("Critical boost chosen on validation:", critical_boost)

    # Final model: refit chosen setup on train+val. SVMs get calibrated so the app can show confidence.
    full = pd.concat([train, val])
    final = make(c)
    if isinstance(final.named_steps["clf"], LinearSVC):
        final.set_params(clf=CalibratedClassifierCV(LinearSVC(C=c, class_weight="balanced"), cv=5))
    final.fit(full[col], full["severity"])

    y_pred = final.predict(test[col])
    test_scores = scores(test["severity"], y_pred)
    y_boost = predict_with_boost(final, test[col], critical_boost)
    test_boost_scores = scores(test["severity"], y_boost)
    report_boost = classification_report(test["severity"], y_boost, labels=LABELS, digits=3)
    cm_boost = confusion_matrix(test["severity"], y_boost, labels=LABELS)
    base = DummyClassifier(strategy="most_frequent").fit(full[col], full["severity"])
    base_scores = scores(test["severity"], base.predict(test[col]))
    report = classification_report(test["severity"], y_pred, labels=LABELS, digits=3)
    cm = confusion_matrix(test["severity"], y_pred, labels=LABELS)
    print("\nTEST SET\n" + report)
    print("Confusion matrix (rows=true, cols=predicted)", LABELS, "\n", cm)

    MODELS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "input": col, "labels": LABELS, "model_name": name, "param": c,
                 "critical_boost": critical_boost},
                MODELS / "severity_model.joblib", compress=3)

    metrics = {
        "selected_model": name, "selected_param": c,
        "dataset": {"train": len(train), "val": len(val), "test": len(test),
                    "class_counts_all": pd.concat([train, val, test])["severity"].value_counts().to_dict()},
        "validation_comparison": results,
        "critical_boost_validation": boost_table,
        "critical_boost_selected": critical_boost,
        "test": {k: round(v, 4) for k, v in test_scores.items()},
        "test_high_critical_recall_mode": {k: round(v, 4) for k, v in test_boost_scores.items()},
        "test_confusion_matrix_high_critical_recall_mode": cm_boost.tolist(),
        "test_majority_baseline": {k: round(v, 4) for k, v in base_scores.items()},
        "test_confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS / "classification_report.txt").write_text(
        f"Model: {name} (param={c})\nTest set: {len(test)} bug reports\n\n{report}\n"
        f"Confusion matrix (rows = true, columns = predicted), order {LABELS}:\n{cm}\n\n"
        f"--- High Critical-recall mode (P(Critical) x {critical_boost}, chosen on validation) ---\n\n"
        f"{report_boost}\nConfusion matrix:\n{cm_boost}\n")
    print(f"\nTEST high Critical-recall mode (x{critical_boost})\n" + report_boost)
    make_figures(pd.concat([train, val, test]), results, cm)


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc"); ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)


def make_figures(all_df, results, cm):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED})

    # 1) Class distribution (single series -> one hue, direct labels)
    counts = all_df["severity"].value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.barh(counts.index[::-1], counts.values[::-1], color=BLUE, height=0.55)
    for y, v in enumerate(counts.values[::-1]):
        ax.text(v + 250, y, f"{v:,} ({v / counts.sum():.1%})", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, counts.max() * 1.3); _style(ax)
    ax.set_title("Bug reports per severity class (Spark, HBase, Hadoop)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=160); plt.close(fig)

    # 2) Model comparison on validation: macro-F1 and Critical recall (2 series, legend + colours fixed)
    r = pd.DataFrame(results)
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.barh(y + 0.2, r["val_macro_f1"], height=0.36, color=BLUE, label="Macro-F1")
    ax.barh(y - 0.2, r["val_critical_recall"], height=0.36, color=ORANGE, label="Critical recall")
    for i, row in r.iterrows():
        ax.text(row["val_macro_f1"] + 0.01, i + 0.2, f"{row['val_macro_f1']:.2f}", va="center", fontsize=8, color=INK)
        ax.text(row["val_critical_recall"] + 0.01, i - 0.2, f"{row['val_critical_recall']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, r["model"]); ax.set_xlim(0, 1); _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Model comparison on the validation set", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=160); plt.close(fig)

    # 3) Confusion matrix, row-normalised (sequential blue)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#2370cd", "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.5 else INK)
    ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_title("Test set confusion matrix", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
