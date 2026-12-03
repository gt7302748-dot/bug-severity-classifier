"""Streamlit app: paste a bug report, get a predicted severity.

Run:  streamlit run app.py
"""
import json
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import InvalidBugReport, load_model, predict  # noqa: E402

st.set_page_config(page_title="Bug Severity Classifier", page_icon="🐞", layout="centered")
st.title("🐞 Bug Severity Classifier")
st.caption("Predicts Critical / Major / Minor from a bug report. Trained on 28,042 real bug reports "
           "from Apache Spark, HBase and Hadoop.")

EXAMPLES = {
    "— pick an example —": ("", ""),
    "Data loss": ("Region server crash causes data loss after split",
                  "After the split transaction fails, the daughter regions are never opened and rows written "
                  "during the split are lost. Cluster cannot recover without manual repair."),
    "Typo in docs": ("Fix typo in configuration documentation",
                     "The docs page says 'recieve' instead of 'receive' in the timeout section."),
    "Wrong query result": ("Join returns duplicate rows when broadcast threshold is exceeded",
                           "A left join on two DataFrames returns duplicated rows when the right side is larger "
                           "than the broadcast threshold."),
}

choice = st.selectbox("Try an example", list(EXAMPLES))
ex_title, ex_desc = EXAMPLES[choice]
title = st.text_input("Bug title *", value=ex_title, max_chars=300)
description = st.text_area("Description (optional)", value=ex_desc, height=160)
high_recall = st.toggle("High Critical-recall mode",
                        help="Flags more bugs as Critical. Catches 2.2x more critical bugs on the test set, "
                             "with more false alarms.")

if st.button("Predict severity", type="primary"):
    try:
        r = predict(title, description, high_critical_recall=high_recall)
    except InvalidBugReport as e:
        st.warning(str(e))
    except FileNotFoundError as e:
        st.error(str(e))
    else:
        icon = {"Critical": "🔴", "Major": "🟠", "Minor": "🟢"}[r["severity"]]
        st.subheader(f"{icon} {r['severity']}")
        st.write(f"Model confidence: **{r['confidence']:.0%}**")
        st.bar_chart({"probability": r["probabilities"]}, horizontal=True)
        if r["confidence"] < 0.5:
            st.info("Low confidence: a human should review this one.")

with st.expander("How good is the model?"):
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    t, b, h = m["test"], m["test_majority_baseline"], m["test_high_critical_recall_mode"]
    st.markdown(
        f"**Model:** {m['selected_model']}  \n"
        f"**Test set:** {m['dataset']['test']:,} unseen bug reports\n\n"
        f"| | Macro-F1 | Accuracy | Critical recall |\n|---|---|---|---|\n"
        f"| Always guess 'Major' | {b['macro_f1']:.3f} | {b['accuracy']:.1%} | {b['critical_recall']:.1%} |\n"
        f"| This model | {t['macro_f1']:.3f} | {t['accuracy']:.1%} | {t['critical_recall']:.1%} |\n"
        f"| This model, high Critical-recall mode | {h['macro_f1']:.3f} | {h['accuracy']:.1%} | {h['critical_recall']:.1%} |\n")
    st.image(str(ROOT / "reports" / "figures" / "confusion_matrix.png"))

load_model()  # warm the cache so the first prediction is fast
