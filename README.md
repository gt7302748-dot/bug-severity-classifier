# 🐞 Bug Severity Classifier

An NLP model that reads a bug report and predicts its severity (**Critical**, **Major** or **Minor**). It was trained on **28,042 real bug reports** from the Apache Spark, HBase and Hadoop issue trackers, and comes with a Streamlit app and a **51-test pytest suite** written in QA style (functional, negative, boundary, data-quality and regression tests).

QA teams triage hundreds of new bug reports a week. A model that suggests a severity, and highlights reports that might be critical, helps the most urgent bugs reach a developer sooner.

## Results (test set: 4,207 unseen bug reports)

| Model | Macro-F1 | Accuracy | Critical recall |
|---|---|---|---|
| Always guess "Major" (baseline) | 0.283 | 73.8% | 0.0% |
| **Word + char TF-IDF + Logistic Regression** | **0.482** | 70.3% | 16.4% |
| Same model, *High Critical-recall mode* | 0.476 | 66.5% | **36.6%** |

- **Macro-F1 improves by +0.20 over the baseline.** Accuracy alone is misleading here: always guessing "Major" scores 73.8% because 74% of the bugs are Major, but it never finds a single critical bug.
- **High Critical-recall mode** multiplies the Critical probability by 3 (chosen on the validation set, not the test set). It catches **2.2× more critical bugs** for only −0.007 macro-F1. In bug triage, missing a critical bug costs more than a false alarm, so the app lets the user switch this mode on.

![Confusion matrix](reports/figures/confusion_matrix.png)

**Honest limitations.** Critical bugs are only 3.2% of the data, and reporters often disagree about Major vs Minor, so this is a hard task. The model is meant to *assist* triage, not replace it: the app flags any prediction below 50% confidence for human review. Full per-class results are in [`reports/classification_report.txt`](reports/classification_report.txt).

## Model comparison (validation set)

![Model comparison](reports/figures/model_comparison.png)

| Model | Macro-F1 | Critical recall |
|---|---|---|
| Majority-class baseline | 0.283 | 0.0% |
| TF-IDF + Logistic Regression (title only) | 0.455 | 25.6% |
| TF-IDF + Complement Naive Bayes | 0.456 | 12.0% |
| TF-IDF + Linear SVM | 0.472 | 10.5% |
| TF-IDF + Logistic Regression | 0.497 | 29.3% |
| **Word + char TF-IDF + Logistic Regression** ✅ | **0.506** | 23.3% |

Using the description as well as the title adds +0.04 macro-F1. Character n-grams help with class names, error codes and typos that are common in bug reports.

## Dataset

![Class distribution](reports/figures/class_distribution.png)

- **Source:** [GitBugs](https://github.com/av9ash/gitbugs) (Patil, 2025, CC BY 4.0). Real bug reports from Jira issue trackers.
- **Projects:** Apache Spark (20,275), HBase (5,403), Hadoop (2,503) = 28,181 raw reports
- **Labels:** Jira priority mapped to 3 classes: Blocker + Critical → **Critical**, Major → **Major**, Minor + Trivial → **Minor**. Blocker and Trivial are too rare to learn on their own.
- **Cleaning:** removed `{code}`/`{noformat}` blocks, stack-trace lines, URLs and Jira markup; lowercased; truncated to 3,000 characters; dropped 13 empty and 126 duplicate reports → **28,042** reports.
- **Split:** stratified 70 / 15 / 15 (train 19,629 · validation 4,206 · test 4,207), seed 42. The model and the Critical boost were chosen on validation only; the test set was used once at the end.

## Testing

The project is tested the way a QA engineer would test a product:

| Test file | Type | What it checks |
|---|---|---|
| `test_predict.py` | Functional, negative, boundary | Valid output and probabilities; empty/short/too-long input; wrong types; exact min/max length; Hindi, emoji, HTML and SQL-injection-like text |
| `test_data_quality.py` | Data validation | Required columns, allowed labels, no empty text, no duplicates, **no leakage between train and test**, split sizes, class balance, label mapping |
| `test_model_quality.py` | Regression | Model must beat the baseline and stay above a macro-F1 floor; high-recall mode must catch more critical bugs |
| `test_text_cleaning.py` | Unit | Code blocks, stack traces, URLs, truncation, non-string input |
| `test_app.py` | UI | App loads, prediction appears, empty title shows a warning instead of crashing, examples fill the form |

```
$ pytest -q
51 passed
```

**A bug the tests found:** a title made only of a Jira code block (`Error {code}...{code}`) cleans down to just "error". The first version of the test expected a prediction. The correct behaviour, which the code now has a test for, is a clear "too short" message instead of a guess based on almost no text.

## How to run

```bash
pip install -r requirements.txt

# use the trained model
streamlit run app.py
python src/predict.py "Region server crash causes data loss after split"
python src/predict.py --high-recall "Cluster fails to start after upgrade"

# run the tests
pytest

# reproduce everything from scratch (downloads ~27 MB of data, training takes ~3 min on a laptop CPU)
python src/prepare_data.py
python src/train.py
```

## Project structure

```
bug-severity-classifier/
├── app.py                      # Streamlit app
├── src/
│   ├── prepare_data.py         # download, clean, label, split
│   ├── text_utils.py           # text cleaning shared by training and prediction
│   ├── train.py                # compare 6 models, tune, evaluate, save model + charts
│   └── predict.py              # input validation + prediction (CLI and library)
├── tests/                      # 51 pytest tests
├── models/severity_model.joblib
├── data/processed/             # cleaned train / val / test splits (.csv.gz)
└── reports/
    ├── metrics.json
    ├── classification_report.txt
    └── figures/
```

## Next steps

- Fine-tune a transformer (e.g. DistilBERT) and compare against this baseline
- Add the project/component as a feature, and test how well a model trained on Spark generalises to HBase
- Retrain on newer reports and track metrics over time with the regression tests

## Author

**Gaurav Tyagi**, B.Tech CSE, Lovely Professional University · [LinkedIn](https://www.linkedin.com/in/Gauravtygi)

Dataset: Patil, A. (2025). *GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More.* arXiv:2504.09651. CC BY 4.0.
