"""Download and prepare the bug report dataset.

Source: GitBugs (Patil, 2025, CC BY 4.0) - https://github.com/av9ash/gitbugs
Projects used: Apache Spark, Apache HBase, Apache Hadoop (Jira issue trackers),
because their Priority field uses the Blocker/Critical/Major/Minor/Trivial scale.

Run:  python src/prepare_data.py
"""
from pathlib import Path
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from text_utils import clean_text

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Pinned to a fixed commit so results are reproducible
COMMIT = "eadf2d6794990a1aaa26d0ae15391f29f8969301"
BASE = f"https://raw.githubusercontent.com/av9ash/gitbugs/{COMMIT}"
SOURCES = {
    "spark": "spark/spark_bugs.csv",
    "hbase": "hbase/hbase_bugs.csv",
    "hadoop": "hadoop/hadoop_bugs.csv",
}

# Jira priority -> 3 severity classes (Blocker & Trivial are too rare on their own)
LABEL_MAP = {
    "Blocker": "Critical",
    "Critical": "Critical",
    "Major": "Major",
    "Minor": "Minor",
    "Trivial": "Minor",
}
SEED = 42


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, path in SOURCES.items():
        dest = RAW / f"{name}_bugs.csv"
        if not dest.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{BASE}/{path}", dest)


def load_raw() -> pd.DataFrame:
    frames = []
    for name in SOURCES:
        df = pd.read_csv(RAW / f"{name}_bugs.csv")
        df["project"] = name
        frames.append(df[["Issue id", "project", "Summary", "Description", "Priority"]])
    return pd.concat(frames, ignore_index=True)


def build_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"raw_rows": len(df)}
    df = df.rename(columns={"Issue id": "issue_id", "Summary": "summary",
                            "Description": "description", "Priority": "priority"})
    df = df[df["priority"].isin(LABEL_MAP)]
    log["after_known_priority"] = len(df)
    df = df.dropna(subset=["summary"])
    df["description"] = df["description"].fillna("")
    df["text"] = (df["summary"].astype(str) + ". " + df["description"].astype(str)).map(clean_text)
    df["summary_clean"] = df["summary"].astype(str).map(clean_text)
    df = df[df["text"].str.len() >= 10]
    log["after_empty_removed"] = len(df)
    df = df.drop_duplicates(subset=["text"])
    log["after_duplicates_removed"] = len(df)
    df["severity"] = df["priority"].map(LABEL_MAP)
    return df[["issue_id", "project", "priority", "severity", "summary_clean", "text"]].reset_index(drop=True), log


def split(df: pd.DataFrame):
    train, temp = train_test_split(df, test_size=0.30, stratify=df["severity"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["severity"], random_state=SEED)
    return train, val, test


def main():
    download()
    df, log = build_dataset(load_raw())
    train, val, test = split(df)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv.gz", index=False)
    print("Cleaning log:", log)
    print("Class counts:", df["severity"].value_counts().to_dict())
    print("Original priorities:", df["priority"].value_counts().to_dict())
    print(f"Split sizes: train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
