"""Validate the corpus, make a reproducible split, and train the model."""

import hashlib
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import ROOT, prepare_text, script_counts

DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_PATH = ROOT / "models" / "language_pipeline.pkl"
LABELS = ["English", "Urdu"]
SEED = 42
TEST_FRACTION = 0.20


def dataset_fingerprint(path=DATA_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path=DATA_PATH):
    dataset = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(dataset.columns) != ["text", "language"]:
        raise ValueError("The CSV must have the columns text and language, in that order.")
    dataset["text"] = dataset["text"].str.strip()
    dataset["language"] = dataset["language"].str.strip()
    dataset["normalized"] = dataset["text"].map(prepare_text)
    dataset = dataset[dataset["normalized"].ne("") & dataset["language"].isin(LABELS)].copy()

    def matches_label(row):
        counts = script_counts(row["normalized"])
        expected = "latin" if row["language"] == "English" else "arabic"
        return counts[expected] >= 3 and counts[expected] == sum(counts.values())

    dataset = dataset[dataset.apply(matches_label, axis=1)] if not dataset.empty else dataset
    dataset = dataset.drop_duplicates(subset="normalized").reset_index(drop=True)
    if any(dataset["language"].eq(label).sum() < 5 for label in LABELS):
        raise ValueError("The cleaned dataset needs at least five usable rows per class.")
    return dataset


def split_dataset(dataset):
    return train_test_split(
        dataset, test_size=TEST_FRACTION, random_state=SEED, stratify=dataset["language"]
    )


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(1, 4), preprocessor=prepare_text, lowercase=False
        )),
        ("classifier", MultinomialNB(alpha=0.1)),
    ])


def main():
    dataset = load_dataset()
    train, test = split_dataset(dataset)
    pipeline = build_pipeline()
    pipeline.fit(train["text"], train["language"])
    pipeline.dataset_sha256_ = dataset_fingerprint()
    pipeline.training_size_ = len(train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH.name}. Training rows: {len(train)}. Held-out rows: {len(test)}.")


if __name__ == "__main__":
    main()
