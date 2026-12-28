"""Train and evaluate a TF-IDF + Logistic Regression sentiment classifier.

The model is trained only when the user supplies the real IMDB CSV dataset.
No benchmark metrics are hard-coded or fabricated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["negative", "positive"]


def load_dataset(path: Path) -> tuple[pd.Series, pd.Series]:
    """Load and validate the expected IMDB review CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download the IMDB CSV and follow data/README.md."
        )
    frame = pd.read_csv(path)
    required = {"review", "sentiment"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    frame = frame.dropna(subset=["review", "sentiment"]).copy()
    frame["review"] = frame["review"].astype(str).str.strip()
    frame["sentiment"] = frame["sentiment"].astype(str).str.strip().str.lower()
    frame = frame[(frame["review"] != "") & (frame["sentiment"] != "")]
    frame = frame.drop_duplicates(subset=["review"])

    unexpected = sorted(set(frame["sentiment"].unique()).difference(LABELS))
    if unexpected:
        raise ValueError(
            f"Unexpected sentiment labels: {unexpected}. Expected only {LABELS}."
        )
    if frame["sentiment"].nunique() != 2:
        raise ValueError("Both positive and negative sentiment classes are required.")
    if frame["sentiment"].value_counts().min() < 2:
        raise ValueError("Each sentiment class needs at least two examples.")

    return frame["review"], frame["sentiment"]


def build_model(max_features: int = 50000) -> Pipeline:
    """Create a reproducible sparse-text classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/IMDB Dataset.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=50000)
    args = parser.parse_args()

    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5")
    if args.max_features < 100:
        parser.error("--max-features must be at least 100")

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    reviews, labels = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        reviews,
        labels,
        test_size=args.test_size,
        random_state=42,
        stratify=labels,
    )

    model = build_model(args.max_features)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", pos_label="positive", zero_division=0
    )
    metrics = {
        "dataset_file": data_path.name,
        "total_clean_reviews": int(len(reviews)),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "test_size": args.test_size,
        "random_state": 42,
        "vectorizer": "TF-IDF (unigrams and bigrams)",
        "classifier": "Logistic Regression",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "positive_precision": float(precision),
        "positive_recall": float(recall),
        "positive_f1": float(f1),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }

    model_dir = ROOT / "models"
    output_dir = ROOT / "outputs"
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    dump(model, model_dir / "sentiment_pipeline.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {"review": X_test.to_numpy(), "actual": y_test.to_numpy(), "predicted": predictions}
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    print("TRAINING AND EVALUATION COMPLETED")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print(f"Model saved to: {model_dir / 'sentiment_pipeline.joblib'}")
    print(f"Metrics saved to: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
