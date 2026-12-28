"""Train and evaluate a TF-IDF + Logistic Regression sentiment model."""
from pathlib import Path
import argparse, json
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/IMDB Dataset.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    path = Path(args.data)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See README for download instructions.")

    df = pd.read_csv(path)
    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"])
    X = df["review"].astype(str)
    y = df["sentiment"].astype(str).str.strip().str.lower()
    if not set(y.unique()).issubset({"positive", "negative"}):
        raise ValueError("sentiment values must be positive or negative")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2), min_df=2)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", pos_label="positive", zero_division=0
    )
    metrics = {
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "positive_precision": float(precision),
        "positive_recall": float(recall),
        "positive_f1": float(f1),
        "confusion_matrix_labels": ["negative", "positive"],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["negative", "positive"]).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0)
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    dump(model, ROOT / "models/sentiment_pipeline.joblib")
    (ROOT / "outputs/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k != "classification_report"}, indent=2))

if __name__ == "__main__":
    main()
