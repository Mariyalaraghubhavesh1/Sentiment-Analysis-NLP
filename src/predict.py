"""Predict sentiment using the pipeline produced by src/train.py."""
from __future__ import annotations

import argparse
from pathlib import Path

from joblib import load

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"


def predict_sentiment(text: str) -> dict[str, str | float]:
    if not text.strip():
        raise ValueError("Review text cannot be empty.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run src/train.py with the IMDB dataset first."
        )
    model = load(MODEL_PATH)
    probabilities = model.predict_proba([text])[0]
    classes = list(model.classes_)
    best_index = int(probabilities.argmax())
    return {
        "sentiment": str(classes[best_index]),
        "confidence": round(float(probabilities[best_index]), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="English review text to classify")
    args = parser.parse_args()
    print(predict_sentiment(args.text))


if __name__ == "__main__":
    main()
