"""Predict sentiment for a user-provided sentence."""
from pathlib import Path
import argparse
from joblib import load

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="English review text to classify")
    args = parser.parse_args()
    model_path = ROOT / "models/sentiment_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train the model first using src/train.py; see README.")
    model = load(model_path)
    print({"sentiment": model.predict([args.text])[0],
           "confidence": round(float(model.predict_proba([args.text]).max()), 4)})

if __name__ == "__main__":
    main()
