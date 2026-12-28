"""Fast offline smoke tests using tiny illustrative text samples, not IMDB benchmark data."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.train import build_model, load_dataset


class SentimentPipelineTests(unittest.TestCase):
    def test_load_dataset_cleans_and_validates(self):
        # Use distinct reviews because load_dataset intentionally removes duplicate text.
        frame = pd.DataFrame({
            "review": [
                "wonderful acting and story",
                "excellent acting and story",
                "terrible acting and story",
                "awful acting and story",
            ],
            "sentiment": ["positive", "positive", "negative", "negative"],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            frame.to_csv(path, index=False)
            reviews, labels = load_dataset(path)
        self.assertEqual(len(reviews), 4)
        self.assertEqual(set(labels), {"positive", "negative"})

    def test_model_fits_and_predicts_both_classes(self):
        reviews = [
            "wonderful excellent lovely amazing film",
            "great enjoyable brilliant lovely movie",
            "excellent wonderful story and acting",
            "amazing great performances and story",
            "terrible awful boring disappointing film",
            "bad dull horrible boring movie",
            "awful terrible story and acting",
            "disappointing bad performances and story",
        ]
        labels = ["positive"] * 4 + ["negative"] * 4
        model = build_model(max_features=1000)
        model.fit(reviews, labels)
        predictions = model.predict([
            "wonderful lovely excellent film",
            "terrible boring awful movie",
        ])
        self.assertEqual(list(predictions), ["positive", "negative"])
        self.assertEqual(set(model.classes_), {"positive", "negative"})


if __name__ == "__main__":
    unittest.main()
