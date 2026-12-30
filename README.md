# Sentiment Analysis with NLP — IMDB Movie Reviews

[![Python project checks](https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP/actions/workflows/python-checks.yml/badge.svg)](https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP/actions/workflows/python-checks.yml) · [Training code](src/train.py) · [Prediction code](src/predict.py) · [Notebook](notebooks/01_sentiment_analysis.ipynb) · [Interview Q&A](docs/INTERVIEW_QA.md) · [MIT License](LICENSE)

A reproducible binary text-classification project that analyzes movie-review sentiment using **TF-IDF features and Logistic Regression**. It includes data validation, preprocessing, stratified evaluation, a saved inference pipeline, a Jupyter notebook, and interview preparation.

**Author:** Mariyala Raghubhavesh  
**Focus:** Natural Language Processing (NLP), text classification, model evaluation

> **Dataset note:** Download the IMDB CSV from Kaggle and supply it locally. It is intentionally not committed to this repository. No accuracy or other model score is claimed until training has been run on the real dataset.

## Project workflow

1. Load and validate the labeled review CSV.
2. Remove empty reviews, missing labels, and duplicate review text.
3. Split data into stratified training and test sets.
4. Convert text to sparse TF-IDF unigram/bigram features.
5. Train a Logistic Regression classifier.
6. Evaluate with accuracy, precision, recall, F1-score, classification report, and confusion matrix.
7. Save the fitted pipeline and test predictions.
8. Predict sentiment for new review text.

## Dataset

Download [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) from Kaggle and place the CSV at:

```text
data/IMDB Dataset.csv
```

Expected columns are `review` and `sentiment` (`positive` or `negative`). See [data/README.md](data/README.md). Do not upload the dataset to GitHub.

## Tech stack

Python 3.10+, pandas, scikit-learn, joblib, Jupyter Notebook.

## Run locally

```bash
git clone https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP.git
cd Sentiment-Analysis-NLP
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data "data/IMDB Dataset.csv"
python src/predict.py --text "The story was engaging and the acting was excellent."
```

## Outputs

After training on the supplied dataset, the script creates `models/sentiment_pipeline.joblib`, `outputs/metrics.json`, and `outputs/test_predictions.csv`. Generated model files and review data are excluded from Git.

## Repository structure

```text
Sentiment-Analysis-NLP/
├── .github/workflows/python-checks.yml
├── data/README.md
├── docs/INTERVIEW_QA.md
├── notebooks/01_sentiment_analysis.ipynb
├── screenshots/README.md
├── src/predict.py
├── src/train.py
├── tests/test_pipeline.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Evaluation and limitations

The held-out test set is stratified. The program calculates accuracy, positive-class precision, recall, F1, a classification report, and a confusion matrix. Actual results depend on the dataset and environment; run training to generate them.

TF-IDF has limited contextual understanding. Sarcasm, irony, negation, mixed opinions, and domain shift can affect predictions. This educational model is designed for English movie reviews, not high-stakes decisions.

## Screenshots

See [screenshot capture instructions](screenshots/README.md). Only genuine output from a real training run should be presented.

## Notebook and interview preparation

- [Jupyter / Google Colab notebook](notebooks/01_sentiment_analysis.ipynb)
- [Interview and viva questions](docs/INTERVIEW_QA.md)

## Portfolio overview

Explore the Data Science projects in the [central project index](https://github.com/Mariyalaraghubhavesh1/Exploratory-Data-Analysis/blob/main/PORTFOLIO.md).

## Automated checks

GitHub Actions validates source code, tests, and notebook structure. It does not claim a model score without the user-supplied dataset.

## License

Distributed under the [MIT License](LICENSE).
