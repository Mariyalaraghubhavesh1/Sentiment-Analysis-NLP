# Sentiment Analysis with NLP — IMDB Movie Reviews

[![Python project checks](https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP/actions/workflows/python-checks.yml/badge.svg)](https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP/actions/workflows/python-checks.yml) · [Training code](src/train.py) · [Prediction code](src/predict.py) · [Notebook](notebooks/01_sentiment_analysis.ipynb) · [Interview Q&A](docs/INTERVIEW_QA.md)

A reproducible binary text-classification project that analyzes movie-review sentiment using **TF-IDF features and Logistic Regression**. It includes data validation, preprocessing, stratified evaluation, a saved inference pipeline, a Jupyter notebook, and interview preparation.

**Author:** Mariyala Raghubhavesh  
**Focus:** Natural Language Processing (NLP), text classification, model evaluation

> Dataset note: the IMDB CSV must be downloaded by the user from Kaggle and supplied locally. It is intentionally not committed to this repository. No accuracy or other model score is claimed until training has been run on the real dataset.

## Project workflow

1. Load and validate the labeled review CSV.
2. Remove empty reviews, missing labels, and duplicate review text.
3. Split data into stratified training and test sets.
4. Convert text to sparse TF-IDF unigram/bigram features.
5. Train a Logistic Regression classifier.
6. Evaluate using accuracy, precision, recall, F1-score, classification report, and confusion matrix.
7. Save the fitted pipeline and test predictions.
8. Predict sentiment for new review text.

## Dataset

Download **IMDB Dataset of 50K Movie Reviews** from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

Place the downloaded CSV at:

```text
data/IMDB Dataset.csv
```

Expected columns:
- `review`: English movie-review text
- `sentiment`: `positive` or `negative`

See [data/README.md](data/README.md) for the exact setup steps. Do not upload the dataset to GitHub.

## Tech stack

Python 3.10+, pandas, scikit-learn, joblib, Jupyter Notebook.

## Run locally

```bash
git clone https://github.com/Mariyalaraghubhavesh1/Sentiment-Analysis-NLP.git
cd Sentiment-Analysis-NLP

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train.py --data "data/IMDB Dataset.csv"
python src/predict.py --text "The story was engaging and the acting was excellent."
```

Optional training controls:

```bash
python src/train.py --data "data/IMDB Dataset.csv" --test-size 0.2 --max-features 50000
```

## Outputs

After a successful run, the script creates:

- `models/sentiment_pipeline.joblib` — fitted TF-IDF and classifier pipeline
- `outputs/metrics.json` — actual evaluation metrics and confusion matrix
- `outputs/test_predictions.csv` — held-out review text, actual label, and predicted label

These generated files are excluded from Git to avoid committing model binaries or review data.

## Repository structure

```text
Sentiment-Analysis-NLP/
├── .github/workflows/python-checks.yml
├── data/README.md
├── docs/INTERVIEW_QA.md
├── notebooks/01_sentiment_analysis.ipynb
├── src/
│   ├── predict.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Evaluation

The held-out test set is stratified and the program calculates accuracy, positive-class precision, recall and F1, plus a full classification report and confusion matrix. The random seed is fixed for reproducibility. Actual results depend on the supplied dataset and environment; run the workflow to generate them.

## Limitations and responsible use

- TF-IDF is a bag-of-words representation and has limited understanding of context.
- Sarcasm, irony, negation, mixed opinions, and domain shift can affect predictions.
- The model is designed for English movie reviews, not every text domain or language.
- Confidence is a model probability, not a guarantee that a prediction is correct.
- This is an educational portfolio project, not a moderation or high-stakes decision system.

## Notebook and interview preparation

- [Jupyter / Google Colab notebook](notebooks/01_sentiment_analysis.ipynb)
- [Interview and viva questions](docs/INTERVIEW_QA.md)


## Portfolio overview

Explore the complete four-project Data Science portfolio in the [central project index](https://github.com/Mariyalaraghubhavesh1/Exploratory-Data-Analysis/blob/main/PORTFOLIO.md).
