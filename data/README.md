# Dataset setup

1. Open the [IMDB Dataset of 50K Movie Reviews on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
2. Sign in to Kaggle and download the dataset ZIP.
3. Extract the CSV file named `IMDB Dataset.csv`.
4. Place it in this folder so the path is `data/IMDB Dataset.csv`.
5. Run the training command from the repository root:

```bash
python src/train.py --data "data/IMDB Dataset.csv"
```

The CSV must contain `review` and `sentiment` columns, with sentiment values `positive` and `negative`.

**Do not commit or upload the dataset to GitHub.** Keep the data local; `.gitignore` excludes files in this folder.
