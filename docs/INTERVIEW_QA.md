# Interview / Viva Questions — Sentiment Analysis with NLP

1. **What is sentiment analysis?** It is an NLP task that classifies opinions in text, for example as positive or negative.
2. **Which dataset is used?** The project is designed for the Kaggle IMDB Dataset of 50K Movie Reviews. The full CSV is not stored in GitHub and must be downloaded by the user before full training.
3. **What is TF-IDF?** Term Frequency–Inverse Document Frequency weights words by their frequency in a review and how informative they are across the corpus.
4. **Why use unigrams and bigrams?** Unigrams capture single words; bigrams capture adjacent two-word phrases and some local context.
5. **Why Logistic Regression?** It is a strong, efficient baseline for sparse text features and can produce class-probability estimates.
6. **Why use a Pipeline?** It keeps text vectorization and classification together and ensures the same learned transformation is applied at prediction time.
7. **Why split training and test data?** The test partition estimates how the fitted workflow performs on unseen examples.
8. **Why stratify the split?** It preserves approximate class proportions in both partitions.
9. **What is accuracy?** The fraction of all predictions that are correct.
10. **What is precision?** Among reviews predicted positive, the fraction that are actually positive.
11. **What is recall?** Among actually positive reviews, the fraction correctly predicted positive.
12. **What is F1-score?** The harmonic mean of precision and recall.
13. **What is a confusion matrix?** A table of actual versus predicted classes that shows correct and incorrect classifications.
14. **Why remove duplicate reviews?** Duplicates can give repeated text disproportionate influence and may leak across data partitions.
15. **Why set a random seed?** A fixed seed makes the split repeatable for easier comparison.
16. **What does class_weight='balanced' do?** It adjusts class weights inversely to their frequency in the training data.
17. **What is overfitting?** Learning patterns specific to training examples that do not generalize well to unseen data.
18. **What are the model's limitations?** Sarcasm, irony, context, mixed opinions, spelling variation, and domain shift can reduce performance.
19. **Does probability mean certainty?** No. A model probability is an estimate and may be miscalibrated.
20. **What would you improve next?** Compare models, tune parameters with cross-validation, inspect errors, assess calibration, and test on independent data.

## 45-second project explanation

“I prepared a sentiment-analysis workflow for movie reviews using Python and NLP. The workflow validates the labeled review data, makes a stratified train/test split, converts text into TF-IDF unigram and bigram features, and trains a Logistic Regression classifier. It calculates accuracy, precision, recall, F1-score, a classification report, and a confusion matrix, then saves a fitted pipeline for new-review predictions. I also added offline smoke tests so the code can be checked without distributing the full dataset. Full IMDB performance figures are generated only after training on the actual Kaggle CSV.”
