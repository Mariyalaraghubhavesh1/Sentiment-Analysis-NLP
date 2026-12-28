# Interview / Viva Questions — Sentiment Analysis with NLP

1. **What is sentiment analysis?**  
   It is an NLP task that identifies the opinion or emotional polarity expressed in text, such as positive or negative.

2. **Which dataset is used?**  
   The IMDB Dataset of 50K Movie Reviews from Kaggle. It contains review text and positive/negative labels. The user must download and provide the CSV before training.

3. **What is text preprocessing?**  
   It prepares raw text for analysis. This project removes missing/empty reviews and duplicate review text, normalizes labels, and lets the TF-IDF vectorizer tokenize and filter English stop words.

4. **What is TF-IDF?**  
   Term Frequency–Inverse Document Frequency weights terms by their frequency in a review and how informative they are across the corpus.

5. **Why use unigrams and bigrams?**  
   Unigrams represent individual words; bigrams capture two-word sequences such as short phrases and some local context.

6. **Why use Logistic Regression?**  
   It is an efficient, interpretable baseline for sparse text features and supports class probabilities.

7. **Why use a Pipeline?**  
   It keeps vectorization and classification together, ensuring the same fitted transformations are applied during training and prediction and reducing data leakage risk.

8. **Why split the dataset?**  
   Training data fits the model, while a separate test set estimates performance on unseen reviews.

9. **Why use stratified splitting?**  
   It approximately preserves the class proportions in both training and test partitions.

10. **What is accuracy?**  
    The fraction of test predictions that are correct. It can be misleading when classes are imbalanced.

11. **What is precision?**  
    Of the reviews predicted positive, the fraction that are truly positive.

12. **What is recall?**  
    Of the truly positive reviews, the fraction correctly identified as positive.

13. **What is F1-score?**  
    The harmonic mean of precision and recall. It balances both measures.

14. **What is a confusion matrix?**  
    A table comparing actual and predicted classes, showing true and false predictions for each class.

15. **Why set random_state=42?**  
    It makes the train/test split repeatable, supporting reproducible comparisons.

16. **Why use class_weight='balanced'?**  
    It adjusts class weights inversely to class frequency. Its usefulness should still be judged on held-out evaluation results.

17. **What is overfitting?**  
    When a model learns training-specific patterns and performs worse on unseen data.

18. **What are the model's limitations?**  
    Sarcasm, irony, context, mixed sentiment, spelling variation, and domain changes can reduce performance.

19. **Does confidence mean the prediction is certainly correct?**  
    No. It is a model-estimated probability and may be miscalibrated.

20. **What would you improve next?**  
    Compare alternative models, tune hyperparameters using cross-validation, inspect errors, assess calibration, and test on a suitable independent dataset.

## 45-second project explanation

“I built a sentiment-analysis workflow for movie reviews using Python and NLP. After validating the labeled IMDB review data, I split it into stratified training and test sets. I used TF-IDF with unigram and bigram features to convert text into numerical vectors, then trained a Logistic Regression classifier. I evaluate it using accuracy, precision, recall, F1-score, a classification report, and a confusion matrix. The trained pipeline can classify new review text. I have kept the dataset outside GitHub and documented the model's limitations. Performance figures are generated from a real run rather than assumed.”
