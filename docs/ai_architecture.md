# AI architecture

The complaint pipeline lives in `ml/prediction.py` (`analyze_complaint`).

1. Empty text returns category Other and does not call the classifier.
2. `ml/preprocessing.py` cleans, tokenizes, removes stopwords, and lemmatizes.
3. The saved TF-IDF vectorizer and Multinomial Naive Bayes classifier predict one of six categories and a confidence score.
4. `ml/sentiment.py` scores the original text with VADER.
5. Priority uses the saved hybrid choice: safety rules and a second Naive Bayes model. The rule result is kept when it is more urgent.
6. The department comes from `department_offices` when the app is running, and from `CATEGORY_DEPARTMENT_MAP` when the model is used without the database.
7. Keyword extraction uses the same cleaned text.
8. `ml/explain.py` lists features that appear in the complaint and have a positive coefficient for the predicted class. If the model has no coefficients, the explanation says so.
9. `ml/summarize.py` keeps up to two original sentences. It does not add facts.
10. After the complaint row is committed, `app/ai_records.py` calls `ml/similarity.py`. Matches at or above `DUPLICATE_SIMILARITY_THRESHOLD` (default 0.34) are stored in `complaint_duplicates`. Rows are not merged or deleted.
11. Category, sentiment, priority, department, keywords, summary, explanation JSON, model version, and prediction time are stored on the complaint.

If explanation, summary, or duplicate detection raises an error, the complaint row remains saved.

## Models

| Piece | What it is | Where |
|---|---|---|
| Category | TF-IDF (1–2 grams) + Multinomial Naive Bayes | `models/complaint_classifier.pkl`, `models/tfidf_vectorizer.pkl` |
| Sentiment | VADER | `ml/sentiment.py` |
| Explanation | Positive coefficients of features present in the text | `ml/explain.py` |
| Summary | Extractive sentence selection | `ml/summarize.py` |
| Duplicates and admin semantic search | Cosine similarity on the saved TF-IDF vectors, plus a small campus-term expansion | `ml/similarity.py` |

The existing cleaner rewrites "wi-fi" to the tokens "wifi internet" before classification. A coefficient for "internet" can therefore appear for a complaint that only said "Wi-Fi". That token is part of the model input, not a sentence written by the explainer.

Semantic search is admin-only. It reads status words such as "unresolved" and category words such as "hostel" or "library", then ranks the remaining complaints. Students cannot open another student's complaint.

`USE_SENTENCE_TRANSFORMERS=1` switches embeddings only when that package imports. This environment uses TF-IDF.
