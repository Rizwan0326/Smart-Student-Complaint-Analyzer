# Model evaluation

Command: `python -m ml.train_proposal_model`

The saved category model is Multinomial Naive Bayes with a TF-IDF vectorizer fit on the training rows only. The split is stratified 80/20 with `random_state=42`. Five-fold stratified cross-validation reports macro F1. The numbers below are the run stored in `models/evaluation.json`.

Held-out test, 127 complaints:

| Metric | Score |
|---|---|
| Accuracy | 0.9921 |
| Macro precision | 0.9924 |
| Macro recall | 0.9921 |
| Macro F1 | 0.9921 |

Five-fold mean macro F1: 0.9984.

Priority was compared on the same file. Rules scored macro F1 0.7559 and High recall 0.5682. Naive Bayes scored 0.9518 and 0.8864. The hybrid, which keeps a rule when it is more urgent than the model, scored 0.9523 and 0.8864. The live app uses the hybrid.

These scores describe this labelled sample file. The category wording is distinct across the six classes, so the score is not a claim about unseen real complaints.
