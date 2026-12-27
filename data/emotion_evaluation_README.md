# Emotion evaluation dataset

This file documents `data/emotion_evaluation.csv`.

The examples are synthetic campus-helpdesk sentences written for this project.
They are not copied from live student complaints. Ground-truth labels were
assigned by the dataset author from the wording of each sentence. The
DistilBERT model being evaluated was not used to create those labels.

## Columns

- `id`: stable example identifier
- `group_id`: near-duplicate sentences share a group and stay in the same split
- `split`: `validation` or `test`
- `language`: `english`, `roman_urdu`, or `mixed`
- `text`: the sentence being scored
- `labels`: one or more GoEmotions labels separated by `|`

## Limitations

- The sentences are synthetic and shorter than many real complaints.
- Roman Urdu and mixed-language rows are included so performance can be
  reported separately. The selected model is trained for English.
- Multi-label emotion annotation is subjective. These labels are a project
  evaluation set, not a clinical or psychological assessment.
- Published GoEmotions scores from the model card are not reused as this
  project's evaluation result.
