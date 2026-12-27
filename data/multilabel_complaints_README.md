# Multi-label complaint dataset

This file documents `data/multilabel_complaints.csv`.

## What the data is

The rows are **synthetic campus complaints**. They were written for training and
evaluating a multi-label category model. They are **not** private student
database records, and they must not be treated as a live campus census.

Some single-category English rows were reused from the existing synthetic
proposal dataset `data/complaints_dataset.csv`. Those reused rows keep a
`proposal-...` group id so near-duplicate paraphrases stay in the same split.

## Columns

| Column | Meaning |
| --- | --- |
| `id` | Stable row number |
| `group_id` | Related wordings share this id |
| `text` | Complaint wording |
| `categories` | One or more official categories, separated by `\|` |
| `language` | `english`, `roman_urdu`, or `mixed` |
| `split` | `train`, `validation`, or `test` |

The six official categories are the same names used by the existing Naive Bayes
classifier:

1. Technical Support
2. Fee & Payment
3. Admissions & Registration
4. Attendance
5. Classroom & Laboratory Facilities
6. Academic & Examination

## Coverage

The generator includes single-category, two-category, three-category, and
four-category complaints. It also includes ambiguous wording, spelling mistakes,
short and long complaints, negations, previously resolved problems, English,
Roman Urdu, and mixed-language text.

Challenging rows mention a category without complaining about it. Example:

`My WiFi is working properly but my attendance is incorrect.`

Expected label: `Attendance` only.

## Splits and leakage control

Splits are assigned by `group_id`, not by individual row. Near-duplicate
variations and proposal paraphrases stay together. The target split is about
70% training, 15% validation, and 15% held-out testing.

Vectorizers, thresholds, and any preprocessing fit must use training data only.
Thresholds are chosen on the validation split. The test split stays untouched
until the final evaluation.

## Limitations

- The labels are author-assigned synthetic labels, not independently audited
  campus tickets.
- Roman Urdu and mixed-language coverage is smaller than English coverage.
- Real student writing will differ from these generated examples.
- Published or training-set scores must not be copied as project accuracy.
  Only the saved evaluation file reports measured results.

Rebuild the dataset with:

```
.\.venv\Scripts\python.exe scripts\build_multilabel_dataset.py
```
