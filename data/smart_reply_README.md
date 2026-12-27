# Smart reply training dataset

This file documents `data/smart_reply_dataset.csv`.

## Origin

The rows are **synthetic campus examples** written for model training.
They are not private student records.
They are not copied from live complaints.
They are not historical staff replies.

The generator is `scripts/build_smart_reply_dataset.py`.

## Purpose

The labels are **response intents**: the next information or review action a
staff member may need. They are not complaint categories.

Several intents appear inside the same official category so the model learns
the required next action instead of repeating category classification.

Official categories used while generating examples:

- Technical Support
- Fee & Payment
- Admissions & Registration
- Attendance
- Classroom & Laboratory Facilities
- Academic & Examination

## Columns

- `id`
- `complaint_text`
- `response_intent`
- `language` (`english`, `roman`, `mixed`)
- `group_id`
- `split` (`train`, `validation`, `test`)

Related paraphrases, spelling variants, and prefixes share a `group_id`.
A group stays in one split so near-duplicate template families do not leak
between training, validation, and testing.

## Response intents

- Request Payment Reference
- Request Attendance Details
- Request Course Information
- Request Examination Details
- Request Technical Error Details
- Request Device Information
- Request Classroom Location
- Request Registration Details
- Request Supporting Documents
- Request Additional Information
- Acknowledge Complaint
- Urgent Human Review
- Multiple Issues Review

The examples include short complaints, spelling mistakes, ambiguous wording,
negations, resolved issues, and complaints with more than one issue.

## Interpreting evaluation and review counts

The confidence threshold is selected on validation groups. Each comparison
fold fits its own TF-IDF vocabulary and inverse document frequencies.
The saved classifier predicts an intent. The application then decides which
drafts a person may use.

- `coverage` measures the fraction of held-out scores at or above the threshold.
- `below_threshold_rate` measures the fraction below it.
- `manual_review_rate` also includes urgent cases, counting each case once.
  A safety rule or an Urgent Human Review prediction can trigger that flag.
- `urgent_false_positives` and `urgent_missed` compare the combined flags with
  the synthetic reference labels. They do not measure real campus outcomes.

A low-confidence ordinary complaint requires a manually written response.
Urgent complaints show only urgent templates for a person to review. Neither
path changes complaint priority or sends a response. Acceptance and edits are
counted only when a selected draft is sent through the usual reply form.

## Limits

Synthetic wording cannot cover every real campus complaint.
A trained intent is a recommendation for staff review.
It is not a generated official reply and it is not sent automatically.
