# NER training dataset

This file documents `data/ner_dataset.jsonl`.

## Origin

The rows are **synthetic campus examples** written for model training.
They are not private student records.
They are not copied from live complaints.

The generator is `scripts/build_ner_dataset.py`.

## Annotation guidelines

- `Lab 5`, `Room 204`, `Classroom 12`, `Lecture Hall 3`, and `Room B-201` are `ROOM`.
- `Computer Lab`, `Library`, `Cafeteria`, `Hostel`, `Parking Area`, and `Main Gate` without a room number are `LOCATION`.
- `Block A`, `Academic Building`, `Admin Block`, and `Engineering Block` are `BUILDING`.
- Equipment names such as projector, air conditioner, computer, printer, ceiling fan, router, and smart board are `EQUIPMENT`.
- Course titles are `COURSE`. Course codes such as `CS-301` and `CS325` are `COURSE_CODE`.
- Calendar expressions are `DATE`. Clock and day-part expressions are `TIME`.
- Fee amounts, phone numbers, registration numbers, passwords, and banking details are not annotated.
- Overlapping spans are not allowed. The longer official span is kept.

Offsets are zero-based with an exclusive end. Every entity satisfies `text[start:end] == entity_text`.

## Splits

Related template families share a `group_id` and stay in one split.
The split is grouped 70/15/15 with `random_state=42`.
Some held-out rows use unseen room numbers, buildings, course codes, and equipment names.

Examples: 4020
Languages: {'roman': 1267, 'mixed': 1352, 'english': 1401}
Splits: {'test': 598, 'train': 2822, 'validation': 600}
Categories: {'Fee & Payment': 621, 'Admissions & Registration': 672, 'Attendance': 700, 'Classroom & Laboratory Facilities': 646, 'Academic & Examination': 680, 'Technical Support': 701}
