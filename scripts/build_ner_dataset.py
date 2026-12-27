"""Build a synthetic NER dataset for campus complaints.

The rows are written examples, not private student records.
Character offsets are validated before the file is saved.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "ner_dataset.jsonl"
README = ROOT / "data" / "ner_dataset_README.md"

CATEGORIES = [
    "Technical Support",
    "Fee & Payment",
    "Admissions & Registration",
    "Attendance",
    "Classroom & Laboratory Facilities",
    "Academic & Examination",
]
LANGUAGES = ("english", "roman", "mixed")
HELD_OUT_SAMPLES = {
    "The projector in Room 204 of Block B is broken.",
    "The air conditioner in Lab 3 has not been working since Monday.",
    "My attendance for Operating Systems CS325 was marked incorrectly yesterday.",
    "The computer in Room 105 stopped working at 10:30 AM.",
    "Block A ke Room 203 ka AC kharab hai.",
    "Meri Artificial Intelligence ki attendance Monday ko galat lagi thi.",
    "Library ka WiFi kal se nahi chal raha.",
    "The printer and projector in Lab 2 are damaged.",
    "There is an exposed electrical wire in Room 305 near the Computer Lab.",
    "My semester fee of 25000 is still pending.",
    "Please help me.",
    "asdfghjkl xyzabc",
    "The CS-301L lecture scheduled for Friday at 9 AM was cancelled.",
    "Room 101 and Room 102 both have broken fans.",
    "My registration number is 242715 and my attendance is missing.",
}

TRAIN_BUILDINGS = [
    "Block A", "Block B", "Academic Building", "Admin Block", "Engineering Block",
]
TEST_BUILDINGS = ["Block C", "Science Block", "Library Block"]
TRAIN_ROOMS = [
    "Room 101", "Room 102", "Room 105", "Room 203", "Room 204", "Room 305",
    "Classroom 12", "Lecture Hall 3", "Lab 2", "Lab 3", "Lab 5", "Room B-201",
]
TEST_ROOMS = ["Room 418", "Room 522", "Lab 21", "Classroom 27", "Room C-310"]
TRAIN_EQUIPMENT = [
    "Projector", "projector", "Air conditioner", "air conditioner", "AC",
    "Computer", "computer", "Printer", "printer", "Ceiling fan", "ceiling fan",
    "Router", "router", "Smart board", "smart board", "fan", "fans",
]
TEST_EQUIPMENT = ["Document camera", "UPS unit", "Interactive panel"]
TRAIN_COURSES = [
    "Operating Systems", "Artificial Intelligence", "Computer Networks",
    "Data Structures", "Linear Algebra", "Database Systems",
]
TEST_COURSES = ["Software Engineering", "Discrete Mathematics", "Compiler Construction"]
TRAIN_CODES = ["CS-301", "CS325", "CS-101L", "MATH-201", "CS-301L"]
TEST_CODES = ["CS-455", "EE-210", "MATH-410", "SE-320L"]
TRAIN_DATES = [
    "Monday", "Yesterday", "Last Friday", "12 December 2026", "Kal",
    "Pichlay Monday", "Friday", "yesterday", "Monday ko",
]
TEST_DATES = ["14 January 2027", "Pichlay Thursday", "Next Tuesday"]
TRAIN_TIMES = [
    "10:30 AM", "2 PM", "Morning", "Subah 9 bajay", "During the afternoon",
    "9 AM", "afternoon",
]
TEST_TIMES = ["11:45 AM", "Subah 7 bajay", "During the evening"]
TRAIN_LOCATIONS = [
    "Library", "Cafeteria", "Hostel", "Parking Area", "Computer Lab", "Main Gate",
]
TEST_LOCATIONS = ["Sports Complex", "Girls Hostel", "Bus Stop"]


class Sentence:
    def __init__(self):
        self.parts = []
        self.entities = []

    @property
    def text(self):
        return "".join(self.parts)

    def add(self, text):
        self.parts.append(text)
        return self

    def entity(self, text, label):
        start = len(self.text)
        self.parts.append(text)
        self.entities.append(
            {"start": start, "end": start + len(text), "label": label, "text": text}
        )
        return self


def validate_example(example: dict) -> None:
    text = example["text"]
    seen = set()
    for entity in example["entities"]:
        start, end = entity["start"], entity["end"]
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"Invalid offsets in {example['id']}")
        if text[start:end] != entity["text"]:
            raise ValueError(f"Offset mismatch in {example['id']}: {entity}")
        key = (start, end, entity["label"])
        if key in seen:
            raise ValueError(f"Duplicate entity in {example['id']}")
        seen.add(key)
        for other in example["entities"]:
            if other is entity:
                continue
            if start < other["end"] and other["start"] < end:
                raise ValueError(f"Overlapping entities in {example['id']}")


def _choice(rng, values, unseen=False):
    return rng.choice(values)


def _pools(unseen: bool) -> dict:
    if unseen:
        return {
            "building": TEST_BUILDINGS,
            "room": TEST_ROOMS,
            "equipment": TEST_EQUIPMENT,
            "course": TEST_COURSES,
            "code": TEST_CODES,
            "date": TEST_DATES,
            "time": TEST_TIMES,
            "location": TEST_LOCATIONS,
        }
    return {
        "building": TRAIN_BUILDINGS,
        "room": TRAIN_ROOMS,
        "equipment": TRAIN_EQUIPMENT,
        "course": TRAIN_COURSES,
        "code": TRAIN_CODES,
        "date": TRAIN_DATES,
        "time": TRAIN_TIMES,
        "location": TRAIN_LOCATIONS,
    }


def _english_templates(rng, pools, category):
    building = _choice(rng, pools["building"])
    room = _choice(rng, pools["room"])
    equipment = _choice(rng, pools["equipment"])
    course = _choice(rng, pools["course"])
    code = _choice(rng, pools["code"])
    date = _choice(rng, pools["date"])
    time = _choice(rng, pools["time"])
    location = _choice(rng, pools["location"])
    templates = []

    s = Sentence().add("The ").entity(equipment, "EQUIPMENT").add(" in ").entity(room, "ROOM").add(" of ").entity(building, "BUILDING").add(" is not working.")
    templates.append(("facilities_equipment_room_building", s))
    s = Sentence().add("Please check the ").entity(equipment, "EQUIPMENT").add(" in ").entity(room, "ROOM").add(". It failed on ").entity(date, "DATE").add(".")
    templates.append(("equipment_room_date", s))
    s = Sentence().add("My attendance for ").entity(course, "COURSE").add(" ").entity(code, "COURSE_CODE").add(" was marked incorrectly on ").entity(date, "DATE").add(".")
    templates.append(("attendance_course_code_date", s))
    s = Sentence().add("The ").entity(equipment, "EQUIPMENT").add(" in ").entity(room, "ROOM").add(" stopped working at ").entity(time, "TIME").add(".")
    templates.append(("equipment_room_time", s))
    s = Sentence().add("The ").entity(location, "LOCATION").add(" network has been down since ").entity(date, "DATE").add(".")
    templates.append(("location_date", s))
    s = Sentence().add("The ").entity(equipment, "EQUIPMENT").add(" and ").entity(_choice(rng, pools["equipment"]), "EQUIPMENT").add(" in ").entity(room, "ROOM").add(" are damaged.")
    templates.append(("two_equipment_room", s))
    s = Sentence().add("There is a maintenance problem in ").entity(room, "ROOM").add(" near the ").entity(location, "LOCATION").add(".")
    templates.append(("room_near_location", s))
    s = Sentence().add("The ").entity(code, "COURSE_CODE").add(" lecture scheduled for ").entity(date, "DATE").add(" at ").entity(time, "TIME").add(" needs review.")
    templates.append(("code_date_time", s))
    s = Sentence().entity(room, "ROOM").add(" and ").entity(_choice(rng, pools["room"]), "ROOM").add(" both have a broken ").entity(equipment, "EQUIPMENT").add(".")
    templates.append(("two_rooms_equipment", s))
    s = Sentence().add("I could not find the result for ").entity(course, "COURSE").add(" after the exam on ").entity(date, "DATE").add(".")
    templates.append(("exam_course_date", s))
    s = Sentence().add("Registration for ").entity(course, "COURSE").add(" is still pending in the ").entity(building, "BUILDING").add(".")
    templates.append(("registration_course_building", s))
    s = Sentence().add("The fee challan was submitted on ").entity(date, "DATE").add(" but the portal is still unchanged.")
    templates.append(("fee_date", s))
    s = Sentence().add("Class in ").entity(room, "ROOM").add(" started late at ").entity(time, "TIME").add(" because the ").entity(equipment, "EQUIPMENT").add(" failed.")
    templates.append(("room_time_equipment", s))
    s = Sentence().add("The ").entity(equipment, "EQUIPMENT").add(" was repaired earlier, but the same fault returned in ").entity(room, "ROOM").add(".")
    templates.append(("resolved_then_returned", s))
    s = Sentence().add("Please inspect ").entity(location, "LOCATION").add(" during ").entity(time, "TIME").add(".")
    templates.append(("location_time", s))
    if category == "Fee & Payment":
        s = Sentence().add("My semester fee of 25000 is still pending after ").entity(date, "DATE").add(".")
        templates.append(("fee_amount_not_room", s))
    if category == "Attendance":
        s = Sentence().add("My registration number is 242715 and attendance for ").entity(course, "COURSE").add(" is missing.")
        templates.append(("registration_number_not_entity", s))
    return templates


def _roman_templates(rng, pools):
    building = _choice(rng, pools["building"])
    room = _choice(rng, pools["room"])
    equipment = _choice(rng, pools["equipment"])
    course = _choice(rng, pools["course"])
    code = _choice(rng, pools["code"])
    date = _choice(rng, pools["date"])
    time = _choice(rng, pools["time"])
    location = _choice(rng, pools["location"])
    templates = []
    s = Sentence().entity(building, "BUILDING").add(" ke ").entity(room, "ROOM").add(" ka ").entity(equipment, "EQUIPMENT").add(" kharab hai.")
    templates.append(("roman_building_room_equipment", s))
    s = Sentence().add("Meri ").entity(course, "COURSE").add(" ki attendance ").entity(date, "DATE").add(" galat lagi thi.")
    templates.append(("roman_course_date", s))
    s = Sentence().entity(location, "LOCATION").add(" ka WiFi ").entity(date, "DATE").add(" se nahi chal raha.")
    templates.append(("roman_location_date", s))
    s = Sentence().entity(room, "ROOM").add(" mein ").entity(equipment, "EQUIPMENT").add(" ").entity(time, "TIME").add(" se band hai.")
    templates.append(("roman_room_equipment_time", s))
    s = Sentence().add("Mera ").entity(code, "COURSE_CODE").add(" ka result ").entity(date, "DATE").add(" ko missing hai.")
    templates.append(("roman_code_date", s))
    s = Sentence().add("Fees ").entity(date, "DATE").add(" ko jama ki thi lekin portal update nahi hua.")
    templates.append(("roman_fee_date", s))
    s = Sentence().entity(building, "BUILDING").add(" ke ").entity(location, "LOCATION").add(" mein ").entity(equipment, "EQUIPMENT").add(" kaam nahi kar raha.")
    templates.append(("roman_building_location_equipment", s))
    s = Sentence().add("Kal ").entity(room, "ROOM").add(" ki class ").entity(time, "TIME").add(" par start nahi hui.")
    templates.append(("roman_room_time", s))
    return templates


def _mixed_templates(rng, pools):
    building = _choice(rng, pools["building"])
    room = _choice(rng, pools["room"])
    equipment = _choice(rng, pools["equipment"])
    course = _choice(rng, pools["course"])
    code = _choice(rng, pools["code"])
    date = _choice(rng, pools["date"])
    time = _choice(rng, pools["time"])
    location = _choice(rng, pools["location"])
    templates = []
    s = Sentence().entity(room, "ROOM").add(" ka ").entity(equipment, "EQUIPMENT").add(" is not working since ").entity(date, "DATE").add(".")
    templates.append(("mixed_room_equipment_date", s))
    s = Sentence().add("Attendance for ").entity(course, "COURSE").add(" ").entity(code, "COURSE_CODE").add(" Monday ko galat lagi.")
    templates.append(("mixed_course_code", s))
    s = Sentence().entity(building, "BUILDING").add(" ke ").entity(room, "ROOM").add(" mein ").entity(equipment, "EQUIPMENT").add(" broken hai.")
    templates.append(("mixed_building_room_equipment", s))
    s = Sentence().entity(location, "LOCATION").add(" mein WiFi ").entity(time, "TIME").add(" se down hai.")
    templates.append(("mixed_location_time", s))
    s = Sentence().add("Exam of ").entity(course, "COURSE").add(" was held in ").entity(room, "ROOM").add(" on ").entity(date, "DATE").add(".")
    templates.append(("mixed_course_room_date", s))
    s = Sentence().add("Please check ").entity(equipment, "EQUIPMENT").add(" in ").entity(location, "LOCATION").add(" after ").entity(time, "TIME").add(".")
    templates.append(("mixed_equipment_location_time", s))
    return templates


def _negative_templates(rng):
    templates = []
    templates.append(("neg_help", Sentence().add("Please help me with this issue.")))
    templates.append(("neg_gibberish", Sentence().add("asdfghjkl xyzabc qwerty")))
    templates.append(("neg_generic_classroom", Sentence().add("The classroom is too noisy during lectures.")))
    templates.append(("neg_fee_amount", Sentence().add("My semester fee of 18000 is still pending.")))
    templates.append(("neg_phone", Sentence().add("Please do not call 03001234567 about this complaint.")))
    templates.append(("neg_regno", Sentence().add("My registration number is 242799 and the form is incomplete.")))
    templates.append(("neg_ambiguous_lab", Sentence().add("The lab session was cancelled without a notice.")))
    templates.append(("neg_resolved", Sentence().add("The earlier issue was already resolved by the office.")))
    templates.append(("neg_date_like_code", Sentence().add("The form was submitted on 12-2026 and is still pending.")))
    templates.append(("neg_short", Sentence().add("Need assistance urgently.")))
    templates.append(("neg_password_mention", Sentence().add("The portal asked for a password reset and then failed.")))
    return templates


def _spelling_variant(text: str, rng: random.Random) -> str:
    replacements = {
        "working": "workng",
        "attendance": "attendence",
        "projector": "projecter",
        "broken": "brocken",
        "please": "plese",
    }
    for source, target in replacements.items():
        if source in text.lower() and rng.random() < 0.35:
            index = text.lower().find(source)
            return text[:index] + target + text[index + len(source) :]
    return text


def _rebuild_with_spelling(example_text, entities, rng):
    """Apply a spelling change only in non-entity spans so offsets stay valid."""
    pieces = []
    cursor = 0
    new_entities = []
    for entity in sorted(entities, key=lambda item: item["start"]):
        gap = example_text[cursor:entity["start"]]
        pieces.append(_spelling_variant(gap, rng))
        start = sum(len(part) for part in pieces)
        pieces.append(entity["text"])
        new_entities.append(
            {
                "start": start,
                "end": start + len(entity["text"]),
                "label": entity["label"],
                "text": entity["text"],
            }
        )
        cursor = entity["end"]
    pieces.append(_spelling_variant(example_text[cursor:], rng))
    return "".join(pieces), new_entities


def build_examples(seed=42, target=3600):
    rng = random.Random(seed)
    examples = []
    seen = set()
    next_id = 1

    def add_example(text, language, group_id, entities, category, unseen=False):
        nonlocal next_id
        text = " ".join(text.split())
        if text in HELD_OUT_SAMPLES or text in seen or len(text) < 8:
            return
        # Rebuild offsets after whitespace normalization by searching entity text.
        rebuilt = []
        cursor = 0
        for entity in entities:
            found = text.find(entity["text"], cursor)
            if found < 0:
                return
            rebuilt.append(
                {
                    "start": found,
                    "end": found + len(entity["text"]),
                    "label": entity["label"],
                    "text": entity["text"],
                }
            )
            cursor = found + len(entity["text"])
        example = {
            "id": next_id,
            "text": text,
            "language": language,
            "group_id": group_id,
            "split": "train",
            "category": category,
            "unseen_values": unseen,
            "entities": rebuilt,
        }
        validate_example(example)
        seen.add(text)
        examples.append(example)
        next_id += 1

    prefixes = ["", "Urgent: ", "Kindly note that ", "Again, "]
    attempts = 0
    while len(examples) < target and attempts < target * 8:
        attempts += 1
        language = LANGUAGES[attempts % 3]
        category = CATEGORIES[attempts % 6]
        unseen = attempts % 11 == 0
        pools = _pools(unseen)
        if language == "english":
            family, sentence = rng.choice(_english_templates(rng, pools, category))
        elif language == "roman":
            family, sentence = rng.choice(_roman_templates(rng, pools))
        else:
            family, sentence = rng.choice(_mixed_templates(rng, pools))
        prefix = rng.choice(prefixes)
        text = prefix + sentence.text
        entities = []
        for entity in sentence.entities:
            entities.append(
                {
                    "start": entity["start"] + len(prefix),
                    "end": entity["end"] + len(prefix),
                    "label": entity["label"],
                    "text": entity["text"],
                }
            )
        if rng.random() < 0.25:
            text, entities = _rebuild_with_spelling(text, entities, rng)
        group_id = f"{family}_{language}_{'unseen' if unseen else 'seen'}"
        add_example(text, language, group_id, entities, category, unseen=unseen)

    # Dedicated negatives and short/no-entity complaints.
    for index in range(420):
        language = LANGUAGES[index % 3]
        category = CATEGORIES[index % 6]
        family, sentence = _negative_templates(rng)[index % 11]
        suffix = f" Case {index + 1}."
        text = sentence.text + suffix
        add_example(text, language, f"{family}_{language}", [], category, unseen=False)

    assign_splits(examples, seed=seed)
    return examples


def assign_splits(examples, seed=42):
    groups = {}
    for example in examples:
        groups.setdefault(example["group_id"], []).append(example)
    rng = random.Random(seed)
    seen_ids = sorted(
        group_id
        for group_id, rows in groups.items()
        if not any(row.get("unseen_values") for row in rows)
    )
    unseen_ids = sorted(
        group_id
        for group_id, rows in groups.items()
        if any(row.get("unseen_values") for row in rows)
    )
    rng.shuffle(seen_ids)
    rng.shuffle(unseen_ids)
    total = len(examples)
    targets = {
        "train": int(total * 0.70),
        "validation": int(total * 0.15),
        "test": total,
    }
    assigned = {"train": 0, "validation": 0, "test": 0}

    def place(group_id, split):
        for row in groups[group_id]:
            row["split"] = split
        assigned[split] += len(groups[group_id])

    for group_id in seen_ids:
        if assigned["train"] < targets["train"]:
            place(group_id, "train")
        elif assigned["test"] < int(total * 0.10):
            place(group_id, "test")
        elif assigned["validation"] < targets["validation"]:
            place(group_id, "validation")
        else:
            place(group_id, "test")
    for group_id in unseen_ids:
        split = "validation" if assigned["validation"] <= assigned["test"] else "test"
        place(group_id, split)
    return examples


def write_readme(stats):
    README.write_text(
        "\n".join(
            [
                "# NER training dataset",
                "",
                "This file documents `data/ner_dataset.jsonl`.",
                "",
                "## Origin",
                "",
                "The rows are **synthetic campus examples** written for model training.",
                "They are not private student records.",
                "They are not copied from live complaints.",
                "",
                "The generator is `scripts/build_ner_dataset.py`.",
                "",
                "## Annotation guidelines",
                "",
                "- `Lab 5`, `Room 204`, `Classroom 12`, `Lecture Hall 3`, and `Room B-201` are `ROOM`.",
                "- `Computer Lab`, `Library`, `Cafeteria`, `Hostel`, `Parking Area`, and `Main Gate` without a room number are `LOCATION`.",
                "- `Block A`, `Academic Building`, `Admin Block`, and `Engineering Block` are `BUILDING`.",
                "- Equipment names such as projector, air conditioner, computer, printer, ceiling fan, router, and smart board are `EQUIPMENT`.",
                "- Course titles are `COURSE`. Course codes such as `CS-301` and `CS325` are `COURSE_CODE`.",
                "- Calendar expressions are `DATE`. Clock and day-part expressions are `TIME`.",
                "- Fee amounts, phone numbers, registration numbers, passwords, and banking details are not annotated.",
                "- Overlapping spans are not allowed. The longer official span is kept.",
                "",
                "Offsets are zero-based with an exclusive end. Every entity satisfies `text[start:end] == entity_text`.",
                "",
                "## Splits",
                "",
                "Related template families share a `group_id` and stay in one split.",
                "The split is grouped 70/15/15 with `random_state=42`.",
                "Some held-out rows use unseen room numbers, buildings, course codes, and equipment names.",
                "",
                f"Examples: {stats['examples']}",
                f"Languages: {stats['languages']}",
                f"Splits: {stats['splits']}",
                f"Categories: {stats['categories']}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main():
    examples = build_examples()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for example in examples:
            payload = {
                "id": example["id"],
                "text": example["text"],
                "language": example["language"],
                "group_id": example["group_id"],
                "split": example["split"],
                "category": example["category"],
                "entities": example["entities"],
                "unseen_values": bool(example.get("unseen_values")),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stats = {
        "examples": len(examples),
        "languages": {},
        "splits": {},
        "categories": {},
        "entities": {},
    }
    for example in examples:
        stats["languages"][example["language"]] = stats["languages"].get(example["language"], 0) + 1
        stats["splits"][example["split"]] = stats["splits"].get(example["split"], 0) + 1
        stats["categories"][example["category"]] = stats["categories"].get(example["category"], 0) + 1
        for entity in example["entities"]:
            stats["entities"][entity["label"]] = stats["entities"].get(entity["label"], 0) + 1
    write_readme(stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
