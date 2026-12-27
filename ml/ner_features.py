"""Tokenizer, BIO conversion, and CRF features for complaint NER.

The tokenizer keeps numbers, capitalization, hyphens, and time separators.
Features never use gold entity labels at prediction time.
"""

from __future__ import annotations

import re

ENTITY_LABELS = [
    "BUILDING",
    "ROOM",
    "EQUIPMENT",
    "COURSE",
    "COURSE_CODE",
    "DATE",
    "TIME",
    "LOCATION",
]
BIO_LABELS = ["O"] + [f"{prefix}-{label}" for label in ENTITY_LABELS for prefix in ("B", "I")]

TOKEN_RE = re.compile(
    r"\d{1,2}:\d{2}"
    r"|[A-Za-z]{2,}-\d{2,}[A-Za-z]?"
    r"|[A-Za-z]-\d{2,}"
    r"|[A-Za-z]+"
    r"|\d+"
    r"|[^\sA-Za-z0-9]"
)

ROOM_RE = re.compile(
    r"^(?:room|classroom|lab|hall)?-?\d{1,4}[a-z]?$|^[a-z]-\d{2,4}$",
    re.IGNORECASE,
)
COURSE_CODE_RE = re.compile(r"^[A-Za-z]{2,5}-?\d{2,4}[A-Za-z]?$")
DATE_RE = re.compile(
    r"^(?:\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?|\d{4}-\d{2}-\d{2})$"
)
TIME_RE = re.compile(r"^\d{1,2}:\d{2}$|^\d{1,2}(?:am|pm)$", re.IGNORECASE)
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}
WEEKDAYS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun",
}
DATE_WORDS = WEEKDAYS | MONTHS | {
    "yesterday", "today", "tomorrow", "kal", "aaj", "pichlay", "pichle", "last",
}
TIME_WORDS = {
    "morning", "afternoon", "evening", "night", "noon", "subah", "dopahar",
    "shaam", "raat", "bajay", "baje", "am", "pm",
}
ROOM_HEADS = {"room", "classroom", "lab", "hall", "lecture"}
BUILDING_HEADS = {"block", "building"}


def tokenize_with_offsets(text: str) -> list[dict]:
    """Split text into tokens and keep zero-based exclusive character offsets."""
    source = text or ""
    tokens = []
    for match in TOKEN_RE.finditer(source):
        tokens.append(
            {
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
            }
        )
    return tokens


def word_shape(token: str) -> str:
    chars = []
    for char in token:
        if char.isupper():
            chars.append("X")
        elif char.islower():
            chars.append("x")
        elif char.isdigit():
            chars.append("d")
        else:
            chars.append(char)
    collapsed = []
    for char in chars:
        if not collapsed or collapsed[-1] != char:
            collapsed.append(char)
    return "".join(collapsed)


def spans_to_bio(tokens: list[dict], entities: list[dict]) -> list[str]:
    """Convert character spans to BIO tags aligned with the tokenizer."""
    tags = ["O"] * len(tokens)
    ordered = sorted(entities or [], key=lambda item: (item["start"], item["end"]))
    for entity in ordered:
        covered = [
            index
            for index, token in enumerate(tokens)
            if token["end"] > entity["start"] and token["start"] < entity["end"]
        ]
        if not covered:
            continue
        tags[covered[0]] = f"B-{entity['label']}"
        for index in covered[1:]:
            tags[index] = f"I-{entity['label']}"
    return tags


def bio_to_entities(text: str, tokens: list[dict], tags: list[str]) -> list[dict]:
    """Rebuild character spans from BIO tags. Invalid I- tags start a new entity."""
    entities = []
    current = None
    for token, tag in zip(tokens, tags):
        label = tag[2:] if tag and tag != "O" and "-" in tag else None
        prefix = tag[0] if tag and tag != "O" else "O"
        if prefix == "B" and label in ENTITY_LABELS:
            if current:
                entities.append(current)
            current = {
                "label": label,
                "start": token["start"],
                "end": token["end"],
            }
        elif prefix == "I" and current and label == current["label"]:
            current["end"] = token["end"]
        elif prefix == "I" and label in ENTITY_LABELS:
            if current:
                entities.append(current)
            current = {
                "label": label,
                "start": token["start"],
                "end": token["end"],
            }
        else:
            if current:
                entities.append(current)
            current = None
    if current:
        entities.append(current)
    for entity in entities:
        entity["text"] = (text or "")[entity["start"] : entity["end"]]
    return entities


def _token_flags(token: str) -> dict:
    lower = token.lower()
    return {
        "lower": lower,
        "is_title": token.istitle(),
        "is_upper": token.isupper() and token.isalpha(),
        "is_digit": token.isdigit(),
        "is_alnum": token.isalnum(),
        "has_hyphen": "-" in token,
        "has_digit": any(char.isdigit() for char in token),
        "shape": word_shape(token),
        "room_pattern": bool(ROOM_RE.match(token)),
        "course_code_pattern": bool(COURSE_CODE_RE.match(token)),
        "date_pattern": bool(DATE_RE.match(token)) or lower in DATE_WORDS,
        "time_pattern": bool(TIME_RE.match(token)) or lower in TIME_WORDS,
        "room_head": lower in ROOM_HEADS,
        "building_head": lower in BUILDING_HEADS,
    }


def token_features(tokens: list[dict], index: int) -> dict:
    """CRF features for one token. Gold labels are not used."""
    token = tokens[index]["text"]
    flags = _token_flags(token)
    features = {
        "bias": 1.0,
        "token": token,
        "lower": flags["lower"],
        "len": len(token),
        "prefix1": token[:1],
        "prefix2": token[:2],
        "prefix3": token[:3],
        "suffix1": token[-1:],
        "suffix2": token[-2:],
        "suffix3": token[-3:],
        "is_title": flags["is_title"],
        "is_upper": flags["is_upper"],
        "is_digit": flags["is_digit"],
        "is_alnum": flags["is_alnum"],
        "has_hyphen": flags["has_hyphen"],
        "has_digit": flags["has_digit"],
        "shape": flags["shape"],
        "room_pattern": flags["room_pattern"],
        "course_code_pattern": flags["course_code_pattern"],
        "date_pattern": flags["date_pattern"],
        "time_pattern": flags["time_pattern"],
        "room_head": flags["room_head"],
        "building_head": flags["building_head"],
        "bos": index == 0,
        "eos": index == len(tokens) - 1,
    }
    for offset, name in ((-1, "prev"), (-2, "prev2"), (1, "next"), (2, "next2")):
        neighbor = index + offset
        if 0 <= neighbor < len(tokens):
            other = tokens[neighbor]["text"]
            other_flags = _token_flags(other)
            features[f"{name}_token"] = other
            features[f"{name}_lower"] = other_flags["lower"]
            features[f"{name}_shape"] = other_flags["shape"]
            features[f"{name}_digit"] = other_flags["is_digit"]
            features[f"{name}_title"] = other_flags["is_title"]
        else:
            features[f"{name}_token"] = f"<{name.upper()}>"
    if index > 0 and tokens[index - 1]["text"].lower() in ROOM_HEADS and flags["has_digit"]:
        features["after_room_head"] = True
    if index > 0 and tokens[index - 1]["text"].lower() in BUILDING_HEADS:
        features["after_building_head"] = True
    return features


def sentence_features(tokens: list[dict]) -> list[dict]:
    return [token_features(tokens, index) for index in range(len(tokens))]


FEATURE_CONFIG = {
    "tokenizer": "offset-preserving regex",
    "tagging": "BIO",
    "uses_gold_labels_at_prediction": False,
    "features": [
        "token",
        "lower",
        "length",
        "prefixes",
        "suffixes",
        "capitalization",
        "uppercase",
        "digit",
        "alphanumeric",
        "hyphen",
        "word_shape",
        "previous_token",
        "next_token",
        "previous_two_tokens",
        "next_two_tokens",
        "beginning_of_sentence",
        "end_of_sentence",
        "contextual_neighbor_shape",
        "room_number_patterns",
        "course_code_patterns",
        "date_patterns",
        "time_patterns",
    ],
}
