"""Extractive summary. Every sentence in the summary already exists in the complaint."""

import re


def summarize_complaint(text: str, max_sentences: int = 2) -> str:
    """Return up to two original sentences. Empty input returns an empty string."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    sentences = [
        part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()
    ]
    if not sentences:
        return cleaned[:400]
    if len(sentences) <= max_sentences and len(cleaned) <= 320:
        return cleaned

    words = re.findall(r"[a-z0-9']+", cleaned.lower())
    if not words:
        return sentences[0]
    counts = {}
    for word in words:
        if len(word) < 3:
            continue
        counts[word] = counts.get(word, 0) + 1

    ranked = []
    for index, sentence in enumerate(sentences):
        tokens = re.findall(r"[a-z0-9']+", sentence.lower())
        score = sum(counts.get(token, 0) for token in tokens if len(token) >= 3)
        ranked.append((score, index, sentence))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(ranked[:max_sentences], key=lambda item: item[1])
    return " ".join(item[2] for item in chosen)
