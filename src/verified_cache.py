import json
from pathlib import Path

from src.generation import normalize_ar, is_refusal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = PROJECT_ROOT / "data" / "verified_answer_cache.json"


def load_cache():
    """Load verified answers from the JSON cache."""

    if not CACHE_PATH.exists():
        return {"version": 1, "entries": []}

    with open(CACHE_PATH, "r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Verified cache must be a JSON object.")

    if not isinstance(data.get("entries"), list):
        raise ValueError("Verified cache entries must be a list.")

    return data


def get_cached_answer(question):
    """
    Return a verified answer for an exact normalized question.
    Return None when no valid cache entry exists.
    """

    if not isinstance(question, str) or not question.strip():
        return None

    question_key = normalize_ar(question)

    if not question_key:
        return None

    data = load_cache()
    matches = []

    for entry in data["entries"]:
        if not isinstance(entry, dict):
            continue

        if entry.get("review_status") != "approved":
            continue

        cached_question = entry.get("question", "")
        cached_key = normalize_ar(cached_question)

        if cached_key != question_key:
            continue

        answer = entry.get("answer", "")
        sources = entry.get("sources", [])

        if not isinstance(answer, str) or not answer.strip():
            continue

        if is_refusal(answer):
            continue

        if not isinstance(sources, list) or not sources:
            continue

        valid_sources = all(
            isinstance(source, dict)
            and source.get("citation") is not None
            and source.get("passage_id")
            and source.get("source")
            and source.get("text")
            for source in sources
        )

        if not valid_sources:
            continue

        matches.append(entry)

    if len(matches) > 1:
        raise ValueError(
            "Duplicate verified cache entries found for the same question."
        )

    if not matches:
        return None

    entry = matches[0]

    return {
        "answer": entry["answer"],
        "sources": entry["sources"]
    }
