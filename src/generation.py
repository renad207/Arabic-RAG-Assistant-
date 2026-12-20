
"""
Answer generation using Gemini API.

Main entry point:
    generate_answer(question, retrieved_passages) -> str

The retriever provides:
    [{"passage_id": ..., "text": ..., "score": ..., "source": ...}, ...]
"""

from __future__ import annotations

import os
import re
from typing import List, Dict, Optional

try:
    from src.prompt_template import (
        build_messages,
        INSUFFICIENT_MSG,
        clean_for_prompt
    )
except ImportError:
    from prompt_template import (
        build_messages,
        INSUFFICIENT_MSG,
        clean_for_prompt
    )


# -------------------------------------------------------------- Gemini ---

MODEL_NAME = "gemini-3.8-flash"

_client = None


def _get_api_key():
    """Get Gemini API key from environment or Streamlit secrets."""

    api_key = os.environ.get("GEMINI_API_KEY")

    if api_key:
        return api_key

    try:
        import streamlit as st
        api_key = st.secrets.get("GEMINI_API_KEY")

        if api_key:
            return api_key

    except Exception:
        pass

    raise RuntimeError(
        "مفتاح Gemini API غير مضبوط. "
        "يرجى ضبط GEMINI_API_KEY في متغيرات البيئة أو Streamlit Secrets."
    )


def _get_client():
    """Create Gemini client once and reuse it."""

    global _client

    if _client is None:
        from google import genai
        _client = genai.Client(api_key=_get_api_key())

    return _client


def load_model(*args, **kwargs):
    """
    Compatibility function for the old Qwen notebook.

    Gemini is accessed through an API, so no local model loading is needed.
    """

    raise RuntimeError(
        "Local Qwen loading is no longer used. "
        "The project now generates answers through the Gemini API."
    )


# --------------------------------------------------------- generation ---


def _fix_citations(answer: str, n_passages: int) -> str:
    """
    Remove citation markers that point to nonexistent passages.
    """

    def replace_invalid(match):
        number = int(match.group(1))

        if 1 <= number <= n_passages:
            return match.group(0)

        return ""

    answer = re.sub(
        r"\[(\d+)\]",
        replace_invalid,
        answer
    )

    return re.sub(r"\s+", " ", answer).strip()


def _build_prompt(messages) -> str:
    """
    Convert existing system/user messages into one Gemini prompt.
    """

    parts = []

    for message in messages:
        role = message["role"]
        content = message["content"]

        if role == "system":
            parts.append("تعليمات النظام:\n" + content)
        else:
            parts.append(content)

    return "\n\n".join(parts)


def _generate_once(
    prompt: str,
    max_new_tokens: int = 256
) -> str:
    """Generate one answer using Gemini."""

    client = _get_client()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "temperature": 0.2,
            "max_output_tokens": max_new_tokens
        }
    )

    answer = response.text

    if not answer or not answer.strip():
        raise RuntimeError(
            "Gemini لم يُرجع إجابة نصية. "
            "قد يكون السبب انتهاء الحد المسموح للتوليد."
        )

    return answer.strip()


def _friendly_api_error(error: Exception) -> Optional[str]:
    """
    Convert recognized Gemini API errors into Arabic messages.

    Return None for unknown errors so programming errors
    are not incorrectly presented as API problems.
    """

    error_text = str(error).lower()

    status = getattr(error, "status_code", None)

    if status is None:
        status = getattr(error, "code", None)

    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)

    if status == 429 or any(term in error_text for term in [
        "429",
        "resource_exhausted",
        "quota",
        "rate limit"
    ]):
        return (
            "وصلنا إلى الحد المسموح به من طلبات Gemini حاليًا. "
            "انتظري حتى تتجدد الحصة أو حاولي لاحقًا."
        )

    if status == 503 or any(term in error_text for term in [
        "503",
        "high demand",
        "service unavailable"
    ]):
        return (
            "خدمة Gemini مشغولة حاليًا. "
            "حاولي إرسال السؤال مرة أخرى بعد دقيقة."
        )

    if status in (401, 403) or any(term in error_text for term in [
        "401",
        "403",
        "api key",
        "permission denied"
    ]):
        return (
            "تعذر الوصول إلى Gemini API. "
            "راجعي صلاحية مفتاح API وإعداداته."
        )

    if any(term in error_text for term in [
        "timeout",
        "timed out",
        "connection error",
        "connection reset"
    ]):
        return (
            "حدثت مشكلة في الاتصال بخدمة Gemini. "
            "يرجى المحاولة مرة أخرى."
        )

    return None


def generate_answer(
    question: str,
    retrieved_passages: List[Dict],
    top_k: int = 3,
    max_new_tokens: int = 256,
    return_prompt: bool = False
):
    """
    Generate an Arabic answer using retrieved passages.

    Input:
        question: Arabic question.
        retrieved_passages: Retrieved passage dictionaries.

    Output:
        Generated answer as a string.

        If return_prompt=True:
            (answer, prompt)
    """

    if not retrieved_passages:
        return (
            (INSUFFICIENT_MSG, "")
            if return_prompt
            else INSUFFICIENT_MSG
        )

    passages = retrieved_passages[:top_k]

    messages = build_messages(question, passages)
    prompt = _build_prompt(messages)

    try:
        answer = _generate_once(
            prompt,
            max_new_tokens=max_new_tokens
        )

    except Exception as error:
        friendly_message = _friendly_api_error(error)

        if friendly_message is not None:
            raise RuntimeError(friendly_message) from error

        # Preserve unexpected errors instead of hiding them.
        raise

    answer = _fix_citations(answer, len(passages))

    if not answer:
        answer = INSUFFICIENT_MSG

    return (answer, prompt) if return_prompt else answer


# ------------------------------------------------- answer + sources (UI) ---


def answer_with_sources(
    question: str,
    retrieved_passages: List[Dict],
    top_k: int = 3,
    **kwargs
) -> Dict:
    """
    Generate an answer and return explicitly cited sources.

    Sources are included only when the answer contains valid citations.
    """

    passages = retrieved_passages[:top_k]

    answer = generate_answer(
        question,
        passages,
        top_k=top_k,
        **kwargs
    )

    refusal = is_refusal(answer)

    cited = sorted({
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
        if 1 <= int(number) <= len(passages)
    })

    if refusal:
        cited = []

    sources = [
        {
            "citation": number,
            "passage_id": passages[number - 1].get("passage_id"),
            "source": passages[number - 1].get("source"),
            "score": passages[number - 1].get("score"),
            "text": clean_for_prompt(
                passages[number - 1]["text"],
                400
            )
        }
        for number in cited
    ]

    return {
        "answer": answer,
        "is_refusal": refusal,
        "sources": sources
    }


def format_answer(result: Dict) -> str:
    """Format answer and sources for printing."""

    output = [f"الإجابة: {result['answer']}"]

    for source in result["sources"]:
        output.append(
            f"\n[{source['citation']}] "
            f"{source['passage_id']} | "
            f"{source['source']} | "
            f"score={source['score']}\n"
            f"    {source['text']}"
        )

    return "\n".join(output)


# ------------------------------------------------------------ evaluation ---


_DIAC = re.compile(
    r"[\u0617-\u061A\u064B-\u0652\u0640]"
)

_PUNCT = re.compile(
    r"[^\w\s]",
    re.UNICODE
)


def normalize_ar(text: str) -> str:
    """
    Normalize Arabic text for evaluation.

    This is a lexical normalization, not a semantic comparison.
    """

    t = _DIAC.sub("", str(text))

    t = re.sub(
        "[أإآ]",
        "ا",
        t
    )

    t = (
        t.replace("ى", "ي")
         .replace("ة", "ه")
    )

    t = re.sub(r"\[\d+\]", " ", t)

    t = _PUNCT.sub(" ", t)

    return re.sub(r"\s+", " ", t).strip()


_STOP_RAW = set("""
في من على إلى عن مع هذا هذه ذلك التي الذي الذين هو هي كان كانت
يكون أن إن أو ثم قد لم لن لا ما هل كل بين بعد قبل حتى عند منذ
خلال كما كذلك أي أى
""".split())


# Normalize stop words using the same function as answer/context tokens.
_STOP = {
    normalize_ar(word)
    for word in _STOP_RAW
}


def is_refusal(answer: str) -> bool:
    """Check whether the answer indicates insufficient context."""

    a = normalize_ar(answer)

    refusal_phrase = normalize_ar(
        "غير كافية للإجابة"
    )

    alternative_phrase = normalize_ar(
        "غير كافية للإجابة عن هذا السؤال"
    )

    return (
        refusal_phrase in a
        or alternative_phrase in a
        or (
            normalize_ar("لا تحتوي") in a
            and normalize_ar("الفقرات") in a
        )
    )


def arabic_ratio(text: str) -> float:
    """Calculate the proportion of Arabic letters."""

    letters = [
        c for c in str(text)
        if c.isalpha()
    ]

    if not letters:
        return 0.0

    arabic_letters = sum(
        "\u0600" <= c <= "\u06ff"
        for c in letters
    )

    return arabic_letters / len(letters)


_CJK = re.compile(
    r"[\u0400-\u04ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
)

_MIXED = re.compile(
    r"(?=\S*[\u0600-\u06ff])(?=\S*[A-Za-z])\S+"
)


def language_ok(answer: str) -> bool:
    """Check whether the answer is predominantly Arabic."""

    if _CJK.search(answer) or _MIXED.search(answer):
        return False

    return arabic_ratio(answer) >= 0.8


def groundedness(
    answer: str,
    passages: List[Dict]
) -> float:
    """
    Estimate lexical overlap between answer and retrieved passages.

    This metric does not verify semantic or factual correctness.
    """

    tokens = [
        word
        for word in normalize_ar(answer).split()
        if word not in _STOP and len(word) > 1
    ]

    if not tokens:
        return 0.0

    context = set(
        normalize_ar(
            " ".join(
                clean_for_prompt(
                    passage["text"],
                    10**6
                )
                for passage in passages
            )
        ).split()
    )

    return sum(
        word in context
        for word in tokens
    ) / len(tokens)


def rouge_l_f1(
    prediction: str,
    reference: str
) -> float:
    """ROUGE-L F1 on normalized Arabic whitespace tokens."""

    p = normalize_ar(prediction).split()
    r = normalize_ar(reference).split()

    if not p or not r:
        return 0.0

    previous = [0] * (len(r) + 1)

    for a in p:
        current = [0]

        for j, b in enumerate(r, 1):
            if a == b:
                current.append(
                    previous[j - 1] + 1
                )
            else:
                current.append(
                    max(previous[j], current[-1])
                )

        previous = current

    lcs = previous[-1]

    if lcs == 0:
        return 0.0

    precision = lcs / len(p)
    recall = lcs / len(r)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def token_f1(
    prediction: str,
    reference: str
) -> float:
    """SQuAD-style token-level F1 on normalized Arabic tokens."""

    from collections import Counter

    p = normalize_ar(prediction).split()
    r = normalize_ar(reference).split()

    if not p or not r:
        return 0.0

    common = sum(
        (Counter(p) & Counter(r)).values()
    )

    if common == 0:
        return 0.0

    precision = common / len(p)
    recall = common / len(r)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def bert_score_f1(
    predictions: List[str],
    references: List[str]
) -> Optional[List[float]]:
    """Calculate multilingual BERTScore F1 per answer pair."""

    from bert_score import score

    _, _, f1 = score(
        predictions,
        references,
        model_type="bert-base-multilingual-cased",
        lang="ar"
    )

    return f1.tolist()
