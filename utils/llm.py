import os
import re
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


LOCAL_LLM_MODEL = "google/flan-t5-small"
UNKNOWN_ANSWER = "I couldn't find the answer in the uploaded documents."

STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "any",
    "are",
    "does",
    "for",
    "from",
    "have",
    "how",
    "into",
    "is",
    "its",
    "me",
    "of",
    "on",
    "or",
    "tell",
    "that",
    "the",
    "their",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def _normalize_words(text):
    return {
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9]+", text.lower())
        if len(word) > 2 and word not in STOPWORDS
    }


def _clean_context_sentence(sentence):
    """
    Remove source markers from text before showing the final answer.
    """

    clean_sentence = re.sub(r"\[Source .*?\]\s*", "", sentence).strip()
    clean_sentence = re.sub(r"\bPage\s+\d+\b", "", clean_sentence).strip()
    clean_sentence = re.sub(r"\s+", " ", clean_sentence)

    return clean_sentence


def _extract_acronyms(text):
    return {
        token.lower()
        for token in re.findall(r"\b[A-Z][A-Z0-9.+#-]{1,}\b", text)
    }


def _important_question_terms(question):
    return {
        word
        for word in _normalize_words(question)
        if len(word) >= 5
    }


def has_grounding_signal(question, context):
    question_words = _normalize_words(question)
    context_words = _normalize_words(context)

    if not question_words or not context_words:
        return False

    acronyms = _extract_acronyms(question)

    if acronyms and not acronyms.intersection(context_words):
        return False

    return bool(question_words.intersection(context_words))


def answer_addresses_question(question, answer):
    important_terms = _important_question_terms(question)

    if not important_terms:
        return True

    answer_words = _normalize_words(answer)

    return bool(important_terms.intersection(answer_words))


@lru_cache(maxsize=1)
def _load_local_llm():
    allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "").lower() in {
        "1",
        "true",
        "yes",
    }
    local_files_only = not allow_download

    tokenizer = AutoTokenizer.from_pretrained(
        LOCAL_LLM_MODEL,
        local_files_only=local_files_only,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        LOCAL_LLM_MODEL,
        local_files_only=local_files_only,
    )
    model.eval()

    return tokenizer, model


def _build_prompt(question, context):
    return f"""
SYSTEM:
You are a helpful document question-answering assistant.
Answer the user's question using ONLY the provided context.
Do not use outside knowledge.
Do not copy the context unnecessarily.
Do not dump the entire retrieved document.
Give a concise, natural answer.
Keep citations and source details out of the answer text.
If the answer cannot be found in the provided context, say exactly:
{UNKNOWN_ANSWER}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
""".strip()


def _generate_with_local_llm(question, context):
    tokenizer, model = _load_local_llm()
    prompt = _build_prompt(question, context)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=90,
            min_new_tokens=8,
            num_beams=4,
            do_sample=False,
            no_repeat_ngram_size=3,
        )

    return tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True,
    ).strip()


def _is_context_dump(answer, context):
    answer_words = answer.split()

    if len(answer_words) > 90:
        return True

    if "[Source" in answer or "CONTEXT:" in answer or "QUESTION:" in answer:
        return True

    clean_answer = " ".join(_clean_context_sentence(answer).lower().split())
    clean_context = " ".join(_clean_context_sentence(context).lower().split())

    return len(clean_answer) > 180 and clean_answer in clean_context


def _trim_answer(answer, max_words=70):
    words = answer.split()

    if len(words) <= max_words:
        return answer

    return " ".join(words[:max_words]).rstrip(" ,;:") + "."


def _generate_extractive_answer(question, context):
    """
    Fallback answer generator used when the local LLM is unavailable.
    """

    question_words = _normalize_words(question)

    if not question_words or not context.strip():
        return {
            "answer": UNKNOWN_ANSWER,
            "error": None,
        }

    raw_sentences = re.split(r"(?<=[.!?])\s+", context)
    scored_sentences = []

    for sentence in raw_sentences:
        clean_sentence = _clean_context_sentence(sentence)

        if not clean_sentence or len(clean_sentence.split()) < 4:
            continue

        sentence_words = _normalize_words(clean_sentence)
        overlap = question_words.intersection(sentence_words)

        if overlap:
            scored_sentences.append(
                (
                    len(overlap),
                    clean_sentence,
                )
            )

    if not scored_sentences:
        return {
            "answer": UNKNOWN_ANSWER,
            "error": None,
        }

    scored_sentences.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    selected_sentences = []

    for _, sentence in scored_sentences:
        if sentence in selected_sentences:
            continue

        selected_sentences.append(sentence)

        if len(selected_sentences) == 2:
            break

    return {
        "answer": _trim_answer(" ".join(selected_sentences)),
        "error": None,
    }


def generate_answer(question, context):
    """
    Generate a grounded answer with a local LLM.

    The answer is generated only from retrieved context. If the question is not
    supported by that context, the function returns a fixed no-answer response.
    """

    if not has_grounding_signal(question, context):
        return {
            "answer": UNKNOWN_ANSWER,
            "error": None,
            "mode": "grounding_filter",
        }

    try:
        answer = _generate_with_local_llm(question, context)
    except Exception as exc:
        fallback = _generate_extractive_answer(question, context)
        fallback["error"] = str(exc)
        fallback["mode"] = "extractive_fallback"
        return fallback

    if (
        not answer
        or not has_grounding_signal(answer, context)
        or not answer_addresses_question(question, answer)
        or _is_context_dump(answer, context)
    ):
        fallback = _generate_extractive_answer(question, context)
        fallback["mode"] = "extractive_fallback"
        return fallback

    return {
        "answer": _trim_answer(_clean_context_sentence(answer)),
        "error": None,
        "mode": "local_llm",
    }
