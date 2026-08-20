import re

from utils.llm import generate_answer
from utils.metadata import normalize_chunk_metadata
from utils.reranker import rerank_documents
from utils.retriever import retrieve_candidates


TOP_K_RETRIEVAL = 5
TOP_K_FINAL = 3
NO_ANSWER_MARKERS = (
    "could not find",
    "couldn't find",
    "not found",
)


def _text_words(text):
    return {
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9]+", text.lower())
        if len(word) > 2
    }


def rewrite_query_with_memory(question, messages):
    """
    Build a simple standalone retrieval query from recent chat history.

    This is intentionally simple: it gives retrieval a little context for
    follow-up words like "it" or "its" without letting memory replace document
    search.
    """

    if not messages:
        return question

    recent_turns = messages[-4:]
    history_lines = [
        f"{message['role']}: {message['content']}"
        for message in recent_turns
    ]

    return (
        "Recent conversation:\n"
        + "\n".join(history_lines)
        + "\n\nCurrent question:\n"
        + question
    )


def _important_memory_terms(text):
    words = [
        word
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", text.lower())
        if len(word) > 2
    ]
    stopwords = {
        "about",
        "are",
        "can",
        "does",
        "explain",
        "how",
        "its",
        "tell",
        "the",
        "their",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
    }

    return [
        word
        for word in words
        if word not in stopwords
    ]


def infer_followup_topic(messages):
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue

        terms = _important_memory_terms(message.get("content", ""))

        if terms:
            return " ".join(terms[:4])

    return None


def resolve_question_with_memory(question, messages):
    """
    Add a lightweight topic hint for pronoun-based follow-up questions.
    """

    if not messages:
        return question

    if not re.search(r"\b(it|its|they|them|their|that|those|these)\b", question, re.I):
        return question

    topic = infer_followup_topic(messages)

    if not topic:
        return question

    return f"{question}\nConversation topic: {topic}"


def get_source_name(metadata):
    normalized = normalize_chunk_metadata(metadata)

    return normalized.get("source") or normalized.get("file_name") or "Unknown"


def is_no_answer(answer):
    normalized_answer = answer.lower()

    return any(marker in normalized_answer for marker in NO_ANSWER_MARKERS)


def build_context(chunks):
    """
    Convert reranked chunks into a compact context block for the LLM.
    """

    context_parts = []

    for index, chunk in enumerate(chunks, start=1):
        metadata = normalize_chunk_metadata(
            chunk.get("metadata", {}),
            fallback_id=chunk.get("id"),
            fallback_index=index,
        )
        source = get_source_name(metadata)
        page_number = metadata.get("page_number")
        chunk_id = metadata.get("chunk_id", chunk.get("id", "unknown"))

        if page_number:
            citation = f"{source}, page {page_number}"
        else:
            citation = f"{source}, chunk {metadata.get('chunk_index', index)}"

        context_parts.append(
            f"[Source {index}: {citation}; ID: {chunk_id}]\n{chunk['text']}"
        )

    return "\n\n".join(context_parts)


def dedupe_chunks(chunks):
    unique_chunks = []
    seen = set()

    for chunk in chunks:
        metadata = normalize_chunk_metadata(chunk.get("metadata", {}))
        text = " ".join(chunk.get("text", "").split())
        words = _text_words(text)
        key = (
            metadata.get("dedupe_key"),
            get_source_name(metadata),
            metadata.get("page_number", ""),
            text.lower(),
        )

        if key in seen:
            continue

        is_near_duplicate = False

        for existing_chunk in unique_chunks:
            existing_words = _text_words(existing_chunk.get("text", ""))

            if not words or not existing_words:
                continue

            overlap = len(words.intersection(existing_words))
            union = len(words.union(existing_words))

            if union and overlap / union >= 0.9:
                is_near_duplicate = True
                break

        if is_near_duplicate:
            continue

        seen.add(key)
        unique_chunks.append(chunk)

    return unique_chunks


def build_sources(chunks):
    sources = []
    seen = set()

    for index, chunk in enumerate(chunks, start=1):
        metadata = normalize_chunk_metadata(
            chunk.get("metadata", {}),
            fallback_id=chunk.get("id"),
            fallback_index=index,
        )
        source = get_source_name(metadata)
        page_number = metadata.get("page_number")
        chunk_index = metadata.get("chunk_index", index)

        if page_number:
            label = f"{source} - Page {page_number}"
        elif source == "Plain Text":
            label = f"Plain Text - Chunk {chunk_index}"
        else:
            label = f"{source} - Chunk {chunk_index}"

        key = (
            source,
            page_number if page_number else chunk_index,
            label,
        )

        if key in seen:
            continue

        seen.add(key)
        sources.append(
            {
                "label": label,
                "chunk_id": metadata.get("chunk_id", chunk.get("id")),
                "document_id": metadata.get("document_id"),
                "document_name": source,
                "source": source,
                "file_name": metadata.get("file_name"),
                "file_type": metadata.get("file_type"),
                "page_number": page_number,
                "chunk_index": chunk_index,
                "relevance_score": chunk.get(
                    "rerank_score",
                    chunk.get("similarity_score"),
                ),
            }
        )

    return sources


def answer_question(
    question,
    messages=None,
    candidate_k=TOP_K_RETRIEVAL,
    top_k=TOP_K_FINAL,
    document_id=None,
):
    resolved_question = resolve_question_with_memory(
        question,
        messages or [],
    )
    started_query = rewrite_query_with_memory(
        resolved_question,
        messages or []
    )

    candidates = retrieve_candidates(
        started_query,
        top_k=candidate_k,
        document_id=document_id,
    )
    candidates = dedupe_chunks(candidates)

    reranked_chunks = rerank_documents(
        started_query,
        candidates,
        top_k=top_k
    )
    reranked_chunks = dedupe_chunks(reranked_chunks)

    if not reranked_chunks:
        return {
            "answer": "I could not find relevant information in the uploaded documents.",
            "sources": [],
            "retrieved_chunks": [],
            "question": question,
            "resolved_question": resolved_question,
            "search_query": started_query,
            "retrieved_chunk_count": 0,
            "context_length": 0,
            "candidate_count": 0,
            "reranked_count": 0,
            "llm_error": None,
            "generation_mode": None,
            "document_id": document_id,
        }

    context = build_context(
        reranked_chunks
    )

    llm_result = generate_answer(
        resolved_question,
        context
    )
    answer = llm_result["answer"]
    answer_found = not is_no_answer(answer)

    return {
        "answer": answer,
        "sources": build_sources(reranked_chunks) if answer_found else [],
        "retrieved_chunks": reranked_chunks,
        "question": question,
        "resolved_question": resolved_question,
        "search_query": started_query,
        "retrieved_chunk_count": len(reranked_chunks),
        "context_length": len(context),
        "candidate_count": len(candidates),
        "reranked_count": len(reranked_chunks),
        "llm_error": llm_result.get("error"),
        "generation_mode": llm_result.get("mode"),
        "document_id": document_id,
    }
