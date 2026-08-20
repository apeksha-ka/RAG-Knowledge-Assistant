from sentence_transformers import util

from utils.embeddings import create_embeddings


def rerank_documents(question, documents, top_k=3):
    """
    Rerank retrieved candidates with the existing embedding model.

    This keeps the project lightweight and avoids adding another model that may
    download large files. The first-stage Chroma search finds candidates, then
    this second-stage reranker scores those candidates directly against the
    question and returns the best few chunks for the LLM context.
    """

    if not documents:
        return []

    try:
        question_embedding = create_embeddings(
            [question]
        )[0]

        document_texts = [
            document["text"]
            for document in documents
        ]

        document_embeddings = create_embeddings(
            document_texts
        )

        scores = util.cos_sim(
            question_embedding,
            document_embeddings
        )[0]
    except Exception:
        return documents[:top_k]

    reranked = []

    for index, document in enumerate(documents):
        scored_document = dict(document)
        scored_document["rerank_score"] = float(scores[index])
        reranked.append(scored_document)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked[:top_k]
