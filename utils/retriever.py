from utils.embeddings import create_embeddings
from utils.metadata import normalize_chunk_metadata
from utils.vector_store import search_documents


def retrieve_candidates(question, top_k=5, document_id=None):
    """
    Convert the user question into an embedding and retrieve candidate chunks.
    Retrieval always comes from the knowledge base; chat memory only helps form
    a better search query.
    """

    question_embedding = create_embeddings(
        [question]
    )[0]

    results = search_documents(
        question_embedding,
        top_k=top_k,
        document_id=document_id,
    )

    candidates = []
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, document in enumerate(documents):
        metadata = normalize_chunk_metadata(
            metadatas[index] if index < len(metadatas) else {},
            fallback_id=ids[index] if index < len(ids) else None,
            fallback_index=index + 1,
        )
        distance = distances[index] if index < len(distances) else None

        candidates.append(
            {
                "id": ids[index] if index < len(ids) else metadata.get("chunk_id"),
                "text": document,
                "metadata": metadata,
                "distance": distance,
                "similarity_score": (
                    1 / (1 + distance)
                    if distance is not None
                    else None
                ),
            }
        )

    return candidates
