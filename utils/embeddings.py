import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model():
    allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "").lower() in {
        "1",
        "true",
        "yes",
    }

    return SentenceTransformer(
        EMBEDDING_MODEL,
        local_files_only=not allow_download,
    )


def create_embeddings(chunks):
    model = get_embedding_model()
    embeddings = model.encode(chunks)

    return embeddings
