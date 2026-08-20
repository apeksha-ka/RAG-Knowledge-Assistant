import hashlib
import re

import chromadb
from uuid import uuid4

from utils.metadata import normalize_chunk_metadata


# ==================================================
# CREATE CHROMA CLIENT
# ==================================================

client = chromadb.PersistentClient(
    path="./data/chroma_db"
)

DEFAULT_COLLECTION_NAME = "rag_documents"
collection_name = DEFAULT_COLLECTION_NAME


# ==================================================
# CREATE / GET COLLECTION
# ==================================================

collection = client.get_or_create_collection(
    name=collection_name
)


def _get_collection():
    global collection

    collection = client.get_or_create_collection(
        name=collection_name
    )

    return collection


def set_collection_name(name):
    """
    Route vector-store operations to a specific Chroma collection.
    Streamlit stores this name in session state so reruns keep the current
    session's knowledge base while app restarts start from a fresh collection.
    """

    global collection_name, collection

    collection_name = name
    collection = client.get_or_create_collection(
        name=collection_name
    )

    return collection


def get_collection_name():
    return collection_name


# ==================================================
# ADD DOCUMENTS
# ==================================================

def add_documents(chunks, embeddings, metadatas=None):
    """
    Store document chunks and their embeddings
    in ChromaDB.
    """

    active_collection = _get_collection()

    prepared_metadatas = []
    prepared_chunks = []
    prepared_embeddings = []

    existing_keys = set()

    if active_collection.count() > 0:
        existing = active_collection.get(
            include=["metadatas", "documents"]
        )

        for document, metadata in zip(
            existing.get("documents", []),
            existing.get("metadatas", []),
        ):
            existing_keys.add(
                _dedupe_key(document, metadata or {})
            )

    for index, chunk in enumerate(chunks):
        metadata = {}

        if metadatas:
            metadata.update(metadatas[index])

        metadata.setdefault("chunk_id", f"chunk_{uuid4().hex}_{index + 1}")
        metadata.setdefault("chunk_index", index + 1)
        metadata.setdefault("chunk_text", chunk)
        metadata.setdefault("document_id", "unknown_document")
        metadata.setdefault("document_name", "Unknown")
        metadata.setdefault("file_name", metadata["document_name"])
        metadata.setdefault("file_type", "txt")
        metadata.setdefault("source", metadata["file_name"])
        metadata.setdefault("dedupe_key", _dedupe_key(chunk, metadata))

        if metadata.get("page_number") is None:
            metadata["page_number"] = ""

        metadata = normalize_chunk_metadata(
            metadata,
            fallback_id=metadata["chunk_id"],
            fallback_index=index + 1,
        )

        duplicate_key = _dedupe_key(chunk, metadata)

        if duplicate_key in existing_keys:
            continue

        existing_keys.add(duplicate_key)
        prepared_metadatas.append(metadata)
        prepared_chunks.append(chunk)
        prepared_embeddings.append(embeddings[index])

    ids = [metadata["chunk_id"] for metadata in prepared_metadatas]

    if not prepared_chunks:
        return 0

    active_collection.upsert(
        ids=ids,
        documents=prepared_chunks,
        embeddings=[
            embedding.tolist()
            for embedding in prepared_embeddings
        ],
        metadatas=prepared_metadatas
    )

    return len(prepared_chunks)


def _dedupe_key(chunk, metadata):
    key_parts = [
        metadata.get("document_name", "Unknown"),
        metadata.get("document_id", "unknown_document"),
        metadata.get("file_type", "text"),
        str(metadata.get("page_number", "")),
        _normalize_chunk_text(chunk or metadata.get("chunk_text", "")),
    ]

    return hashlib.sha256(
        "|".join(key_parts).encode("utf-8")
    ).hexdigest()


def _normalize_chunk_text(text):
    return re.sub(r"\s+", " ", text.strip().lower())


# ==================================================
# SEARCH DOCUMENTS
# ==================================================

def search_documents(
    query_embedding,
    top_k=5,
    document_id=None,
):
    """
    Search ChromaDB for the most relevant
    document chunks.
    """

    active_collection = _get_collection()

    if active_collection.count() == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    query_kwargs = {
        "query_embeddings": [
            query_embedding.tolist()
        ],
        "n_results": min(top_k, active_collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }

    if document_id:
        query_kwargs["where"] = {
            "document_id": document_id
        }

    results = active_collection.query(**query_kwargs)

    return results


def clear_documents():
    """
    Clear the ChromaDB collection without touching original uploaded files.
    """

    global collection

    try:
        client.delete_collection(
            name=collection_name
        )
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name
    )


def delete_document(document_id):
    """
    Delete every chunk that belongs to one indexed document.
    """

    active_collection = _get_collection()

    if active_collection.count() == 0:
        return 0

    existing = active_collection.get(
        where={
            "document_id": document_id
        },
        include=["metadatas"],
    )
    ids = existing.get("ids", [])

    if not ids:
        return 0

    active_collection.delete(ids=ids)

    return len(ids)


def get_collection_stats():
    """
    Return basic document and chunk counts for the sidebar.
    """

    active_collection = _get_collection()
    chunk_count = active_collection.count()

    if chunk_count == 0:
        return {
            "document_count": 0,
            "chunk_count": 0,
            "documents": [],
        }

    results = active_collection.get(
        include=["metadatas"]
    )

    documents_by_id = {}

    for metadata in results.get("metadatas", []):
        metadata = normalize_chunk_metadata(metadata)
        document_id = metadata.get("document_id", "unknown_document")
        document_name = metadata.get("source", metadata.get("document_name", "Unknown"))
        file_type = metadata.get("file_type", "txt")

        if document_id not in documents_by_id:
            documents_by_id[document_id] = {
                "document_id": document_id,
                "document_name": document_name,
                "file_type": file_type,
                "chunk_count": 0,
            }

        documents_by_id[document_id]["chunk_count"] += 1

    documents = list(documents_by_id.values())

    return {
        "document_count": len(documents),
        "chunk_count": chunk_count,
        "documents": documents,
    }
