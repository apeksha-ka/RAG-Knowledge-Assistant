import hashlib
import os
import re
import tempfile

from utils.chunker import chunk_text
from utils.document_loader import load_docx, load_pdf_pages
from utils.embeddings import create_embeddings
from utils.vector_store import add_documents


class DocumentProcessingError(Exception):
    """Raised when document processing fails at a known pipeline stage."""


class ExtractionError(DocumentProcessingError):
    pass


class EmptyDocumentError(DocumentProcessingError):
    pass


class ChunkingError(DocumentProcessingError):
    pass


class EmbeddingError(DocumentProcessingError):
    pass


class IndexingError(DocumentProcessingError):
    pass


def normalize_chunk_text(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def build_document_id(document_name, file_type, content):
    if isinstance(content, str):
        content = content.encode("utf-8")

    document_hash = hashlib.sha256(content).hexdigest()
    document_key = f"{file_type}:{document_hash}"

    return hashlib.sha256(document_key.encode("utf-8")).hexdigest()[:16]


def build_chunk_metadata(
    chunks,
    document_id,
    document_name,
    file_type,
    source,
    page_number=None,
    start_index=1,
):
    metadata = []

    for chunk_offset, chunk in enumerate(chunks):
        chunk_index = start_index + chunk_offset
        chunk_key = "|".join(
            [
                document_id,
                document_name,
                file_type,
                str(page_number or ""),
                normalize_chunk_text(chunk),
            ]
        )
        chunk_hash = hashlib.sha256(chunk_key.encode("utf-8")).hexdigest()
        chunk_id = f"{document_id}_chunk_{chunk_index}"

        metadata.append(
            {
                "document_id": document_id,
                "document_name": document_name,
                "file_name": document_name,
                "file_type": file_type,
                "page_number": page_number if page_number is not None else "",
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "source": source,
                "chunk_text": chunk,
                "dedupe_key": chunk_hash,
            }
        )

    return metadata


def index_chunks(chunks, metadata):
    if not chunks:
        raise ChunkingError("No text chunks were created.")

    try:
        embeddings = create_embeddings(
            chunks
        )
    except Exception as exc:
        raise EmbeddingError(str(exc)) from exc

    try:
        return add_documents(
            chunks,
            embeddings,
            metadatas=metadata,
        )
    except Exception as exc:
        raise IndexingError(str(exc)) from exc


def process_pdf_path(file_path, document_name, document_id=None):
    with open(file_path, "rb") as document_file:
        content = document_file.read()

    document_id = document_id or build_document_id(
        document_name,
        "pdf",
        content,
    )
    try:
        pages = load_pdf_pages(file_path)
    except Exception as exc:
        raise ExtractionError(f"PDF extraction failed: {exc}") from exc

    extracted_text = "\n".join(page["text"] for page in pages)

    if not extracted_text.strip():
        raise EmptyDocumentError(
            "PDF extraction completed, but no searchable text was found."
        )

    all_chunks = []
    all_metadata = []
    next_chunk_index = 1

    for page in pages:
        if not page["text"].strip():
            continue

        try:
            chunks = chunk_text(
                page["text"],
                chunk_size=500,
                overlap=50,
            )
        except Exception as exc:
            raise ChunkingError(
                f"PDF chunking failed on page {page['page_number']}: {exc}"
            ) from exc

        metadata = build_chunk_metadata(
            chunks,
            document_id=document_id,
            document_name=document_name,
            file_type="pdf",
            source=document_name,
            page_number=page["page_number"],
            start_index=next_chunk_index,
        )

        all_chunks.extend(chunks)
        all_metadata.extend(metadata)
        next_chunk_index += len(chunks)

    indexed_chunks = index_chunks(
        all_chunks,
        all_metadata,
    )

    return {
        "document_id": document_id,
        "document_name": document_name,
        "file_type": "pdf",
        "indexed_chunks": indexed_chunks,
    }


def process_docx_path(file_path, document_name, document_id=None):
    with open(file_path, "rb") as document_file:
        content = document_file.read()

    document_id = document_id or build_document_id(
        document_name,
        "docx",
        content,
    )
    try:
        text = load_docx(file_path)
    except Exception as exc:
        raise ExtractionError(f"DOCX extraction failed: {exc}") from exc

    if not text.strip():
        raise EmptyDocumentError(
            "DOCX extraction completed, but no searchable text was found."
        )

    try:
        chunks = chunk_text(
            text,
            chunk_size=500,
            overlap=50,
        )
    except Exception as exc:
        raise ChunkingError(f"DOCX chunking failed: {exc}") from exc

    metadata = build_chunk_metadata(
        chunks,
        document_id=document_id,
        document_name=document_name,
        file_type="docx",
        source=document_name,
    )

    indexed_chunks = index_chunks(
        chunks,
        metadata,
    )

    return {
        "document_id": document_id,
        "document_name": document_name,
        "file_type": "docx",
        "indexed_chunks": indexed_chunks,
    }


def process_uploaded_file(uploaded_file):
    file_extension = os.path.splitext(
        uploaded_file.name
    )[1].lower()
    file_type = file_extension.lstrip(".")
    content = uploaded_file.getvalue()
    document_id = build_document_id(
        uploaded_file.name,
        file_type,
        content,
    )

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(content)
        file_path = temp_file.name

    try:
        if file_extension == ".pdf":
            return process_pdf_path(
                file_path,
                uploaded_file.name,
                document_id=document_id,
            )

        if file_extension == ".docx":
            return process_docx_path(
                file_path,
                uploaded_file.name,
                document_id=document_id,
            )

        raise ValueError("Unsupported file type. Please upload a PDF or DOCX file.")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def process_plain_text(text):
    if not text.strip():
        raise ValueError("Please enter some text first.")

    document_id = build_document_id(
        "Plain Text",
        "txt",
        text,
    )

    try:
        chunks = chunk_text(
            text,
            chunk_size=500,
            overlap=50,
        )
    except Exception as exc:
        raise ChunkingError(f"Plain text chunking failed: {exc}") from exc

    metadata = build_chunk_metadata(
        chunks,
        document_id=document_id,
        document_name="Plain Text",
        file_type="txt",
        source="Plain Text",
    )

    indexed_chunks = index_chunks(
        chunks,
        metadata,
    )

    return {
        "document_id": document_id,
        "document_name": "Plain Text",
        "file_type": "txt",
        "indexed_chunks": indexed_chunks,
    }
