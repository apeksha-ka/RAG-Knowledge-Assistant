import json
from uuid import uuid4

import streamlit as st

from utils.evaluation import evaluate_questions
from utils.indexing import (
    ChunkingError,
    EmbeddingError,
    EmptyDocumentError,
    ExtractionError,
    IndexingError,
    process_plain_text,
    process_uploaded_file,
)
from utils.rag_pipeline import answer_question
from utils.vector_store import (
    clear_documents,
    delete_document,
    get_collection_stats,
    set_collection_name,
)


st.set_page_config(
    page_title="RAG Knowledge Assistant",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 980px;
            padding-top: 2rem;
        }
        .app-subtitle {
            color: #4b5563;
            font-size: 1.1rem;
            margin-top: -0.5rem;
            margin-bottom: 1.5rem;
        }
        .knowledge-base-metric {
            border: 1px solid #374151;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            background: #1f2937;
        }
        .knowledge-base-metric-label {
            color: #d1d5db;
            font-size: 0.9rem;
            font-weight: 600;
            line-height: 1.2;
            margin-bottom: 0.35rem;
        }
        .knowledge-base-metric-value {
            color: #ffffff;
            font-size: 1.8rem;
            font-weight: 700;
            line-height: 1.2;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_state():
    st.session_state.setdefault(
        "collection_name",
        f"rag_session_{uuid4().hex}",
    )
    set_collection_name(st.session_state.collection_name)
    st.session_state.setdefault("document_processed", False)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_rag_result", None)
    st.session_state.setdefault("current_document_id", None)


def show_sources(sources):
    st.subheader("Sources")

    if not sources:
        st.info("No sources available.")
        return

    for index, source in enumerate(sources, start=1):
        relevance_score = source.get("relevance_score")
        page_number = source.get("page_number")
        source_name = source.get("source") or source.get("file_name") or source[
            "document_name"
        ]

        st.markdown(f"**{index}. {source_name}**")

        if page_number:
            st.caption(f"Page {page_number}")
        else:
            st.caption(f"Chunk {source['chunk_index']}")

        if relevance_score is not None:
            st.caption(f"Relevance: {relevance_score:.2f}")


def show_retrieved_context(chunks):
    with st.expander("▼ Retrieved Context"):
        if not chunks:
            st.info("No retrieved chunks to show.")
            return

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            title = (
                metadata.get("source")
                or metadata.get("file_name")
                or metadata.get("document_name")
                or "Unknown"
            )
            chunk_index = metadata.get("chunk_index", index)
            score = chunk.get("rerank_score", chunk.get("similarity_score"))
            score_label = f" · Relevance {score:.2f}" if score is not None else ""

            with st.expander(f"{title} - Chunk {chunk_index}{score_label}"):
                st.write(chunk["text"])


initialize_state()

st.title("RAG Knowledge Assistant")
st.markdown(
    '<div class="app-subtitle">Understand your documents with AI</div>',
    unsafe_allow_html=True,
)

stats = get_collection_stats()

st.subheader("Upload Documents")

with st.container(border=True):
    uploaded_files = st.file_uploader(
        "Drop PDF / DOCX files here",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Documents", use_container_width=True):
        total_chunks = 0
        failed_documents = 0
        processed_documents = []

        for uploaded_file in uploaded_files:
            try:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    result = process_uploaded_file(uploaded_file)
                    total_chunks += result["indexed_chunks"]
                    processed_documents.append(result)
            except ExtractionError as exc:
                failed_documents += 1
                st.error(str(exc))
            except EmptyDocumentError as exc:
                failed_documents += 1
                st.warning(str(exc))
            except ChunkingError as exc:
                failed_documents += 1
                st.error(f"Chunking failed: {exc}")
            except EmbeddingError as exc:
                failed_documents += 1
                st.error(f"Embedding failed: {exc}")
            except IndexingError as exc:
                failed_documents += 1
                st.error(f"ChromaDB indexing failed: {exc}")
            except Exception as exc:
                failed_documents += 1
                st.error(
                    f"Document processing failed for {uploaded_file.name}: {exc}"
                )

        if processed_documents:
            st.session_state.current_document_id = processed_documents[-1]["document_id"]

        if total_chunks:
            st.session_state.document_processed = True
            st.success(f"Indexed {total_chunks} chunks from uploaded documents.")
            st.rerun()
        elif not failed_documents:
            st.info("No new chunks were added. Matching content is already indexed.")


with st.expander("Add plain text"):
    plain_text = st.text_area(
        "Type or paste your text here",
        height=160,
        placeholder="Paste or type your document content here...",
    )

    if st.button("Process Text"):
        try:
            with st.spinner("Processing text..."):
                result = process_plain_text(plain_text)

            st.session_state.document_processed = True
            st.session_state.current_document_id = result["document_id"]
            st.success(
                f"Text processed successfully. {result['indexed_chunks']} chunks stored in ChromaDB."
            )
            st.rerun()
        except EmptyDocumentError as exc:
            st.warning(str(exc))
        except ChunkingError as exc:
            st.error(f"Chunking failed: {exc}")
        except EmbeddingError as exc:
            st.error(f"Embedding failed: {exc}")
        except IndexingError as exc:
            st.error(f"ChromaDB indexing failed: {exc}")
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Plain text processing failed: {exc}")


st.divider()
st.subheader("Knowledge Base")

documents_column, chunks_column, search_column = st.columns(3)
documents_column.markdown(
    f"""
    <div class="knowledge-base-metric">
        <div class="knowledge-base-metric-label">Documents</div>
        <div class="knowledge-base-metric-value">{stats["document_count"]}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
chunks_column.markdown(
    f"""
    <div class="knowledge-base-metric">
        <div class="knowledge-base-metric-label">Chunks</div>
        <div class="knowledge-base-metric-value">{stats["chunk_count"]}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
search_column.markdown(
    """
    <div class="knowledge-base-metric">
        <div class="knowledge-base-metric-label">Search</div>
        <div class="knowledge-base-metric-value">Semantic</div>
    </div>
    """,
    unsafe_allow_html=True,
)

document_options = {
    document["document_name"]: document["document_id"]
    for document in stats["documents"]
}

if stats["documents"]:
    document_names = [
        f"{document['document_name']} ({document['chunk_count']} chunks)"
        for document in stats["documents"]
    ]
    st.caption("Indexed documents: " + ", ".join(document_names))

scope_options = ["Current document", "All documents"]
scope_index = 0 if st.session_state.current_document_id else 1
search_scope = st.radio(
    "Search scope",
    scope_options,
    horizontal=True,
    index=scope_index,
)

selected_document_id = st.session_state.current_document_id

if search_scope == "Current document" and stats["documents"]:
    current_document_names = [
        document["document_name"]
        for document in stats["documents"]
        if document["document_id"] == st.session_state.current_document_id
    ]
    default_document_name = (
        current_document_names[0]
        if current_document_names
        else stats["documents"][-1]["document_name"]
    )
    selected_document_name = st.selectbox(
        "Current document",
        list(document_options.keys()),
        index=list(document_options.keys()).index(default_document_name),
    )
    selected_document_id = document_options[selected_document_name]
    st.session_state.current_document_id = selected_document_id
elif search_scope == "All documents":
    selected_document_id = None

if stats["documents"]:
    delete_options = {
        document["document_name"]: document["document_id"]
        for document in stats["documents"]
    }

    with st.expander("Manage indexed documents"):
        document_to_delete = st.selectbox(
            "Delete one document",
            list(delete_options.keys()),
        )

        if st.button("Delete Selected Document", type="secondary"):
            deleted_chunks = delete_document(delete_options[document_to_delete])

            if st.session_state.current_document_id == delete_options[document_to_delete]:
                st.session_state.current_document_id = None

            st.session_state.last_rag_result = None
            st.success(f"Deleted {deleted_chunks} chunks from {document_to_delete}.")
            st.rerun()

if st.button("Clear Knowledge Base", type="secondary"):
    clear_documents()
    st.session_state.document_processed = False
    st.session_state.messages = []
    st.session_state.last_rag_result = None
    st.session_state.current_document_id = None
    st.success("Knowledge base cleared.")
    st.rerun()

st.divider()
st.subheader("Ask your documents")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

with st.form("question_form", clear_on_submit=True):
    question = st.text_input(
        "Question",
        placeholder="What is machine learning?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("➤", use_container_width=True)

if submitted and question:
    stats = get_collection_stats()

    if stats["chunk_count"] == 0:
        st.warning("Please upload/process a document or text first.")
    else:
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Retrieving chunks and generating a grounded local answer..."):
            result = answer_question(
                question,
                messages=st.session_state.messages,
                candidate_k=5,
                top_k=3,
                document_id=selected_document_id,
            )

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
            }
        )
        st.session_state.last_rag_result = result

        with st.chat_message("assistant"):
            st.write(result["answer"])

        st.rerun()


if st.session_state.last_rag_result:
    st.divider()
    st.subheader("Answer")
    st.write(st.session_state.last_rag_result["answer"])
    show_sources(st.session_state.last_rag_result["sources"])
    show_retrieved_context(st.session_state.last_rag_result["retrieved_chunks"])


with st.expander("Developer Information"):
    st.caption("Uses a local LLM when available, with a grounded extractive fallback.")
    st.json(
        {
            "question": (
                st.session_state.last_rag_result or {}
            ).get("question"),
            "retrieved_chunk_count": (
                st.session_state.last_rag_result or {}
            ).get("retrieved_chunk_count"),
            "context_length": (
                st.session_state.last_rag_result or {}
            ).get("context_length"),
            "candidate_count": (
                st.session_state.last_rag_result or {}
            ).get("candidate_count"),
            "reranked_count": (
                st.session_state.last_rag_result or {}
            ).get("reranked_count"),
            "llm_error": (
                st.session_state.last_rag_result or {}
            ).get("llm_error"),
            "generation_mode": (
                st.session_state.last_rag_result or {}
            ).get("generation_mode"),
        }
    )

    st.write("Basic Evaluation")

    if st.button("Run Evaluation"):
        try:
            with open("evaluation_questions.json", "r", encoding="utf-8") as eval_file:
                evaluation_questions = json.load(eval_file)

            with st.spinner("Running evaluation..."):
                report = evaluate_questions(evaluation_questions)

            st.write(report)
        except FileNotFoundError:
            st.error("evaluation_questions.json was not found.")
        except Exception:
            st.error("Unable to run evaluation right now.")
