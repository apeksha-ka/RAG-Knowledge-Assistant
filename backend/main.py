import os
import tempfile
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from utils.indexing import process_docx_path, process_pdf_path, process_plain_text
from utils.rag_pipeline import answer_question
from utils.vector_store import clear_documents, delete_document, get_collection_stats


app = FastAPI(
    title="RAG Knowledge Assistant API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    document_id: Optional[str] = None


class TextUploadRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.get("/documents")
def documents():
    return get_collection_stats()


@app.delete("/documents")
def delete_documents():
    clear_documents()

    return {
        "status": "cleared"
    }


@app.delete("/documents/{document_id}")
def delete_one_document(document_id: str):
    deleted_chunks = delete_document(document_id)

    if deleted_chunks == 0:
        raise HTTPException(
            status_code=404,
            detail="Document was not found.",
        )

    return {
        "document_id": document_id,
        "deleted_chunks": deleted_chunks,
    }


@app.post("/upload/text")
def upload_text(request: TextUploadRequest):
    try:
        result = process_plain_text(
            request.text
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to index text.") from exc

    return {
        **result
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in {".pdf", ".docx"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX uploads are supported.",
        )

    content = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp_file:
        temp_file.write(content)
        temp_path = temp_file.name

    try:
        if extension == ".pdf":
            result = process_pdf_path(
                temp_path,
                file.filename or "uploaded.pdf",
            )
        else:
            result = process_docx_path(
                temp_path,
                file.filename or "uploaded.docx",
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to index document.") from exc
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return {
        "filename": file.filename,
        **result,
    }


@app.post("/query")
def query(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question is required.",
        )

    stats = get_collection_stats()

    if stats["chunk_count"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents have been indexed.",
        )

    return answer_question(
        request.question,
        messages=request.messages,
        candidate_k=5,
        top_k=3,
        document_id=request.document_id,
    )


@app.post("/ask")
def ask(request: AskRequest):
    return query(request)
