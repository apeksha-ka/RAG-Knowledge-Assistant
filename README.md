# RAG Knowledge Assistant

A Streamlit RAG application that indexes PDF, DOCX, and plain text into ChromaDB, retrieves the top candidate chunks, filters duplicate context, reranks the best chunks, and produces grounded local LLM answers with citations.

## Setup

Use the existing virtual environment if it is already working:

```bash
source venv/bin/activate
pip install -r requirements.txt
```

The embedding stack is intentionally pinned in `requirements.txt` to avoid accidental PyTorch/NumPy drift.

## Answer Generation

The app uses Sentence Transformers for embeddings and `google/flan-t5-small` through Hugging Face Transformers as a free local LLM. Answers are generated only from retrieved document context.

By default, the app loads Hugging Face models from the local cache so offline runs do not hang on network retries. To download the embedding model and local LLM the first time, run:

```bash
RAG_ALLOW_MODEL_DOWNLOAD=true streamlit run app.py
```

If the local model is unavailable, the app falls back to a grounded extractive answer so the project still works offline. If the retrieved context does not support the question, it returns:

```text
I could not find this information in the provided documents.
```

## Run Streamlit

```bash
streamlit run app.py
```

## Run FastAPI

```bash
uvicorn backend.main:app --reload
```

Available API endpoints:

- `GET /health`
- `GET /documents`
- `DELETE /documents`
- `DELETE /documents/{document_id}`
- `POST /upload`
- `POST /upload/text`
- `POST /query`
- `POST /ask`

`POST /ask` is kept as a compatibility alias for `POST /query`.

## Run Evaluation

```bash
python -m utils.evaluation
```

The evaluation is a lightweight local check for retrieval, answer availability, and source correctness. It does not require a paid API.

## Run React Frontend

The Streamlit app is the main UI. A starter React/Vite frontend is also included under `frontend/` and calls the FastAPI backend.

```bash
cd frontend
npm install
npm run dev
```

Keep FastAPI running at `http://localhost:8000` while using the React frontend.

## Manual Testing

1. Start Streamlit with `streamlit run app.py`.
2. Upload a PDF and click `Process Documents`.
3. Ask a question that should be answered by the PDF.
4. Confirm the answer cites that PDF in Sources.
5. Add DOCX or plain text content and process it.
6. Use `Search scope: Current document` to query only the selected document.
7. Use `Search scope: All documents` to query the full ChromaDB knowledge base.
8. Ask a question that is not present in the selected document and confirm the app says it could not find the information.

For the API, start FastAPI with `uvicorn backend.main:app --reload`, upload documents through `POST /upload`, then query with:

```json
{
  "question": "What is machine learning?",
  "document_id": "optional-current-document-id"
}
```

## RAG Flow

PDF/DOCX/Text -> extraction -> chunking -> embeddings -> ChromaDB -> question embedding -> vector search -> top 5 candidates -> duplicate filtering -> reranking -> top 3 chunks -> prompt -> local LLM -> grounded answer -> citations -> memory -> evaluation.
