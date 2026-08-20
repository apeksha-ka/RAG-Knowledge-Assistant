import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_BASE = "http://localhost:8000";

function App() {
  const [stats, setStats] = useState({ document_count: 0, chunk_count: 0, documents: [] });
  const [file, setFile] = useState(null);
  const [text, setText] = useState("");
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState("current");
  const [currentDocumentId, setCurrentDocumentId] = useState("");
  const [answer, setAnswer] = useState(null);
  const [status, setStatus] = useState("");

  async function loadStats() {
    const response = await fetch(`${API_BASE}/documents`);
    const data = await response.json();
    setStats(data);

    if (!currentDocumentId && data.documents?.length) {
      setCurrentDocumentId(data.documents[data.documents.length - 1].document_id);
    }
  }

  useEffect(() => {
    loadStats();
  }, []);

  async function uploadFile() {
    if (!file) return;

    setStatus("Processing document...");
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${API_BASE}/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    setCurrentDocumentId(data.document_id);
    setStatus(`Indexed ${data.indexed_chunks} chunks.`);
    await loadStats();
  }

  async function uploadText() {
    if (!text.trim()) return;

    setStatus("Processing text...");
    const response = await fetch(`${API_BASE}/upload/text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();

    setCurrentDocumentId(data.document_id);
    setStatus(`Indexed ${data.indexed_chunks} chunks.`);
    await loadStats();
  }

  async function askQuestion(event) {
    event.preventDefault();
    if (!question.trim()) return;

    setStatus("Generating answer...");
    const response = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        document_id: scope === "current" ? currentDocumentId : null,
      }),
    });
    const data = await response.json();

    setAnswer(data);
    setStatus("");
  }

  return (
    <main>
      <header>
        <h1>RAG Knowledge Assistant</h1>
        <p>Understand your documents with AI</p>
      </header>

      <section>
        <h2>Upload Documents</h2>
        <input type="file" accept=".pdf,.docx" onChange={(event) => setFile(event.target.files[0])} />
        <button onClick={uploadFile}>Process Documents</button>
      </section>

      <section>
        <h2>Add Plain Text</h2>
        <textarea value={text} onChange={(event) => setText(event.target.value)} />
        <button onClick={uploadText}>Process Text</button>
      </section>

      <section className="metrics">
        <div><strong>{stats.document_count}</strong><span>Documents</span></div>
        <div><strong>{stats.chunk_count}</strong><span>Chunks</span></div>
        <div><strong>Semantic</strong><span>Search</span></div>
      </section>

      <section>
        <h2>Ask Your Documents</h2>
        <label>
          Search scope
          <select value={scope} onChange={(event) => setScope(event.target.value)}>
            <option value="current">Current document</option>
            <option value="all">All documents</option>
          </select>
        </label>

        {scope === "current" && (
          <select value={currentDocumentId} onChange={(event) => setCurrentDocumentId(event.target.value)}>
            {stats.documents.map((document) => (
              <option key={document.document_id} value={document.document_id}>
                {document.document_name}
              </option>
            ))}
          </select>
        )}

        <form onSubmit={askQuestion}>
          <input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="What do you want to know?" />
          <button type="submit">Ask</button>
        </form>
      </section>

      {status && <p className="status">{status}</p>}

      {answer && (
        <section>
          <h2>Answer</h2>
          <p>{answer.answer}</p>
          <h3>Sources</h3>
          <ol>
            {answer.sources.map((source) => (
              <li key={source.chunk_id}>
                {source.document_name} - {source.page_number ? `Page ${source.page_number}` : `Chunk ${source.chunk_index}`} - Relevance {source.relevance_score?.toFixed(2)}
              </li>
            ))}
          </ol>
          <details>
            <summary>Retrieved Context</summary>
            {answer.retrieved_chunks.map((chunk) => (
              <pre key={chunk.id}>{chunk.text}</pre>
            ))}
          </details>
        </section>
      )}
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
