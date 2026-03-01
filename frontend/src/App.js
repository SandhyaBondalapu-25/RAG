import React, { useState, useEffect, useCallback } from "react";
import axios from "axios";

import FileUpload from "./components/FileUpload";
import DocumentList from "./components/DocumentList";
import ChatInterface from "./components/ChatInterface";
import "./App.css";

const API = process.env.REACT_APP_API_URL || "http://localhost:8000";

function App() {
  const [documents, setDocuments] = useState([]);
  const [ingested, setIngested] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [status, setStatus] = useState("");

  /* ── Fetch document list ────────────────────────────────── */
  const fetchDocs = useCallback(async () => {
    try {
      const { data } = await axios.get(`${API}/documents`);
      setDocuments(data);
    } catch {
      /* server may not be up yet */
    }
  }, []);

  useEffect(() => {
    fetchDocs();
  }, [fetchDocs]);

  /* ── Upload handler ─────────────────────────────────────── */
  const handleUpload = async (acceptedFiles) => {
    const form = new FormData();
    acceptedFiles.forEach((f) => form.append("files", f));
    setStatus("Uploading…");
    try {
      const { data } = await axios.post(`${API}/upload`, form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setStatus(data.message);
      fetchDocs();
    } catch (err) {
      setStatus(err.response?.data?.detail || "Upload failed");
    }
  };

  /* ── Delete handler ─────────────────────────────────────── */
  const handleDelete = async (filename) => {
    try {
      await axios.delete(`${API}/documents/${filename}`);
      fetchDocs();
    } catch (err) {
      setStatus(err.response?.data?.detail || "Delete failed");
    }
  };

  /* ── Ingest handler ─────────────────────────────────────── */
  const handleIngest = async () => {
    setIngesting(true);
    setStatus("Ingesting documents — this may take a few minutes…");
    try {
      const { data } = await axios.post(`${API}/ingest`);
      setStatus(
        `${data.message}  (${data.documents_loaded} docs → ${data.chunks_created} chunks)`
      );
      setIngested(true);
    } catch (err) {
      setStatus(err.response?.data?.detail || "Ingestion failed");
    } finally {
      setIngesting(false);
    }
  };

  /* ── Ask handler ────────────────────────────────────────── */
  const handleAsk = async (question) => {
    const { data } = await axios.post(`${API}/ask`, { question });
    return data;
  };

  /* ── Render ─────────────────────────────────────────────── */
  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <h1>📄 RAG Document Q&amp;A</h1>
        <p className="subtitle">
          Upload documents, build an index, and ask questions
        </p>
      </header>

      <main className="app-main">
        {/* Left panel – documents */}
        <section className="panel panel-docs">
          <h2>Documents</h2>

          <FileUpload onUpload={handleUpload} />

          <DocumentList documents={documents} onDelete={handleDelete} />

          <button
            className="btn btn-ingest"
            onClick={handleIngest}
            disabled={ingesting || documents.length === 0}
          >
            {ingesting ? "Processing…" : "⚙ Ingest Documents"}
          </button>

          {status && <p className="status-msg">{status}</p>}
        </section>

        {/* Right panel – chat */}
        <section className="panel panel-chat">
          <h2>Ask a Question</h2>
          <ChatInterface onAsk={handleAsk} disabled={!ingested && !documents.length} />
        </section>
      </main>
    </div>
  );
}

export default App;
