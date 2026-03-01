import React from "react";

/**
 * Renders the list of uploaded documents with file‑size and a delete button.
 */
function DocumentList({ documents, onDelete }) {
  if (!documents.length) {
    return (
      <p style={{ color: "#555", fontSize: "0.85rem", marginBottom: 8 }}>
        No documents uploaded yet.
      </p>
    );
  }

  const humanSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <ul className="doc-list">
      {documents.map((doc) => (
        <li key={doc.filename} className="doc-item">
          <span className="doc-name" title={doc.filename}>
            📄 {doc.filename}
          </span>
          <span className="doc-size">{humanSize(doc.size_bytes)}</span>
          <button
            className="btn btn-delete"
            onClick={() => onDelete(doc.filename)}
            title="Remove document"
          >
            ✕
          </button>
        </li>
      ))}
    </ul>
  );
}

export default DocumentList;
