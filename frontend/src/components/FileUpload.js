import React, { useCallback } from "react";
import { useDropzone } from "react-dropzone";

/**
 * Drag‑and‑drop file upload zone.
 * Accepts PDF, TXT and MD files.
 */
function FileUpload({ onUpload }) {
  const onDrop = useCallback(
    (acceptedFiles) => {
      if (acceptedFiles.length > 0) onUpload(acceptedFiles);
    },
    [onUpload]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "application/pdf": [".pdf"],
      "text/plain": [".txt"],
      "text/markdown": [".md"],
    },
    multiple: true,
  });

  return (
    <div
      {...getRootProps()}
      className={`dropzone ${isDragActive ? "dropzone-active" : ""}`}
    >
      <input {...getInputProps()} />
      {isDragActive ? (
        <p>Drop files here …</p>
      ) : (
        <p>
          📂 Drag &amp; drop PDF, TXT, or MD files here
          <br />
          <span style={{ fontSize: "0.78rem", color: "#666" }}>
            or click to browse
          </span>
        </p>
      )}
    </div>
  );
}

export default FileUpload;
