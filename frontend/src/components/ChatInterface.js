import React, { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";

/**
 * Chat interface — question input + scrollable message history
 * with collapsible source references.
 */
function ChatInterface({ onAsk, disabled }) {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  /* Auto-scroll to newest message */
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSend = async () => {
    const question = input.trim();
    if (!question || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: question }]);
    setInput("");
    setLoading(true);

    try {
      const data = await onAsk(question);
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: data.answer,
          sources: data.sources,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text:
            "⚠ " +
            (err.response?.data?.detail ||
              "Something went wrong. Make sure documents are ingested."),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="chat-area">
      {/* Messages */}
      <div className="messages">
        {messages.length === 0 && (
          <p style={{ color: "#555", fontSize: "0.85rem" }}>
            Ask a question about your documents…
          </p>
        )}

        {messages.map((m, i) => (
          <Message key={i} msg={m} />
        ))}

        {loading && (
          <div className="msg msg-bot">
            <span className="loader" /> Thinking…
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input row */}
      <div className="chat-input-row">
        <input
          className="chat-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKey}
          placeholder="Type your question…"
          disabled={disabled || loading}
        />
        <button
          className="btn btn-ask"
          onClick={handleSend}
          disabled={disabled || loading || !input.trim()}
        >
          Ask
        </button>
      </div>
    </div>
  );
}

/* ── Single message bubble ─────────────────────────────────── */
function Message({ msg }) {
  const [showSources, setShowSources] = useState(false);

  if (msg.role === "user") {
    return <div className="msg msg-user">{msg.text}</div>;
  }

  return (
    <div className="msg msg-bot">
      <ReactMarkdown>{msg.text}</ReactMarkdown>

      {msg.sources?.length > 0 && (
        <>
          <button
            className="sources-toggle"
            onClick={() => setShowSources((s) => !s)}
          >
            {showSources ? "▾ Hide sources" : "▸ Show sources"} (
            {msg.sources.length})
          </button>

          {showSources && (
            <ul className="sources-list">
              {msg.sources.map((s, i) => (
                <li key={i}>
                  <strong>{s.metadata?.filename || "unknown"}</strong>
                  {s.metadata?.page !== undefined && ` — p.${s.metadata.page + 1}`}
                  <br />
                  {s.content?.slice(0, 200)}…
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </div>
  );
}

export default ChatInterface;
