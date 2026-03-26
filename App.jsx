import { useState, useRef, useEffect } from "react";

const API_URL = "http://localhost:8000";

export default function App() {
  const [messages, setMessages]   = useState([]);
  const [input, setInput]         = useState("");
  const [loading, setLoading]     = useState(false);
  const [mode, setMode]           = useState("rag");
  const bottomRef                 = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleSend() {
    const question = input.trim();
    if (!question || loading) return;

    setMessages(prev => [...prev, { role: "user", text: question }]);
    setInput("");
    setLoading(true);

    try {
      const res  = await fetch(`${API_URL}/ask`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ question, mode }),
      });
      const data = await res.json();

      setMessages(prev => [...prev, {
        role:    "assistant",
        text:    data.answer,
        mode:    data.mode,
        sources: data.sources || [],
      }]);
    } catch {
      setMessages(prev => [...prev, {
        role: "assistant",
        text: "⚠️ Could not reach the API. Make sure api.py is running on port 8000.",
      }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ maxWidth: 720, margin: "0 auto", padding: "2rem 1rem", fontFamily: "sans-serif" }}>

      {/* Header */}
      <div style={{ marginBottom: "1.5rem" }}>
        <h1 style={{ fontSize: 20, fontWeight: 600, margin: 0 }}>RAG Question Answering</h1>
        <p style={{ fontSize: 13, color: "#888", margin: "4px 0 0" }}>
          Powered by FAISS + Mistral · SQuAD knowledge base
        </p>
      </div>

      {/* Mode Toggle */}
      <div style={{ display: "flex", gap: 8, marginBottom: "1.5rem" }}>
        {["rag", "plain"].map(m => (
          <button
            key={m}
            onClick={() => setMode(m)}
            style={{
              padding:      "5px 14px",
              borderRadius: 20,
              border:       "1px solid",
              borderColor:  mode === m ? "#4f46e5" : "#ddd",
              background:   mode === m ? "#4f46e5" : "transparent",
              color:        mode === m ? "#fff" : "#555",
              fontSize:     13,
              cursor:       "pointer",
              fontWeight:   mode === m ? 500 : 400,
            }}
          >
            {m === "rag" ? "🔍 RAG mode" : "💬 Plain LLM"}
          </button>
        ))}
        <span style={{ fontSize: 12, color: "#aaa", alignSelf: "center", marginLeft: 4 }}>
          {mode === "rag" ? "Retrieves context before answering" : "No retrieval — baseline"}
        </span>
      </div>

      {/* Chat window */}
      <div style={{
        border:       "1px solid #e5e7eb",
        borderRadius: 12,
        minHeight:    360,
        maxHeight:    480,
        overflowY:    "auto",
        padding:      "1rem",
        marginBottom: "1rem",
        background:   "#fafafa",
      }}>
        {messages.length === 0 && (
          <div style={{ textAlign: "center", color: "#bbb", marginTop: 80, fontSize: 14 }}>
            Ask anything about the SQuAD knowledge base
          </div>
        )}

        {messages.map((msg, i) => (
          <div key={i} style={{ marginBottom: "1.2rem" }}>

            {/* Bubble */}
            <div style={{
              display:      "flex",
              justifyContent: msg.role === "user" ? "flex-end" : "flex-start",
            }}>
              <div style={{
                maxWidth:     "80%",
                padding:      "10px 14px",
                borderRadius: msg.role === "user" ? "12px 12px 4px 12px" : "12px 12px 12px 4px",
                background:   msg.role === "user" ? "#4f46e5" : "#fff",
                color:        msg.role === "user" ? "#fff" : "#111",
                border:       msg.role === "user" ? "none" : "1px solid #e5e7eb",
                fontSize:     14,
                lineHeight:   1.6,
              }}>
                {msg.text}
              </div>
            </div>

            {/* Sources (only for RAG assistant messages) */}
            {msg.role === "assistant" && msg.sources?.length > 0 && (
              <div style={{ marginTop: 8, paddingLeft: 4 }}>
                <p style={{ fontSize: 11, color: "#aaa", margin: "0 0 4px", textTransform: "uppercase", letterSpacing: "0.05em" }}>
                  Sources retrieved
                </p>
                {msg.sources.slice(0, 3).map((s, j) => (
                  <div key={j} style={{
                    fontSize:     12,
                    color:        "#555",
                    borderLeft:   "2px solid #e0e0e0",
                    paddingLeft:  10,
                    marginBottom: 5,
                    lineHeight:   1.5,
                  }}>
                    <strong style={{ color: "#333" }}>{s.title}</strong> — {s.passage}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div style={{ fontSize: 13, color: "#aaa", fontStyle: "italic" }}>Thinking...</div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input row */}
      <div style={{ display: "flex", gap: 8 }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && handleSend()}
          placeholder="Ask a question..."
          style={{
            flex:         1,
            padding:      "10px 14px",
            borderRadius: 8,
            border:       "1px solid #e5e7eb",
            fontSize:     14,
            outline:      "none",
          }}
        />
        <button
          onClick={handleSend}
          disabled={loading || !input.trim()}
          style={{
            padding:      "10px 20px",
            borderRadius: 8,
            border:       "none",
            background:   loading || !input.trim() ? "#c7c7f0" : "#4f46e5",
            color:        "#fff",
            fontSize:     14,
            cursor:       loading || !input.trim() ? "not-allowed" : "pointer",
            fontWeight:   500,
          }}
        >
          Send
        </button>
      </div>

      {/* Sample questions */}
      <div style={{ marginTop: "1rem" }}>
        <p style={{ fontSize: 12, color: "#aaa", margin: "0 0 6px" }}>Try asking:</p>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {[
            "When was the Eiffel Tower built?",
            "What is photosynthesis?",
            "Who wrote Hamlet?",
            "What causes earthquakes?",
          ].map(q => (
            <button
              key={q}
              onClick={() => setInput(q)}
              style={{
                fontSize:     12,
                padding:      "4px 10px",
                borderRadius: 20,
                border:       "1px solid #e5e7eb",
                background:   "transparent",
                color:        "#555",
                cursor:       "pointer",
              }}
            >
              {q}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
