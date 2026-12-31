import { useState } from "react";
import { Database, Plus, RefreshCw, Search } from "lucide-react";
import type { KnowledgeHit, KnowledgeStats } from "../types";

interface KnowledgeSearchPanelProps {
  stats: KnowledgeStats;
  hits: KnowledgeHit[];
  onSearch: (query: string) => void;
  onAddNote: (title: string, content: string) => void;
  onRebuildIndex: () => void;
}

export function KnowledgeSearchPanel({
  stats,
  hits,
  onSearch,
  onAddNote,
  onRebuildIndex,
}: KnowledgeSearchPanelProps) {
  const [query, setQuery] = useState("");
  const [noteTitle, setNoteTitle] = useState("");
  const [noteContent, setNoteContent] = useState("");

  const handleAdd = () => {
    if (!noteTitle.trim() || !noteContent.trim()) return;
    onAddNote(noteTitle.trim(), noteContent.trim());
    setNoteTitle("");
    setNoteContent("");
  };

  return (
    <div className="grid-2">
      <section className="card">
        <div
          className="row"
          style={{ justifyContent: "space-between", marginBottom: "10px" }}
        >
          <h2 style={{ margin: 0 }}>Local BM25 RAG Search (100% Offline)</h2>
          <button type="button" className="btn" onClick={onRebuildIndex}>
            <RefreshCw size={14} /> Rebuild Index
          </button>
        </div>

        <div className="row" style={{ marginBottom: "12px" }}>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") onSearch(query);
            }}
            placeholder="Query local notes & transcripts (e.g. WASAPI ring buffer PostgreSQL)..."
          />
          <button
            type="button"
            className="btn primary"
            onClick={() => onSearch(query)}
            disabled={!query.trim()}
          >
            <Search size={14} /> Search
          </button>
        </div>

        <div className="list">
          {hits.length === 0 ? (
            <div className="list-item" style={{ color: "var(--text-secondary)" }}>
              Enter keywords to rank indexed notes and transcript chunks via
              in-RAM BM25 (k1=1.5, b=0.75).
            </div>
          ) : (
            hits.map((hit, idx) => (
              <div key={`${hit.source}-${idx}`} className="list-item">
                <div className="list-item-meta mono">
                  <span>
                    [{hit.source}] ({hit.kind})
                  </span>
                  <span>BM25: {hit.score.toFixed(3)}</span>
                </div>
                <div>{hit.text}</div>
              </div>
            ))
          )}
        </div>
      </section>

      <section className="card">
        <h2>
          <Database size={14} style={{ verticalAlign: "middle" }} /> Index Notes
          ({stats.totalChunks} chunks)
        </h2>

        <div className="field">
          <label htmlFor="note-title">Document / Note Name</label>
          <input
            id="note-title"
            type="text"
            value={noteTitle}
            onChange={(e) => setNoteTitle(e.target.value)}
            placeholder="e.g. architecture_notes.md"
          />
        </div>

        <div className="field">
          <label htmlFor="note-content">Content</label>
          <textarea
            id="note-content"
            value={noteContent}
            onChange={(e) => setNoteContent(e.target.value)}
            placeholder="Paste technical specs, meeting prep notes, or RFC snippets..."
          />
        </div>

        <div className="row" style={{ marginBottom: "14px" }}>
          <button
            type="button"
            className="btn primary"
            onClick={handleAdd}
            disabled={!noteTitle.trim() || !noteContent.trim()}
          >
            <Plus size={14} /> Add to In-RAM Index
          </button>
        </div>

        <div className="list">
          {stats.sources.map((src) => (
            <div
              key={`${src.source}-${src.kind}`}
              className="list-item mono"
              style={{ fontSize: "12px" }}
            >
              {src.source} — {src.chunks} chunk(s) [{src.kind}]
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
