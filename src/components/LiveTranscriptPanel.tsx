import { useState } from "react";
import { Download, Send } from "lucide-react";
import type { TranscriptChannel, TranscriptEntry } from "../types";

interface LiveTranscriptPanelProps {
  transcripts: TranscriptEntry[];
  onSubmitManualTranscript: (text: string, channel: TranscriptChannel) => void;
  onExportMarkdown: () => void;
  exportedMarkdown: string | null;
}

export function LiveTranscriptPanel({
  transcripts,
  onSubmitManualTranscript,
  onExportMarkdown,
  exportedMarkdown,
}: LiveTranscriptPanelProps) {
  const [draft, setDraft] = useState("");
  const [channel, setChannel] = useState<TranscriptChannel>("system_loopback");

  const handleSubmit = () => {
    const clean = draft.trim();
    if (!clean) return;
    onSubmitManualTranscript(clean, channel);
    setDraft("");
  };

  return (
    <div className="grid-2">
      <section className="card">
        <div
          className="row"
          style={{ justifyContent: "space-between", marginBottom: "10px" }}
        >
          <h2 style={{ margin: 0 }}>
            Live Session Transcript ({transcripts.length})
          </h2>
          <button type="button" className="btn" onClick={onExportMarkdown}>
            <Download size={14} /> Export Markdown
          </button>
        </div>

        <div className="list">
          {transcripts.length === 0 ? (
            <div className="list-item" style={{ color: "var(--text-secondary)" }}>
              No transcript segments captured yet. Start loopback capture or add
              a sample utterance on the right to test auto-indexing into Local
              RAG.
            </div>
          ) : (
            transcripts.map((item) => (
              <div key={item.id} className="list-item">
                <div className="list-item-meta mono">
                  <span>
                    #{item.id} [{item.channel}]
                  </span>
                  <span>
                    {item.sttProvider} ({item.sttMs}ms)
                  </span>
                </div>
                <div>{item.text}</div>
              </div>
            ))
          )}
        </div>
      </section>

      <section className="card">
        <h2>Offline Utterance Ingestion &amp; Export</h2>
        <div className="field">
          <label htmlFor="manual-channel">Speaker Channel</label>
          <select
            id="manual-channel"
            value={channel}
            onChange={(e) => setChannel(e.target.value as TranscriptChannel)}
          >
            <option value="system_loopback">System Loopback</option>
            <option value="local_mic">Local Mic</option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="manual-transcript">
            Append Utterance (Auto-indexed into BM25 Local RAG)
          </label>
          <textarea
            id="manual-transcript"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Type or paste a meeting statement to verify vocabulary normalization and live BM25 indexing..."
          />
        </div>

        <div className="row" style={{ marginBottom: "14px" }}>
          <button
            type="button"
            className="btn primary"
            onClick={handleSubmit}
            disabled={!draft.trim()}
          >
            <Send size={14} /> Append &amp; Index
          </button>
        </div>

        {exportedMarkdown !== null && (
          <div className="field">
            <label>Exported Session Markdown</label>
            <pre className="pre-block mono">{exportedMarkdown}</pre>
          </div>
        )}
      </section>
    </div>
  );
}
