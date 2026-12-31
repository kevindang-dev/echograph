import { useState } from "react";
import { Save, Sparkles, Square, Trash2 } from "lucide-react";
import type {
  AppConfig,
  BuildCapabilities,
  PublicConfigView,
  SynthesisOutput,
  SynthesisProviderKind,
  TranscriptionProviderKind,
} from "../types";

interface SummarySettingsPanelProps {
  config: PublicConfigView;
  capabilities: BuildCapabilities;
  synthesisStreaming: boolean;
  synthesisText: string;
  lastSynthesis: SynthesisOutput | null;
  onRunSynthesis: (prompt: string) => void;
  onCancelSynthesis: () => void;
  onSaveConfig: (next: AppConfig) => void;
  onWipeSession: () => void;
}

export function SummarySettingsPanel({
  config,
  capabilities,
  synthesisStreaming,
  synthesisText,
  lastSynthesis,
  onRunSynthesis,
  onCancelSynthesis,
  onSaveConfig,
  onWipeSession,
}: SummarySettingsPanelProps) {
  const [prompt, setPrompt] = useState(
    "Summarize the key technical decisions and action items from indexed notes and transcripts."
  );
  const [draft, setDraft] = useState<AppConfig>({ ...config });

  return (
    <div className="grid-2">
      <section className="card">
        <h2>RAG-Grounded Session Synthesis</h2>
        <div className="field">
          <label htmlFor="synthesis-prompt">
            Prompt (uses DeterministicMockProvider offline by default, or opt-in
            HTTP API)
          </label>
          <textarea
            id="synthesis-prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </div>

        <div className="row" style={{ marginBottom: "12px" }}>
          <button
            type="button"
            className="btn primary"
            disabled={synthesisStreaming || !prompt.trim()}
            onClick={() => onRunSynthesis(prompt)}
          >
            <Sparkles size={14} /> Run Synthesis
          </button>
          {synthesisStreaming && (
            <button
              type="button"
              className="btn danger"
              onClick={onCancelSynthesis}
            >
              <Square size={14} /> Cancel
            </button>
          )}
          <button type="button" className="btn danger" onClick={onWipeSession}>
            <Trash2 size={14} /> Wipe &amp; Zeroize Session
          </button>
        </div>

        {lastSynthesis && (
          <div className="badge mono" style={{ marginBottom: "8px" }}>
            Provider: {lastSynthesis.provider} | {lastSynthesis.latencyMs}ms |
            Citations: {lastSynthesis.citations.join(", ") || "none"}
          </div>
        )}

        <pre className="pre-block">
          {synthesisText ||
            "Run synthesis to produce a grounded summary citing your local BM25 knowledge index and session transcripts."}
        </pre>
      </section>

      <section className="card">
        <h2>Engine Configuration (Zero Persisted Secrets)</h2>

        <div className="field">
          <label htmlFor="stt-provider">Transcription Adapter</label>
          <select
            id="stt-provider"
            value={draft.transcriptionProvider}
            onChange={(e) =>
              setDraft({
                ...draft,
                transcriptionProvider: e.target
                  .value as TranscriptionProviderKind,
              })
            }
          >
            <option value="mock">Deterministic Mock STT (Offline)</option>
            <option value="open_ai_compatible">
              OpenAI-Compatible REST (via ECHOGRAPH_STT_API_KEY)
            </option>
            <option value="gemini_rest">
              Gemini REST STT (via ECHOGRAPH_STT_API_KEY)
            </option>
            {capabilities.localWhisper && (
              <option value="local_whisper">
                Local whisper.cpp Server (Offline)
              </option>
            )}
            {capabilities.streamingStt && (
              <option value="deepgram_ws">
                Deepgram WebSocket Streaming (via ECHOGRAPH_DEEPGRAM_API_KEY)
              </option>
            )}
          </select>
        </div>

        <div className="field">
          <label htmlFor="llm-provider">Synthesis Adapter</label>
          <select
            id="llm-provider"
            value={draft.synthesisProvider}
            onChange={(e) =>
              setDraft({
                ...draft,
                synthesisProvider: e.target.value as SynthesisProviderKind,
              })
            }
          >
            <option value="mock">
              Deterministic Mock RAG Provider (Offline Default)
            </option>
            <option value="open_ai_compatible">
              OpenAI-Compatible / Local Ollama HTTP SSE
            </option>
            <option value="gemini_rest">
              Gemini REST SSE (via ECHOGRAPH_LLM_API_KEY)
            </option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="llm-base-url">
            Optional HTTP Base URL (e.g.
            http://localhost:11434/v1/chat/completions)
          </label>
          <input
            id="llm-base-url"
            type="text"
            value={draft.llmBaseUrl}
            onChange={(e) =>
              setDraft({ ...draft, llmBaseUrl: e.target.value })
            }
            placeholder="Leave empty for provider default"
          />
        </div>

        <div className="row">
          <div className="field" style={{ flex: 1 }}>
            <label htmlFor="vad-rms">VAD RMS Threshold</label>
            <input
              id="vad-rms"
              type="number"
              step="0.001"
              min="0.001"
              max="0.25"
              value={draft.vadRmsThreshold}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  vadRmsThreshold: Number(e.target.value) || 0.006,
                })
              }
            />
          </div>
          <div className="field" style={{ flex: 1 }}>
            <label htmlFor="rag-topk">Local RAG Top-K</label>
            <input
              id="rag-topk"
              type="number"
              min="1"
              max="12"
              value={draft.ragTopK}
              onChange={(e) =>
                setDraft({ ...draft, ragTopK: Number(e.target.value) || 4 })
              }
            />
          </div>
        </div>

        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="badge mono">
            Env Keys: LLM={config.hasLlmApiKey ? "set" : "none"} | STT=
            {config.hasSttApiKey ? "set" : "none"}
          </span>
          <button
            type="button"
            className="btn primary"
            onClick={() => onSaveConfig(draft)}
          >
            <Save size={14} /> Save Config
          </button>
        </div>
      </section>
    </div>
  );
}
