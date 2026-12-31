import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  Activity,
  Database,
  FileText,
  Radio,
  SlidersHorizontal,
} from "lucide-react";
import { AudioDiagnosticsPanel } from "./components/AudioDiagnosticsPanel";
import { KnowledgeSearchPanel } from "./components/KnowledgeSearchPanel";
import { LiveTranscriptPanel } from "./components/LiveTranscriptPanel";
import { SummarySettingsPanel } from "./components/SummarySettingsPanel";
import {
  DEFAULT_BUILD_CAPABILITIES,
  fetchBuildCapabilities,
} from "./lib/buildCapabilities";
import { isTauriRuntime, tauriClient } from "./lib/tauriClient";
import {
  useWorkspaceStore,
  workspaceActions,
} from "./stores/useWorkspaceStore";
import {
  type AppConfig,
  type AudioChannelMode,
  type AudioDeviceInfo,
  type AudioLevelPayload,
  type AudioRuntimeStatus,
  type BuildCapabilities,
  DEFAULT_CONFIG,
  type HealthDiagnostics,
  type KnowledgeStats,
  type PublicConfigView,
  type TranscriptChannel,
  type TranscriptEntry,
} from "./types";

type ActiveTab = "audio" | "transcript" | "knowledge" | "summary";

const INITIAL_AUDIO_STATUS: AudioRuntimeStatus = {
  capturing: false,
  activeDevice: "",
  channelMode: "system_only",
  micStatus: { active: false, activeCount: 0, sources: [] },
  rawRecording: false,
};

export function App() {
  const workspace = useWorkspaceStore();
  const [tab, setTab] = useState<ActiveTab>("audio");
  const [capabilities, setCapabilities] = useState<BuildCapabilities>(
    DEFAULT_BUILD_CAPABILITIES
  );
  const [config, setConfig] = useState<PublicConfigView>(DEFAULT_CONFIG);
  const [devices, setDevices] = useState<AudioDeviceInfo[]>([]);
  const [selectedDevice, setSelectedDevice] = useState("");
  const [audioStatus, setAudioStatus] =
    useState<AudioRuntimeStatus>(INITIAL_AUDIO_STATUS);
  const [knowledgeStats, setKnowledgeStats] = useState<KnowledgeStats>({
    totalChunks: 0,
    sources: [],
  });
  const [health, setHealth] = useState<HealthDiagnostics | null>(null);
  const [exportedMarkdown, setExportedMarkdown] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const refreshRuntimeState = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const [caps, cfg, devs, st, kStats, snap, diag] = await Promise.all([
        fetchBuildCapabilities(),
        tauriClient.getConfig(),
        tauriClient.listAudioDevices(),
        tauriClient.getAudioStatus(),
        tauriClient.getKnowledgeStats(),
        tauriClient.getSessionSnapshot(),
        tauriClient.getHealthDiagnostics(),
      ]);
      setCapabilities(caps);
      setConfig(cfg);
      setSelectedDevice(cfg.preferredOutputDevice);
      setDevices(devs);
      setAudioStatus(st);
      setKnowledgeStats(kStats);
      setHealth(diag);
      workspaceActions.hydrateFromSnapshot(snap);
    } catch (err) {
      setErrorMessage(String(err));
    }
  }, []);

  useEffect(() => {
    void refreshRuntimeState();
    if (!isTauriRuntime()) return;

    const unlisteners = Promise.all([
      listen<AudioLevelPayload>("audio:level", (ev) => {
        workspaceActions.setAudioLevel(ev.payload);
      }),
      listen<TranscriptEntry>("stt:transcript", (ev) => {
        workspaceActions.appendTranscript(ev.payload);
        void tauriClient.getKnowledgeStats().then(setKnowledgeStats);
      }),
      listen<string>("pipeline:status", (ev) => {
        workspaceActions.setPipelineStatus(ev.payload);
      }),
      listen<{ generationId: number; token: string }>("llm:delta", (ev) => {
        workspaceActions.appendSynthesisDelta(
          ev.payload.generationId,
          ev.payload.token
        );
      }),
      listen<{ generationId: number; fullText: string }>("llm:done", (ev) => {
        workspaceActions.completeSynthesis(
          ev.payload.generationId,
          ev.payload.fullText
        );
      }),
      listen<{ stage: string; message: string }>("ai:error", (ev) => {
        setErrorMessage(`[${ev.payload.stage}] ${ev.payload.message}`);
      }),
    ]);

    return () => {
      void unlisteners.then((fns) => fns.forEach((fn) => fn()));
    };
  }, [refreshRuntimeState]);

  const runAction = async (fn: () => Promise<void>) => {
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await fn();
    } catch (err) {
      setErrorMessage(String(err));
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Radio size={18} color="#3b82f6" />
          <h1>EchoGraph</h1>
          <span className="badge mono">{capabilities.profile}</span>
        </div>
        <div className="row">
          <span
            className={`badge ${audioStatus.capturing ? "active" : ""}`}
          >
            {audioStatus.capturing ? "Capturing" : "Idle"}
          </span>
          <span className="badge mono">
            Pipeline: {workspace.pipelineStatus}
          </span>
          <span className="badge mono">
            RAG: {knowledgeStats.totalChunks} chunks
          </span>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Workspace sections">
        <button
          type="button"
          className={`tab-btn ${tab === "audio" ? "active" : ""}`}
          onClick={() => setTab("audio")}
        >
          <Activity size={14} /> Audio Diagnostics
        </button>
        <button
          type="button"
          className={`tab-btn ${tab === "transcript" ? "active" : ""}`}
          onClick={() => setTab("transcript")}
        >
          <FileText size={14} /> Live Transcript
        </button>
        <button
          type="button"
          className={`tab-btn ${tab === "knowledge" ? "active" : ""}`}
          onClick={() => setTab("knowledge")}
        >
          <Database size={14} /> Local RAG Search
        </button>
        <button
          type="button"
          className={`tab-btn ${tab === "summary" ? "active" : ""}`}
          onClick={() => setTab("summary")}
        >
          <SlidersHorizontal size={14} /> Summary &amp; Settings
        </button>
      </nav>

      <main className="main-content">
        {errorMessage && <div className="alert error">{errorMessage}</div>}
        {statusMessage && <div className="alert">{statusMessage}</div>}

        {tab === "audio" && (
          <AudioDiagnosticsPanel
            devices={devices}
            selectedDevice={selectedDevice}
            onSelectDevice={setSelectedDevice}
            onRefreshDevices={() =>
              void runAction(async () => {
                setDevices(await tauriClient.listAudioDevices());
                setHealth(await tauriClient.getHealthDiagnostics());
              })
            }
            audioStatus={audioStatus}
            audioLevel={workspace.audioLevel}
            capabilities={capabilities}
            health={health}
            onStartCapture={() =>
              void runAction(async () => {
                const dev = await tauriClient.startAudioCapture(selectedDevice);
                setStatusMessage(`Capturing system audio from: ${dev}`);
                setAudioStatus(await tauriClient.getAudioStatus());
              })
            }
            onStopCapture={() =>
              void runAction(async () => {
                await tauriClient.stopAudioCapture();
                setAudioStatus(await tauriClient.getAudioStatus());
                setStatusMessage("Audio capture stopped.");
              })
            }
            onFlushSegment={() =>
              void runAction(async () => {
                await tauriClient.flushAudioSegment();
              })
            }
            onChangeChannelMode={(mode: AudioChannelMode) =>
              void runAction(async () => {
                await tauriClient.setAudioChannelMode(mode);
                setAudioStatus(await tauriClient.getAudioStatus());
              })
            }
            onToggleRawRecording={() =>
              void runAction(async () => {
                if (audioStatus.rawRecording) {
                  const meta = await tauriClient.stopRawWavRecording();
                  setStatusMessage(
                    `Stored raw WAV clip in RAM (${meta.uri}, ${meta.sizeBytes} bytes).`
                  );
                } else {
                  await tauriClient.startRawWavRecording(
                    audioStatus.channelMode === "system_plus_mic"
                  );
                  setStatusMessage("Raw 16 kHz WAV capture started.");
                }
                setAudioStatus(await tauriClient.getAudioStatus());
              })
            }
          />
        )}

        {tab === "transcript" && (
          <LiveTranscriptPanel
            transcripts={workspace.transcripts}
            onSubmitManualTranscript={(text: string, ch: TranscriptChannel) =>
              void runAction(async () => {
                const entry = await tauriClient.submitManualTranscript(text, ch);
                workspaceActions.appendTranscript(entry);
                setKnowledgeStats(await tauriClient.getKnowledgeStats());
              })
            }
            onExportMarkdown={() =>
              void runAction(async () => {
                setExportedMarkdown(await tauriClient.exportSessionMarkdown());
              })
            }
            exportedMarkdown={exportedMarkdown}
          />
        )}

        {tab === "knowledge" && (
          <KnowledgeSearchPanel
            stats={knowledgeStats}
            hits={workspace.ragHits}
            onSearch={(q) =>
              void runAction(async () => {
                const hits = await tauriClient.searchKnowledgeIndex(q);
                workspaceActions.setRagHits(hits);
              })
            }
            onAddNote={(title, content) =>
              void runAction(async () => {
                const nextStats = await tauriClient.addKnowledgeNote(
                  title,
                  content
                );
                setKnowledgeStats(nextStats);
                setStatusMessage(`Indexed note '${title}' into BM25 store.`);
              })
            }
            onRebuildIndex={() =>
              void runAction(async () => {
                const nextStats = await tauriClient.rebuildKnowledgeIndex();
                setKnowledgeStats(nextStats);
                setStatusMessage(
                  `Rebuilt Local RAG index (${nextStats.totalChunks} chunks).`
                );
              })
            }
          />
        )}

        {tab === "summary" && (
          <SummarySettingsPanel
            config={config}
            capabilities={capabilities}
            synthesisStreaming={workspace.synthesisStreaming}
            synthesisText={workspace.synthesisText}
            lastSynthesis={workspace.lastSynthesis}
            onRunSynthesis={(prompt) =>
              void runAction(async () => {
                const out = await tauriClient.runRagSynthesis(prompt);
                workspaceActions.setSynthesisResult(out);
              })
            }
            onCancelSynthesis={() =>
              void runAction(async () => {
                await tauriClient.cancelSynthesis();
              })
            }
            onSaveConfig={(next: AppConfig) =>
              void runAction(async () => {
                const saved = await tauriClient.updateConfig(next);
                setConfig(saved);
                setStatusMessage("Configuration saved cleanly.");
              })
            }
            onWipeSession={() =>
              void runAction(async () => {
                await tauriClient.wipeSession();
                workspaceActions.reset();
                setExportedMarkdown(null);
                setKnowledgeStats(await tauriClient.getKnowledgeStats());
                setStatusMessage(
                  "Session transcripts, turns, and in-RAM RAG buffers zeroized."
                );
              })
            }
          />
        )}
      </main>
    </div>
  );
}
