import { Activity, Mic, Play, RefreshCw, Square, Volume2 } from "lucide-react";
import { formatRmsDbfs } from "../stores/useWorkspaceStore";
import type {
  AudioChannelMode,
  AudioDeviceInfo,
  AudioLevelPayload,
  AudioRuntimeStatus,
  BuildCapabilities,
  HealthDiagnostics,
} from "../types";

interface AudioDiagnosticsPanelProps {
  devices: AudioDeviceInfo[];
  selectedDevice: string;
  onSelectDevice: (device: string) => void;
  onRefreshDevices: () => void;
  audioStatus: AudioRuntimeStatus;
  audioLevel: AudioLevelPayload;
  capabilities: BuildCapabilities;
  health: HealthDiagnostics | null;
  onStartCapture: () => void;
  onStopCapture: () => void;
  onFlushSegment: () => void;
  onChangeChannelMode: (mode: AudioChannelMode) => void;
  onToggleRawRecording: () => void;
}

export function AudioDiagnosticsPanel({
  devices,
  selectedDevice,
  onSelectDevice,
  onRefreshDevices,
  audioStatus,
  audioLevel,
  capabilities,
  health,
  onStartCapture,
  onStopCapture,
  onFlushSegment,
  onChangeChannelMode,
  onToggleRawRecording,
}: AudioDiagnosticsPanelProps) {
  const rmsPercent = Math.min(100, Math.round(audioLevel.rms * 400));

  return (
    <div className="grid-2">
      <section className="card">
        <h2>AudioGraphHost Capture Control</h2>
        <div className="field">
          <label htmlFor="output-device">System Output Loopback Device</label>
          <div className="row">
            <select
              id="output-device"
              value={selectedDevice}
              onChange={(e) => onSelectDevice(e.target.value)}
            >
              <option value="">Default System Output (Auto-Rebind)</option>
              {devices.map((dev) => (
                <option key={dev.name} value={dev.name}>
                  {dev.name} {dev.isDefault ? "(Default)" : ""}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn"
              onClick={onRefreshDevices}
              title="Refresh output devices"
            >
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>

        <div className="field">
          <label htmlFor="channel-mode">Capture Channel Mode</label>
          <select
            id="channel-mode"
            value={audioStatus.channelMode}
            onChange={(e) =>
              onChangeChannelMode(e.target.value as AudioChannelMode)
            }
          >
            <option value="system_only">System Loopback Only (Default)</option>
            <option value="system_plus_mic">
              Dual-Channel (System Loopback + Local Mic)
            </option>
          </select>
        </div>

        <div className="row">
          {!audioStatus.capturing ? (
            <button
              type="button"
              className="btn primary"
              onClick={onStartCapture}
            >
              <Play size={14} /> Start Loopback Capture
            </button>
          ) : (
            <>
              <button
                type="button"
                className="btn danger"
                onClick={onStopCapture}
              >
                <Square size={14} /> Stop Capture
              </button>
              <button type="button" className="btn" onClick={onFlushSegment}>
                Flush Current Utterance
              </button>
            </>
          )}

          {capabilities.rawRecorder && (
            <button
              type="button"
              className="btn"
              onClick={onToggleRawRecording}
            >
              <Mic size={14} />
              {audioStatus.rawRecording
                ? "Stop Raw WAV Capture"
                : "Record Raw 16kHz WAV"}
            </button>
          )}
        </div>
      </section>

      <section className="card">
        <h2>Real-Time Signal &amp; Runtime Diagnostics</h2>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="badge">
            <Volume2 size={13} />
            {audioLevel.deviceName || audioStatus.activeDevice || "Idle"}
          </span>
          <span className={`badge ${audioLevel.speechActive ? "active" : ""}`}>
            <Activity size={13} />
            {audioLevel.speechActive ? "VAD: Speech" : "VAD: Silence"}
          </span>
        </div>

        <div className="meter-track" aria-label="RMS signal level">
          <div
            className={`meter-fill ${audioLevel.speechActive ? "voice" : ""}`}
            style={{ width: `${rmsPercent}%` }}
          />
        </div>

        <div className="list">
          <div className="list-item mono" style={{ fontSize: "12px" }}>
            <div>
              Signal RMS: {audioLevel.rms.toFixed(4)} (
              {formatRmsDbfs(audioLevel.rms)})
            </div>
            <div>
              Input Format: {audioLevel.sampleRate} Hz, {audioLevel.channels}{" "}
              ch -&gt; 16,000 Hz mono (rubato SincFixedIn)
            </div>
            <div>
              Mic RAII Handles: {audioStatus.micStatus.activeCount} active (
              {audioStatus.micStatus.sources.join(", ") || "none"})
            </div>
          </div>

          <div className="list-item mono" style={{ fontSize: "12px" }}>
            <div>
              Cargo Profile: {capabilities.profile} (local-whisper:{" "}
              {String(capabilities.localWhisper)}, streaming-stt:{" "}
              {String(capabilities.streamingStt)}, raw-recorder:{" "}
              {String(capabilities.rawRecorder)})
            </div>
            {health && (
              <>
                <div>
                  Host Working Set: {health.memory.hostRamMb.toFixed(1)} MB |
                  Circuit Breaker: {health.llmCircuitState}
                </div>
                <div>
                  Local RAG Chunks: {health.ragChunks} | RAM Store:{" "}
                  {health.ramStoreItems} items ({health.ramStoreBytes} bytes)
                </div>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
