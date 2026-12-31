import { invoke } from "@tauri-apps/api/core";
import type {
  AppConfig,
  AudioChannelMode,
  AudioDeviceInfo,
  AudioRuntimeStatus,
  HealthDiagnostics,
  KnowledgeDocKind,
  KnowledgeHit,
  KnowledgeStats,
  PublicConfigView,
  SessionSnapshot,
  SynthesisOutput,
  TranscriptChannel,
  TranscriptEntry,
} from "../types";

export function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    "__TAURI_INTERNALS__" in (window as unknown as Record<string, unknown>)
  );
}

export const tauriClient = {
  listAudioDevices: () => invoke<AudioDeviceInfo[]>("list_audio_devices"),
  getAudioStatus: () => invoke<AudioRuntimeStatus>("get_audio_status"),
  startAudioCapture: (deviceName?: string) =>
    invoke<string>("start_audio_capture", { deviceName: deviceName || null }),
  stopAudioCapture: () => invoke<void>("stop_audio_capture"),
  flushAudioSegment: () => invoke<void>("flush_audio_segment"),
  setAudioChannelMode: (mode: AudioChannelMode) =>
    invoke<AudioChannelMode>("set_audio_channel_mode", { mode }),
  submitManualTranscript: (text: string, channel?: TranscriptChannel) =>
    invoke<TranscriptEntry>("submit_manual_transcript", {
      text,
      channel: channel ?? "system_loopback",
    }),
  startRawWavRecording: (includeMic: boolean) =>
    invoke<void>("start_raw_wav_recording", { includeMic }),
  stopRawWavRecording: () =>
    invoke<{ uri: string; sizeBytes: number }>("stop_raw_wav_recording"),
  getKnowledgeStats: () => invoke<KnowledgeStats>("get_knowledge_stats"),
  searchKnowledgeIndex: (query: string, topK?: number) =>
    invoke<KnowledgeHit[]>("search_knowledge_index", {
      query,
      topK: topK ?? null,
    }),
  addKnowledgeNote: (
    title: string,
    content: string,
    kind: KnowledgeDocKind = "note"
  ) => invoke<KnowledgeStats>("add_knowledge_note", { title, content, kind }),
  rebuildKnowledgeIndex: () =>
    invoke<KnowledgeStats>("rebuild_knowledge_index"),
  runRagSynthesis: (prompt: string) =>
    invoke<SynthesisOutput>("run_rag_synthesis", { prompt }),
  cancelSynthesis: () => invoke<void>("cancel_synthesis"),
  getSessionSnapshot: () => invoke<SessionSnapshot>("get_session_snapshot"),
  configureSession: (
    title: string,
    tags: string[],
    referenceDocNames: string[]
  ) =>
    invoke("configure_session", { title, tags, referenceDocNames }),
  exportSessionMarkdown: () => invoke<string>("export_session_markdown"),
  wipeSession: () => invoke<SessionSnapshot>("wipe_session"),
  getConfig: () => invoke<PublicConfigView>("get_config"),
  updateConfig: (next: AppConfig) =>
    invoke<PublicConfigView>("update_config", { next }),
  getHealthDiagnostics: () =>
    invoke<HealthDiagnostics>("get_health_diagnostics"),
  exportDiagnosticLogs: () => invoke<string>("export_diagnostic_logs"),
};
