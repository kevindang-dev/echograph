export type AudioChannelMode = "system_only" | "system_plus_mic";
export type TranscriptChannel = "system_loopback" | "local_mic";
export type KnowledgeDocKind = "note" | "reference_doc" | "transcript";
export type TranscriptionProviderKind =
  | "mock"
  | "open_ai_compatible"
  | "gemini_rest"
  | "deepgram_ws"
  | "local_whisper";
export type SynthesisProviderKind =
  | "mock"
  | "open_ai_compatible"
  | "gemini_rest";

export interface BuildCapabilities {
  profile: "lite" | "full" | "custom";
  localWhisper: boolean;
  streamingStt: boolean;
  rawRecorder: boolean;
}

export interface VocabCorrection {
  spokenHint: string;
  correctTerm: string;
}

export interface AppConfig {
  preferredOutputDevice: string;
  enableDualChannelMic: boolean;
  vadRmsThreshold: number;
  vadSilenceHangoverMs: number;
  enableLocalRag: boolean;
  ragTopK: number;
  transcriptionProvider: TranscriptionProviderKind;
  sttBaseUrl: string;
  sttModel: string;
  deepgramModel: string;
  localWhisperModel: string;
  synthesisProvider: SynthesisProviderKind;
  llmBaseUrl: string;
  llmModel: string;
  techGlossary: string[];
  vocabCorrections: VocabCorrection[];
}

export interface PublicConfigView extends AppConfig {
  hasLlmApiKey: boolean;
  hasSttApiKey: boolean;
  hasDeepgramApiKey: boolean;
}

export interface AudioDeviceInfo {
  name: string;
  isDefault: boolean;
}

export interface MicHandleStatus {
  active: boolean;
  activeCount: number;
  sources: string[];
}

export interface AudioRuntimeStatus {
  capturing: boolean;
  activeDevice: string;
  channelMode: AudioChannelMode;
  micStatus: MicHandleStatus;
  rawRecording: boolean;
}

export interface AudioLevelPayload {
  rms: number;
  speechActive: boolean;
  deviceName: string;
  sampleRate: number;
  channels: number;
}

export interface TranscriptEntry {
  id: number;
  timestampMs: number;
  channel: string;
  text: string;
  sttProvider: string;
  sttMs: number;
}

export interface KnowledgeSourceSummary {
  source: string;
  kind: KnowledgeDocKind;
  chunks: number;
}

export interface KnowledgeStats {
  totalChunks: number;
  sources: KnowledgeSourceSummary[];
}

export interface KnowledgeHit {
  source: string;
  text: string;
  score: number;
  kind: KnowledgeDocKind;
}

export interface ChatTurn {
  role: string;
  content: string;
}

export interface WorkspaceSessionContext {
  active: boolean;
  title: string;
  tags: string[];
  referenceDocNames: string[];
}

export interface SessionSnapshot {
  context: WorkspaceSessionContext;
  transcriptCount: number;
  transcripts: TranscriptEntry[];
  turnCount: number;
  recentTurns: ChatTurn[];
}

export interface SynthesisOutput {
  text: string;
  provider: string;
  latencyMs: number;
  citations: string[];
}

export interface HealthDiagnostics {
  capabilities: BuildCapabilities;
  memory: {
    hostRamMb: number;
    onBattery: boolean;
  };
  portable: {
    portableActive: boolean;
    modeLabel: string;
    dataDir: string;
  };
  micStatus: MicHandleStatus;
  llmCircuitState: "closed" | "open" | "half_open";
  ragChunks: number;
  ramStoreItems: number;
  ramStoreBytes: number;
}

export const DEFAULT_CONFIG: PublicConfigView = {
  preferredOutputDevice: "",
  enableDualChannelMic: false,
  vadRmsThreshold: 0.006,
  vadSilenceHangoverMs: 500,
  enableLocalRag: true,
  ragTopK: 4,
  transcriptionProvider: "mock",
  sttBaseUrl: "",
  sttModel: "whisper-1",
  deepgramModel: "nova-3",
  localWhisperModel: "small_q5_1",
  synthesisProvider: "mock",
  llmBaseUrl: "",
  llmModel: "gpt-4o-mini",
  techGlossary: ["PostgreSQL", "Rust", "Tauri", "WASAPI", "BM25"],
  vocabCorrections: [],
  hasLlmApiKey: false,
  hasSttApiKey: false,
  hasDeepgramApiKey: false,
};
