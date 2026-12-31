//! Hexagonal Architecture ports decoupling core audio, Local RAG, transcription,
//! session state, and optional LLM synthesis from Tauri and concrete network adapters.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio_util::sync::CancellationToken;
use zeroize::Zeroize;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Outbound UI/telemetry event sink decoupled from `tauri::AppHandle`.
pub trait EventSink: Send + Sync {
    fn emit_json(&self, event: &str, payload: Value);

    fn notice(&self, message: &str) {
        self.emit_json(
            "ai:notice",
            serde_json::json!({ "message": message }),
        );
    }

    fn pipeline_status(&self, status: &str) {
        self.emit_json("pipeline:status", Value::String(status.to_string()));
    }

    fn error(&self, stage: &str, message: &str) {
        self.emit_json(
            "ai:error",
            serde_json::json!({ "stage": stage, "message": message }),
        );
    }
}

/// Production `EventSink` adapter backed by `tauri::AppHandle`.
#[derive(Clone)]
pub struct TauriEventSink {
    app: AppHandle,
}

impl TauriEventSink {
    pub fn new(app: AppHandle) -> Self {
        Self { app }
    }
}

impl EventSink for TauriEventSink {
    fn emit_json(&self, event: &str, payload: Value) {
        let _ = self.app.emit(event, payload);
    }
}

/// Logical audio capture channel mode.
/// `SystemOnly` is default so microphone handles remain unopened until explicitly enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioChannelMode {
    #[default]
    SystemOnly,
    SystemPlusMic,
}

impl AudioChannelMode {
    pub fn from_dual_channel_enabled(enabled: bool) -> Self {
        if enabled {
            Self::SystemPlusMic
        } else {
            Self::SystemOnly
        }
    }

    pub fn uses_mic(self) -> bool {
        matches!(self, Self::SystemPlusMic)
    }
}

/// Separated logical speaker stream (system loopback vs local participant microphone).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptChannel {
    /// Loopback `eRender`: remote meeting speakers or desktop playback.
    SystemLoopback,
    /// Microphone `eCapture`: local user microphone stream.
    LocalMic,
}

impl TranscriptChannel {
    pub fn label(self) -> &'static str {
        match self {
            Self::SystemLoopback => "system",
            Self::LocalMic => "mic",
        }
    }
}

/// Port governing dual-channel audio mode, RAII microphone occupancy, and speaker routing.
pub trait AudioCapturePort: Send + Sync {
    fn channel_mode(&self) -> AudioChannelMode;
    fn set_channel_mode(&self, mode: AudioChannelMode) -> Result<AudioChannelMode, String>;
    fn is_mic_active(&self) -> bool;
    fn release_mic_handle(&self);

    /// Route a transcribed utterance from either speaker channel.
    /// Returns `true` when the utterance should trigger primary transcript dispatch.
    fn route_utterance(&self, channel: TranscriptChannel, text: String) -> bool;
}

/// Document source type stored in the local BM25 knowledge index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeDocKind {
    Note,
    ReferenceDoc,
    Transcript,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeDocument {
    pub source: String,
    pub text: String,
    pub kind: KnowledgeDocKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeHit {
    pub source: String,
    pub text: String,
    pub score: f64,
    pub kind: KnowledgeDocKind,
}

/// Port for local full-text / BM25 knowledge indexing and retrieval.
pub trait KnowledgeIndexPort: Send + Sync {
    fn chunk_count(&self) -> usize;
    fn rebuild(&self, documents: Vec<KnowledgeDocument>);
    fn append_document(&self, document: KnowledgeDocument);
    fn search(&self, query: &str, top_k: usize) -> Vec<KnowledgeHit>;
    fn format_prompt_context(&self, query: &str, top_k: usize) -> Option<String>;
    fn wipe_and_zeroize(&self);
}

/// Normalized speech-to-text output returned by any `TranscriptionPort` adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptionOutput {
    pub text: String,
    pub provider: String,
    pub latency_ms: u64,
}

/// Hexagonal port abstracting speech-to-text backends (deterministic mock, local Whisper, or opt-in HTTP API).
pub trait TranscriptionPort: Send + Sync {
    fn provider_name(&self) -> &'static str;
    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: Vec<u8>,
        glossary: &'a [String],
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<TranscriptionOutput, String>>;
}

/// Conversation turn stored in memory and zeroized on session reset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Zeroize)]
#[serde(rename_all = "camelCase")]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

/// Transcript utterance recorded during a live capture session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Zeroize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptEntry {
    pub id: u64,
    pub timestamp_ms: u64,
    pub channel: String,
    pub text: String,
    pub stt_provider: String,
    pub stt_ms: u64,
}

/// Active meeting/workspace session context kept in memory and wiped cleanly on reset.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, Zeroize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceSessionContext {
    pub active: bool,
    pub title: String,
    pub tags: Vec<String>,
    pub reference_doc_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSnapshot {
    pub context: WorkspaceSessionContext,
    pub transcript_count: usize,
    pub transcripts: Vec<TranscriptEntry>,
    pub turn_count: usize,
    pub recent_turns: Vec<ChatTurn>,
}

/// Port owning active workspace metadata, rolling transcripts, and synthesis turns.
pub trait SessionStorePort: Send + Sync {
    fn configure_session(
        &self,
        title: String,
        tags: Vec<String>,
        reference_doc_names: Vec<String>,
    ) -> Result<WorkspaceSessionContext, String>;
    fn session_context(&self) -> WorkspaceSessionContext;

    fn append_transcript(
        &self,
        channel: TranscriptChannel,
        text: String,
        stt_provider: String,
        stt_ms: u64,
    ) -> TranscriptEntry;
    fn recent_transcripts(&self, limit: usize) -> Vec<TranscriptEntry>;

    fn push_turn(&self, user_text: String, assistant_text: String);
    fn recent_turns(&self, limit: usize) -> Vec<ChatTurn>;
    fn clear_turns(&self);
    fn wipe_and_zeroize(&self);
    fn snapshot(&self, recent_limit: usize) -> SessionSnapshot;
    fn export_markdown(&self) -> String;
}

/// Structured synthesis request passed to any `LlmProvider` adapter.
#[derive(Debug, Clone)]
pub struct SynthesisRequest {
    pub generation_id: u64,
    pub generation_counter: Arc<AtomicU64>,
    pub prompt: String,
    pub system_instruction: String,
    pub rag_hits: Vec<KnowledgeHit>,
    pub recent_transcripts: Vec<TranscriptEntry>,
    pub history: Vec<ChatTurn>,
}

/// Result returned by an `LlmProvider` adapter after streaming or offline synthesis completes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynthesisOutput {
    pub text: String,
    pub provider: String,
    pub latency_ms: u64,
    pub citations: Vec<String>,
}

/// Hexagonal synthesis port implemented by `DeterministicMockProvider` (default offline)
/// and optional opt-in standard HTTP API adapters (OpenAI-compatible / Ollama / Gemini REST).
pub trait LlmProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;
    fn is_configured(&self) -> bool;

    fn synthesize<'a>(
        &'a self,
        request: SynthesisRequest,
        sink: &'a dyn EventSink,
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<SynthesisOutput, String>>;
}
