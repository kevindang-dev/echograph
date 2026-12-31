//! Core AI orchestration pipeline wiring `AudioUtterance` streams, `TranscriptionPort`,
//! `Bm25KnowledgeIndex`, `SessionStorePort`, `LlmProvider`, `PipelineFsm`, and `CircuitBreaker`.

pub mod circuit_breaker;
#[cfg(feature = "local-whisper")]
pub mod local_whisper;
pub mod pipeline_fsm;
#[cfg(feature = "streaming-stt")]
pub mod speculative_stt;
pub mod synthesis;
pub mod transcription;
pub mod turn_context;

pub use turn_context::{ModelCooldowns, PipelineErrorEvent, PipelineTelemetryEvent};

use crate::ai::circuit_breaker::CircuitBreaker;
use crate::ai::pipeline_fsm::{PipelineFsm, PipelinePhase};
use crate::ai::synthesis::{DeterministicMockProvider, HttpLlmProvider};
use crate::ai::transcription::{DeterministicMockTranscriber, HttpSttTranscriber};
use crate::audio::dual_channel_adapter::DualChannelAudioAdapter;
use crate::audio::AudioUtterance;
use crate::config::{AppConfig, SynthesisProviderKind, TranscriptionProviderKind};
use crate::core::{execute_rag_synthesis_turn, InMemorySessionStore};
use crate::knowledge::Bm25KnowledgeIndex;
use crate::ports::{
    AudioCapturePort, EventSink, KnowledgeDocKind, KnowledgeDocument, KnowledgeIndexPort,
    LlmProvider, SessionStorePort, SynthesisOutput, TauriEventSink, TranscriptChannel,
    TranscriptEntry, TranscriptionPort,
};
use crate::vocab_fixer::apply_local_corrections;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub struct EchoPipeline {
    client: reqwest::Client,
    pub generation_counter: Arc<AtomicU64>,
    active_cancel: Mutex<Option<CancellationToken>>,
    pub cooldowns: Arc<ModelCooldowns>,
    pub llm_breaker: Arc<CircuitBreaker>,
    pub fsm: Arc<PipelineFsm>,
    pub knowledge: Arc<Bm25KnowledgeIndex>,
    pub session_store: Arc<InMemorySessionStore>,
    pub dual_channel: Arc<DualChannelAudioAdapter>,
    #[cfg(feature = "local-whisper")]
    pub whisper_manager: Arc<local_whisper::WhisperServerManager>,
    #[cfg(feature = "streaming-stt")]
    deepgram_cancel: Mutex<Option<CancellationToken>>,
    attached_docs: Mutex<Vec<KnowledgeDocument>>,
}

impl Default for EchoPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl EchoPipeline {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .tcp_nodelay(true)
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(8)
            .http2_keep_alive_interval(Duration::from_secs(15))
            .http2_keep_alive_timeout(Duration::from_secs(10))
            .http2_keep_alive_while_idle(true)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            client,
            generation_counter: Arc::new(AtomicU64::new(0)),
            active_cancel: Mutex::new(None),
            cooldowns: Arc::new(ModelCooldowns::default()),
            llm_breaker: Arc::new(CircuitBreaker::default()),
            fsm: Arc::new(PipelineFsm::new()),
            knowledge: Arc::new(Bm25KnowledgeIndex::new()),
            session_store: Arc::new(InMemorySessionStore::new()),
            dual_channel: Arc::new(DualChannelAudioAdapter::new(false)),
            #[cfg(feature = "local-whisper")]
            whisper_manager: Arc::new(local_whisper::WhisperServerManager::new()),
            #[cfg(feature = "streaming-stt")]
            deepgram_cancel: Mutex::new(None),
            attached_docs: Mutex::new(Vec::new()),
        }
    }

    pub fn next_generation(&self) -> (u64, CancellationToken) {
        let gen_id = self.generation_counter.fetch_add(1, Ordering::SeqCst) + 1;
        let token = CancellationToken::new();
        if let Ok(mut guard) = self.active_cancel.lock() {
            if let Some(prev) = guard.replace(token.clone()) {
                prev.cancel();
            }
        }
        (gen_id, token)
    }

    pub fn cancel_active(&self, sink: &dyn EventSink) {
        self.generation_counter.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.active_cancel.lock() {
            if let Some(prev) = guard.take() {
                prev.cancel();
            }
        }
        self.fsm.force_reset(sink);
    }

    /// Rebuild the in-RAM BM25 knowledge store from `<data_dir>/knowledge/`, attached
    /// session notes, and any existing session transcripts.
    pub fn rebuild_knowledge_index(&self, app: &AppHandle) {
        let knowledge_dir = crate::portable_paths::resolve_data_dir(app)
            .ok()
            .map(|p| p.join("knowledge"));
        let mut docs = self
            .attached_docs
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for tr in self.session_store.recent_transcripts(500) {
            docs.push(KnowledgeDocument {
                source: format!("transcript#{}", tr.id),
                text: tr.text,
                kind: KnowledgeDocKind::Transcript,
            });
        }
        self.knowledge
            .rebuild_from_directory_and_docs(knowledge_dir.as_deref(), docs);
    }

    pub fn add_in_memory_note(&self, source: String, text: String, kind: KnowledgeDocKind) {
        let doc = KnowledgeDocument { source, text, kind };
        if let Ok(mut guard) = self.attached_docs.lock() {
            guard.push(doc.clone());
        }
        self.knowledge.append_document(doc);
    }

    pub fn record_and_index_transcript(
        &self,
        app: &AppHandle,
        config: &AppConfig,
        channel: TranscriptChannel,
        raw_text: &str,
        stt_provider: String,
        stt_ms: u64,
    ) -> Option<TranscriptEntry> {
        let normalized = apply_local_corrections(raw_text, &config.vocab_corrections);
        let trimmed = normalized.trim();
        if trimmed.is_empty() {
            return None;
        }
        let _ = self
            .dual_channel
            .route_utterance(channel, trimmed.to_string());
        let entry = self.session_store.append_transcript(
            channel,
            trimmed.to_string(),
            stt_provider,
            stt_ms,
        );
        if config.enable_local_rag {
            self.knowledge.append_document(KnowledgeDocument {
                source: format!("transcript#{}", entry.id),
                text: entry.text.clone(),
                kind: KnowledgeDocKind::Transcript,
            });
        }
        let _ = app.emit("stt:transcript", &entry);
        Some(entry)
    }

    /// Resolve the active `TranscriptionPort` adapter according to `AppConfig` and compiled features.
    pub fn build_transcriber(&self, app: &AppHandle, config: &AppConfig) -> Arc<dyn TranscriptionPort> {
        match config.transcription_provider {
            TranscriptionProviderKind::Mock | TranscriptionProviderKind::DeepgramWs => {
                Arc::new(DeterministicMockTranscriber::new())
            }
            TranscriptionProviderKind::OpenAiCompatible | TranscriptionProviderKind::GeminiRest => {
                let http = HttpSttTranscriber::new(self.client.clone(), config.clone());
                if http.is_configured() {
                    Arc::new(http)
                } else {
                    Arc::new(DeterministicMockTranscriber::new())
                }
            }
            TranscriptionProviderKind::LocalWhisper => {
                #[cfg(feature = "local-whisper")]
                {
                    let model = local_whisper::WhisperModelId::parse(&config.local_whisper_model);
                    let status = local_whisper::inspect_local_whisper_status(app, model);
                    if status.binary_installed && status.model_installed {
                        return Arc::new(local_whisper::LocalWhisperTranscriber::new(
                            self.client.clone(),
                            Arc::clone(&self.whisper_manager),
                            std::path::PathBuf::from(status.binary_path),
                            std::path::PathBuf::from(status.model_path),
                            config.vocab_corrections.clone(),
                        ));
                    }
                }
                let _ = app;
                Arc::new(DeterministicMockTranscriber::new())
            }
        }
    }

    /// Resolve the active `LlmProvider` adapter (`DeterministicMockProvider` default offline,
    /// or opt-in `HttpLlmProvider` when configured).
    pub fn build_llm_provider(&self, config: &AppConfig) -> Arc<dyn LlmProvider> {
        match config.synthesis_provider {
            SynthesisProviderKind::Mock => Arc::new(DeterministicMockProvider::new()),
            SynthesisProviderKind::OpenAiCompatible | SynthesisProviderKind::GeminiRest => {
                let http = HttpLlmProvider::new(
                    self.client.clone(),
                    config.clone(),
                    Arc::clone(&self.llm_breaker),
                );
                if http.is_configured() {
                    Arc::new(http)
                } else {
                    Arc::new(DeterministicMockProvider::new())
                }
            }
        }
    }

    /// Execute a RAG-grounded synthesis or summarization query against the configured `LlmProvider`.
    pub async fn run_synthesis(
        &self,
        app: &AppHandle,
        config: &AppConfig,
        prompt: &str,
    ) -> Result<SynthesisOutput, String> {
        let (gen_id, cancel_token) = self.next_generation();
        let sink = TauriEventSink::new(app.clone());
        self.fsm
            .emit_transition(&sink, gen_id, PipelinePhase::Synthesizing);
        let provider = self.build_llm_provider(config);
        let res = execute_rag_synthesis_turn(
            provider.as_ref(),
            self.knowledge.as_ref(),
            self.session_store.as_ref(),
            &sink,
            gen_id,
            Arc::clone(&self.generation_counter),
            prompt,
            config.rag_top_k,
            cancel_token,
        )
        .await;

        match &res {
            Ok(_) => self.fsm.finish_generation(&sink, gen_id, false),
            Err(err) => {
                crate::logging::log_error("synthesis", err);
                sink.error("synthesis", err);
                self.fsm.finish_generation(&sink, gen_id, false);
            }
        }
        res
    }

    /// Background task consuming finalized VAD audio segments from `AudioGraphHost`,
    /// running `TranscriptionPort`, storing transcripts, and indexing them into Local RAG.
    pub fn spawn_audio_worker(
        self: Arc<Self>,
        app: AppHandle,
        config_arc: Arc<Mutex<AppConfig>>,
        mut utterance_rx: mpsc::UnboundedReceiver<AudioUtterance>,
    ) {
        tauri::async_runtime::spawn(async move {
            let sink = TauriEventSink::new(app.clone());
            while let Some(utt) = utterance_rx.recv().await {
                if utt.is_preview {
                    continue;
                }
                let cfg = config_arc
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let (gen_id, cancel_token) = self.next_generation();
                self.fsm
                    .emit_transition(&sink, gen_id, PipelinePhase::Transcribing);

                let transcriber = self.build_transcriber(&app, &cfg);
                match transcriber
                    .transcribe_wav(utt.wav_bytes, &cfg.tech_glossary, cancel_token)
                    .await
                {
                    Ok(out) if !out.text.trim().is_empty() => {
                        let _ = self.record_and_index_transcript(
                            &app,
                            &cfg,
                            utt.channel,
                            &out.text,
                            out.provider,
                            out.latency_ms,
                        );
                    }
                    Ok(_) => {}
                    Err(err) => {
                        crate::logging::log_error("stt", &err);
                        sink.error("stt", &err);
                    }
                }
                self.fsm.finish_generation(&sink, gen_id, true);
            }
        });
    }

    #[cfg(feature = "streaming-stt")]
    pub fn start_deepgram_streaming(
        self: &Arc<Self>,
        app: &AppHandle,
        config: &AppConfig,
    ) -> Result<mpsc::UnboundedSender<Vec<u8>>, String> {
        if config.deepgram_api_key.is_empty() {
            return Err("Deepgram API key is not set (ECHOGRAPH_DEEPGRAM_API_KEY).".to_string());
        }
        self.stop_deepgram_streaming();
        let cancel = CancellationToken::new();
        if let Ok(mut g) = self.deepgram_cancel.lock() {
            *g = Some(cancel.clone());
        }
        let (pcm_tx, pcm_rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let (final_tx, mut final_rx) =
            mpsc::unbounded_channel::<transcription::deepgram_ws::StreamingFinalUtterance>();
        transcription::deepgram_ws::spawn_deepgram_stream(
            app.clone(),
            config.deepgram_api_key.clone(),
            config.deepgram_model.clone(),
            config.tech_glossary.clone(),
            pcm_rx,
            final_tx,
            None,
            cancel.clone(),
        );
        let pipeline = Arc::clone(self);
        let app_clone = app.clone();
        let cfg_clone = config.clone();
        tauri::async_runtime::spawn(async move {
            while let Some(item) = final_rx.recv().await {
                if cancel.is_cancelled() {
                    break;
                }
                let _ = pipeline.record_and_index_transcript(
                    &app_clone,
                    &cfg_clone,
                    TranscriptChannel::SystemLoopback,
                    &item.text,
                    item.provider,
                    item.stt_ms,
                );
            }
        });
        Ok(pcm_tx)
    }

    #[cfg(feature = "streaming-stt")]
    pub fn stop_deepgram_streaming(&self) {
        if let Ok(mut g) = self.deepgram_cancel.lock() {
            if let Some(prev) = g.take() {
                prev.cancel();
            }
        }
    }

    pub fn wipe_session_and_zeroize(&self, sink: &dyn EventSink) {
        self.cancel_active(sink);
        #[cfg(feature = "streaming-stt")]
        self.stop_deepgram_streaming();
        self.dual_channel.release_mic_handle();
        self.session_store.wipe_and_zeroize();
        self.knowledge.wipe_and_zeroize();
        if let Ok(mut g) = self.attached_docs.lock() {
            g.clear();
        }
        self.cooldowns.clear();
        self.llm_breaker.reset();
        crate::ram_store::global_ram_store().wipe_all_and_zeroize();
    }
}
