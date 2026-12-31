use echograph_lib::ai::circuit_breaker::{CircuitBreaker, CircuitStateSnapshot};
use echograph_lib::ai::pipeline_fsm::{PipelineFsm, PipelinePhase};
use echograph_lib::ai::synthesis::{DeterministicMockProvider, HttpLlmProvider};
use echograph_lib::config::{AppConfig, SynthesisProviderKind};
use echograph_lib::core::{
    execute_rag_synthesis_turn, InMemorySessionStore, MAX_REFERENCE_DOCS, MAX_SESSION_TURNS,
};
use echograph_lib::knowledge::Bm25KnowledgeIndex;
use echograph_lib::ports::{
    EventSink, KnowledgeDocKind, KnowledgeDocument, KnowledgeIndexPort, LlmProvider,
    SessionStorePort, TranscriptChannel,
};
use serde_json::Value;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct RecordingEventSink {
    events: Mutex<Vec<(String, Value)>>,
}

impl RecordingEventSink {
    fn names(&self) -> Vec<String> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .map(|(n, _)| n.clone())
            .collect()
    }
}

impl EventSink for RecordingEventSink {
    fn emit_json(&self, event: &str, payload: Value) {
        self.events.lock().unwrap().push((event.to_string(), payload));
    }
}

#[tokio::test]
async fn offline_rag_synthesis_turn_streams_grounded_citations_without_api_keys() {
    let provider = DeterministicMockProvider::new();
    assert!(provider.is_configured());

    let knowledge = Bm25KnowledgeIndex::new();
    knowledge.rebuild(vec![
        KnowledgeDocument {
            source: "design_doc.md".to_string(),
            text: "EchoGraph separates audio capture, BM25 retrieval, and synthesis via Hexagonal ports."
                .to_string(),
            kind: KnowledgeDocKind::Note,
        },
        KnowledgeDocument {
            source: "release_notes.md".to_string(),
            text: "Feature flags allow compiling a lite default profile or full profile with local Whisper."
                .to_string(),
            kind: KnowledgeDocKind::ReferenceDoc,
        },
    ]);

    let store = InMemorySessionStore::new();
    store
        .configure_session(
            "Architecture Sync".to_string(),
            vec!["Rust".to_string(), "rust".to_string(), "RAG".to_string()],
            vec!["design_doc.md".to_string()],
        )
        .expect("session configuration must succeed");
    store.append_transcript(
        TranscriptChannel::SystemLoopback,
        "Let us confirm how Hexagonal ports keep tests 100% offline.".to_string(),
        "deterministic_mock_stt".to_string(),
        1,
    );

    let sink = RecordingEventSink::default();
    let gen_counter = Arc::new(AtomicU64::new(1));
    let output = execute_rag_synthesis_turn(
        &provider,
        &knowledge,
        &store,
        &sink,
        1,
        gen_counter,
        "Summarize how EchoGraph uses Hexagonal ports and feature flags",
        3,
        CancellationToken::new(),
    )
    .await
    .expect("offline synthesis must succeed");

    assert_eq!(output.provider, "deterministic_mock_rag");
    assert!(output.text.contains("design_doc.md"));
    assert!(output.citations.contains(&"design_doc.md".to_string()));
    assert_eq!(store.recent_turns(4).len(), 2);

    let event_names = sink.names();
    assert!(event_names.iter().any(|e| e == "pipeline:status"));
    assert!(event_names.iter().any(|e| e == "llm:delta"));
    assert!(event_names.iter().any(|e| e == "llm:done"));

    let md = store.export_markdown();
    assert!(md.contains("# Architecture Sync"));
    assert!(md.contains("Hexagonal ports keep tests 100% offline"));
}

#[test]
fn http_llm_provider_remains_disabled_without_credentials_and_allows_local_ollama() {
    let client = reqwest::Client::new();
    let breaker = Arc::new(CircuitBreaker::default());

    let cloud_unconfigured = AppConfig {
        synthesis_provider: SynthesisProviderKind::OpenAiCompatible,
        llm_base_url: "https://api.openai.com/v1/chat/completions".to_string(),
        ..AppConfig::default()
    };
    let p_cloud = HttpLlmProvider::new(client.clone(), cloud_unconfigured, Arc::clone(&breaker));
    assert!(!p_cloud.is_configured());

    let ollama_local = AppConfig {
        synthesis_provider: SynthesisProviderKind::OpenAiCompatible,
        llm_base_url: "http://localhost:11434/v1/chat/completions".to_string(),
        llm_model: "llama3.2".to_string(),
        ..AppConfig::default()
    };
    let p_ollama = HttpLlmProvider::new(client, ollama_local, breaker);
    assert!(p_ollama.is_configured());
}

#[test]
fn session_store_enforces_doc_cap_bounded_turns_and_zeroize_on_wipe() {
    let store = InMemorySessionStore::new();
    let too_many: Vec<String> = (0..=MAX_REFERENCE_DOCS).map(|i| format!("doc_{i}.md")).collect();
    assert!(store
        .configure_session("Overloaded Session".to_string(), vec![], too_many)
        .is_err());

    for i in 0..20 {
        store.push_turn(format!("Query {i}"), format!("Summary {i}"));
    }
    let snap = store.snapshot(50);
    assert_eq!(snap.turn_count, MAX_SESSION_TURNS);

    store.wipe_and_zeroize();
    let wiped = store.snapshot(50);
    assert!(!wiped.context.active);
    assert_eq!(wiped.turn_count, 0);
    assert_eq!(wiped.transcript_count, 0);
}

#[test]
fn pipeline_fsm_and_circuit_breaker_enforce_resilience_invariants() {
    let fsm = PipelineFsm::new();
    assert_eq!(fsm.transition(5, PipelinePhase::Transcribing), PipelinePhase::Transcribing);
    assert_eq!(fsm.transition(6, PipelinePhase::Synthesizing), PipelinePhase::Synthesizing);
    // Stale generation 5 cannot override generation 6.
    assert_eq!(fsm.transition(5, PipelinePhase::Error), PipelinePhase::Synthesizing);

    let breaker = CircuitBreaker::with_cooldown(Duration::from_millis(50));
    let t0 = Instant::now();
    breaker.record_failure(t0);
    assert_eq!(breaker.state_snapshot(), CircuitStateSnapshot::Open);
    assert!(breaker.should_bypass_primary(t0 + Duration::from_millis(10)));
    assert!(!breaker.should_bypass_primary(t0 + Duration::from_millis(60)));
    assert_eq!(breaker.state_snapshot(), CircuitStateSnapshot::HalfOpen);
    breaker.record_success();
    assert_eq!(breaker.state_snapshot(), CircuitStateSnapshot::Closed);
}
