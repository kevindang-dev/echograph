//! Thread-safe, zeroize-on-wipe in-memory session state store and framework-agnostic
//! RAG-grounded synthesis turn runner.

use crate::ports::{
    ChatTurn, EventSink, KnowledgeIndexPort, LlmProvider, SessionSnapshot, SessionStorePort,
    SynthesisOutput, SynthesisRequest, TranscriptChannel, TranscriptEntry, WorkspaceSessionContext,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;
use zeroize::Zeroize;

pub const MAX_REFERENCE_DOCS: usize = 8;
pub const MAX_SESSION_TURNS: usize = 24;
pub const MAX_TRANSCRIPT_ENTRIES: usize = 500;

#[derive(Debug, Default)]
struct SessionInner {
    context: WorkspaceSessionContext,
    transcripts: Vec<TranscriptEntry>,
    turns: Vec<ChatTurn>,
}

/// Thread-safe, zeroize-on-wipe implementation of `SessionStorePort`.
#[derive(Debug, Default)]
pub struct InMemorySessionStore {
    inner: Mutex<SessionInner>,
    next_transcript_id: AtomicU64,
}

impl InMemorySessionStore {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SessionInner::default()),
            next_transcript_id: AtomicU64::new(1),
        }
    }
}

fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for raw in tags {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !out.iter().any(|t: &String| t.eq_ignore_ascii_case(trimmed)) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn normalize_doc_names(names: Vec<String>) -> Result<Vec<String>, String> {
    let cleaned: Vec<String> = names
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.len() > MAX_REFERENCE_DOCS {
        return Err(format!(
            "At most {MAX_REFERENCE_DOCS} reference documents may be attached per session (received {}).",
            cleaned.len()
        ));
    }
    Ok(cleaned)
}

impl SessionStorePort for InMemorySessionStore {
    fn configure_session(
        &self,
        title: String,
        tags: Vec<String>,
        reference_doc_names: Vec<String>,
    ) -> Result<WorkspaceSessionContext, String> {
        let docs = normalize_doc_names(reference_doc_names)?;
        let clean_tags = normalize_tags(tags);
        let clean_title = title.trim().to_string();
        if clean_title.is_empty() {
            return Err("Session title must not be empty.".to_string());
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "Session state lock poisoned".to_string())?;
        guard.context.zeroize();
        guard.context = WorkspaceSessionContext {
            active: true,
            title: clean_title,
            tags: clean_tags,
            reference_doc_names: docs,
        };
        Ok(guard.context.clone())
    }

    fn session_context(&self) -> WorkspaceSessionContext {
        self.inner
            .lock()
            .map(|g| g.context.clone())
            .unwrap_or_default()
    }

    fn append_transcript(
        &self,
        channel: TranscriptChannel,
        text: String,
        stt_provider: String,
        stt_ms: u64,
    ) -> TranscriptEntry {
        let id = self.next_transcript_id.fetch_add(1, Ordering::SeqCst);
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let entry = TranscriptEntry {
            id,
            timestamp_ms,
            channel: channel.label().to_string(),
            text: text.trim().to_string(),
            stt_provider,
            stt_ms,
        };
        if let Ok(mut guard) = self.inner.lock() {
            guard.transcripts.push(entry.clone());
            if guard.transcripts.len() > MAX_TRANSCRIPT_ENTRIES {
                let excess = guard.transcripts.len() - MAX_TRANSCRIPT_ENTRIES;
                for mut dropped in guard.transcripts.drain(0..excess) {
                    dropped.zeroize();
                }
            }
        }
        entry
    }

    fn recent_transcripts(&self, limit: usize) -> Vec<TranscriptEntry> {
        if limit == 0 {
            return Vec::new();
        }
        self.inner
            .lock()
            .map(|g| {
                let len = g.transcripts.len();
                let start = len.saturating_sub(limit);
                g.transcripts[start..].to_vec()
            })
            .unwrap_or_default()
    }

    fn push_turn(&self, user_text: String, assistant_text: String) {
        let u = user_text.trim();
        let a = assistant_text.trim();
        if u.is_empty() && a.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            if !u.is_empty() {
                guard.turns.push(ChatTurn {
                    role: "user".to_string(),
                    content: u.to_string(),
                });
            }
            if !a.is_empty() {
                guard.turns.push(ChatTurn {
                    role: "assistant".to_string(),
                    content: a.to_string(),
                });
            }
            if guard.turns.len() > MAX_SESSION_TURNS {
                let excess = guard.turns.len() - MAX_SESSION_TURNS;
                for mut dropped in guard.turns.drain(0..excess) {
                    dropped.zeroize();
                }
            }
        }
    }

    fn recent_turns(&self, limit: usize) -> Vec<ChatTurn> {
        if limit == 0 {
            return Vec::new();
        }
        self.inner
            .lock()
            .map(|g| {
                let len = g.turns.len();
                let start = len.saturating_sub(limit);
                g.turns[start..].to_vec()
            })
            .unwrap_or_default()
    }

    fn clear_turns(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            for mut t in guard.turns.drain(..) {
                t.zeroize();
            }
        }
    }

    fn wipe_and_zeroize(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.context.zeroize();
            guard.context = WorkspaceSessionContext::default();
            for mut tr in guard.transcripts.drain(..) {
                tr.zeroize();
            }
            for mut t in guard.turns.drain(..) {
                t.zeroize();
            }
        }
    }

    fn snapshot(&self, recent_limit: usize) -> SessionSnapshot {
        self.inner
            .lock()
            .map(|g| {
                let t_len = g.transcripts.len();
                let t_start = t_len.saturating_sub(recent_limit.max(20));
                let turn_len = g.turns.len();
                let turn_start = turn_len.saturating_sub(recent_limit);
                SessionSnapshot {
                    context: g.context.clone(),
                    transcript_count: t_len,
                    transcripts: g.transcripts[t_start..].to_vec(),
                    turn_count: turn_len,
                    recent_turns: g.turns[turn_start..].to_vec(),
                }
            })
            .unwrap_or_else(|_| SessionSnapshot {
                context: WorkspaceSessionContext::default(),
                transcript_count: 0,
                transcripts: Vec::new(),
                turn_count: 0,
                recent_turns: Vec::new(),
            })
    }

    fn export_markdown(&self) -> String {
        let Ok(guard) = self.inner.lock() else {
            return String::new();
        };
        let title = if guard.context.title.trim().is_empty() {
            "EchoGraph Session"
        } else {
            guard.context.title.as_str()
        };
        let mut md = format!("# {title}\n\n");
        if !guard.context.tags.is_empty() {
            md.push_str(&format!("**Tags:** {}\n\n", guard.context.tags.join(", ")));
        }
        md.push_str("## Transcript\n\n");
        if guard.transcripts.is_empty() {
            md.push_str("_No transcript entries recorded._\n\n");
        } else {
            for item in &guard.transcripts {
                md.push_str(&format!(
                    "- **[{} #{}]** {}\n",
                    item.channel, item.id, item.text
                ));
            }
            md.push('\n');
        }
        if !guard.turns.is_empty() {
            md.push_str("## Synthesis & Notes\n\n");
            for turn in &guard.turns {
                let heading = if turn.role == "assistant" {
                    "Summary"
                } else {
                    "Query"
                };
                md.push_str(&format!("### {heading}\n\n{}\n\n", turn.content));
            }
        }
        md
    }
}

/// Framework-agnostic RAG-grounded synthesis orchestrator.
/// Retrieves top-k local BM25 hits, injects recent transcript context, calls the configured
/// `LlmProvider` port, emits lifecycle events to `EventSink`, and records the turn in `SessionStorePort`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_rag_synthesis_turn(
    provider: &dyn LlmProvider,
    knowledge: &dyn KnowledgeIndexPort,
    store: &dyn SessionStorePort,
    sink: &dyn EventSink,
    generation_id: u64,
    generation_counter: Arc<AtomicU64>,
    prompt: &str,
    rag_top_k: usize,
    cancel_token: CancellationToken,
) -> Result<SynthesisOutput, String> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return Err("Synthesis prompt must not be empty.".to_string());
    }

    sink.pipeline_status("thinking");
    let rag_hits = knowledge.search(trimmed, rag_top_k);
    let recent_transcripts = store.recent_transcripts(12);
    let history = store.recent_turns(8);

    let system_instruction = "You are EchoGraph, a concise local-first technical meeting and personal knowledge assistant. \
        Ground responses strictly in the retrieved local knowledge snippets and session transcripts. \
        Cite source labels when referencing retrieved facts and acknowledge gaps honestly."
        .to_string();

    let output = provider
        .synthesize(
            SynthesisRequest {
                generation_id,
                generation_counter,
                prompt: trimmed.to_string(),
                system_instruction,
                rag_hits,
                recent_transcripts,
                history,
            },
            sink,
            cancel_token,
        )
        .await?;

    if !output.text.trim().is_empty() {
        store.push_turn(trimmed.to_string(), output.text.clone());
    }
    sink.pipeline_status("idle");
    Ok(output)
}
