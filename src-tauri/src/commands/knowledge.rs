use super::AppState;
use crate::ports::{KnowledgeDocKind, KnowledgeHit, KnowledgeIndexPort};
use serde::Serialize;
use tauri::{AppHandle, State};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeSourceSummary {
    pub source: String,
    pub kind: KnowledgeDocKind,
    pub chunks: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeStats {
    pub total_chunks: usize,
    pub sources: Vec<KnowledgeSourceSummary>,
}

#[tauri::command]
pub fn get_knowledge_stats(state: State<'_, AppState>) -> KnowledgeStats {
    let sources = state
        .pipeline
        .knowledge
        .list_sources()
        .into_iter()
        .map(|(source, kind, chunks)| KnowledgeSourceSummary {
            source,
            kind,
            chunks,
        })
        .collect();
    KnowledgeStats {
        total_chunks: state.pipeline.knowledge.chunk_count(),
        sources,
    }
}

#[tauri::command]
pub fn search_knowledge_index(
    state: State<'_, AppState>,
    query: String,
    top_k: Option<usize>,
) -> Vec<KnowledgeHit> {
    let limit = top_k
        .unwrap_or_else(|| {
            state
                .config
                .lock()
                .map(|g| g.rag_top_k)
                .unwrap_or(4)
        })
        .clamp(1, 20);
    state.pipeline.knowledge.search(&query, limit)
}

#[tauri::command]
pub fn add_knowledge_note(
    state: State<'_, AppState>,
    title: String,
    content: String,
    kind: Option<KnowledgeDocKind>,
) -> Result<KnowledgeStats, String> {
    let clean_title = title.trim();
    let clean_content = content.trim();
    if clean_title.is_empty() || clean_content.is_empty() {
        return Err("Both note title and content are required.".to_string());
    }
    state.pipeline.add_in_memory_note(
        clean_title.to_string(),
        clean_content.to_string(),
        kind.unwrap_or(KnowledgeDocKind::Note),
    );
    Ok(get_knowledge_stats(state))
}

#[tauri::command]
pub fn rebuild_knowledge_index(app: AppHandle, state: State<'_, AppState>) -> KnowledgeStats {
    state.pipeline.rebuild_knowledge_index(&app);
    get_knowledge_stats(state)
}
