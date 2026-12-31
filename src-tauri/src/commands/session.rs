use super::AppState;
use crate::ports::{SessionSnapshot, SessionStorePort, TauriEventSink, WorkspaceSessionContext};
use tauri::{AppHandle, Emitter, State};

const DEFAULT_SNAPSHOT_LIMIT: usize = 24;

#[tauri::command]
pub fn get_session_snapshot(state: State<'_, AppState>) -> SessionSnapshot {
    state.pipeline.session_store.snapshot(DEFAULT_SNAPSHOT_LIMIT)
}

#[tauri::command]
pub fn configure_session(
    app: AppHandle,
    state: State<'_, AppState>,
    title: String,
    tags: Vec<String>,
    reference_doc_names: Vec<String>,
) -> Result<WorkspaceSessionContext, String> {
    let ctx = state
        .pipeline
        .session_store
        .configure_session(title, tags, reference_doc_names)?;
    let snapshot = state.pipeline.session_store.snapshot(DEFAULT_SNAPSHOT_LIMIT);
    let _ = app.emit("session:updated", &snapshot);
    Ok(ctx)
}

#[tauri::command]
pub fn export_session_markdown(state: State<'_, AppState>) -> String {
    state.pipeline.session_store.export_markdown()
}

#[tauri::command]
pub fn wipe_session(app: AppHandle, state: State<'_, AppState>) -> SessionSnapshot {
    let sink = TauriEventSink::new(app.clone());
    state.pipeline.wipe_session_and_zeroize(&sink);
    let snapshot = state.pipeline.session_store.snapshot(DEFAULT_SNAPSHOT_LIMIT);
    let _ = app.emit("session:updated", &snapshot);
    snapshot
}
