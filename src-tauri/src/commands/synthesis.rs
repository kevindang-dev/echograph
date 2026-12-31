use super::AppState;
use crate::ports::{SynthesisOutput, TauriEventSink};
use tauri::{AppHandle, State};

#[tauri::command]
pub async fn run_rag_synthesis(
    app: AppHandle,
    state: State<'_, AppState>,
    prompt: String,
) -> Result<SynthesisOutput, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Config lock poisoned".to_string())?
        .clone();
    state.pipeline.run_synthesis(&app, &cfg, &prompt).await
}

#[tauri::command]
pub fn cancel_synthesis(app: AppHandle, state: State<'_, AppState>) {
    let sink = TauriEventSink::new(app);
    state.pipeline.cancel_active(&sink);
}
