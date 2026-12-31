use super::AppState;
use crate::ai::circuit_breaker::CircuitStateSnapshot;
use crate::audio::mic_guard::{current_mic_handle_status, MicHandleStatus};
use crate::audio::vad::VadConfig;
use crate::config::{save_config, AppConfig, PublicConfigView};
use crate::feature_stubs::{current_build_capabilities, BuildCapabilities};
use crate::perf::{collect_process_memory_snapshot, ProcessMemorySnapshot};
use crate::portable_paths::{get_portable_status, PortableStatus};
use crate::ports::KnowledgeIndexPort;
use serde::Serialize;
use tauri::{AppHandle, Emitter, State};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthDiagnostics {
    pub capabilities: BuildCapabilities,
    pub memory: ProcessMemorySnapshot,
    pub portable: PortableStatus,
    pub mic_status: MicHandleStatus,
    pub llm_circuit_state: CircuitStateSnapshot,
    pub rag_chunks: usize,
    pub ram_store_items: usize,
    pub ram_store_bytes: usize,
}

#[tauri::command]
pub fn get_config(state: State<'_, AppState>) -> Result<PublicConfigView, String> {
    let guard = state
        .config
        .lock()
        .map_err(|_| "Config lock poisoned".to_string())?;
    Ok(PublicConfigView::from(&*guard))
}

#[tauri::command]
pub fn update_config(
    app: AppHandle,
    state: State<'_, AppState>,
    mut next: AppConfig,
) -> Result<PublicConfigView, String> {
    let updated = {
        let mut guard = state
            .config
            .lock()
            .map_err(|_| "Config lock poisoned".to_string())?;
        // Preserve in-memory credentials when the frontend submits an updated sanitized config.
        if next.llm_api_key.is_empty() {
            next.llm_api_key = guard.llm_api_key.clone();
        }
        if next.stt_api_key.is_empty() {
            next.stt_api_key = guard.stt_api_key.clone();
        }
        if next.deepgram_api_key.is_empty() {
            next.deepgram_api_key = guard.deepgram_api_key.clone();
        }
        next.sanitize();
        *guard = next.clone();
        guard.clone()
    };

    state.audio.update_vad_config(VadConfig {
        rms_threshold: updated.vad_rms_threshold,
        silence_hangover_ms: updated.vad_silence_hangover_ms,
    });
    save_config(&app, &updated)?;
    let public = PublicConfigView::from(&updated);
    let _ = app.emit("config:updated", &public);
    Ok(public)
}

#[tauri::command]
pub fn get_health_diagnostics(
    app: AppHandle,
    state: State<'_, AppState>,
) -> HealthDiagnostics {
    let (ram_store_items, ram_store_bytes) = crate::ram_store::global_ram_store().stats();
    HealthDiagnostics {
        capabilities: current_build_capabilities(),
        memory: collect_process_memory_snapshot(),
        portable: get_portable_status(&app),
        mic_status: current_mic_handle_status(),
        llm_circuit_state: state.pipeline.llm_breaker.state_snapshot(),
        rag_chunks: state.pipeline.knowledge.chunk_count(),
        ram_store_items,
        ram_store_bytes,
    }
}

#[tauri::command]
pub fn export_diagnostic_logs(app: AppHandle) -> Result<String, String> {
    crate::logging::export_logs_to_app_data(&app)
}
