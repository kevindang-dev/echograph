pub mod config;
pub mod knowledge;
pub mod session;
pub mod synthesis;

use crate::ai::EchoPipeline;
use crate::audio::mic_guard::{current_mic_handle_status, MicHandleStatus};
use crate::audio::{list_output_devices, AudioDeviceInfo, AudioGraphHost, AudioUtterance};
use crate::config::AppConfig;
use crate::ports::{AudioCapturePort, AudioChannelMode, TranscriptChannel, TranscriptEntry};
use serde::Serialize;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, State};
use tokio::sync::mpsc;

#[cfg(feature = "raw-recorder")]
use crate::audio::RawAudioRecorder;

pub struct AppState {
    pub config: Arc<Mutex<AppConfig>>,
    pub audio: AudioGraphHost,
    pub utterance_tx: mpsc::UnboundedSender<AudioUtterance>,
    pub pipeline: Arc<EchoPipeline>,
    #[cfg(feature = "raw-recorder")]
    pub raw_recorder: Arc<RawAudioRecorder>,
    #[cfg(feature = "raw-recorder")]
    pub raw_auto_stop_tx: mpsc::UnboundedSender<()>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioRuntimeStatus {
    pub capturing: bool,
    pub active_device: String,
    pub channel_mode: AudioChannelMode,
    pub mic_status: MicHandleStatus,
    pub raw_recording: bool,
}

#[tauri::command]
pub fn list_audio_devices() -> Vec<AudioDeviceInfo> {
    list_output_devices()
}

#[tauri::command]
pub fn get_audio_status(state: State<'_, AppState>) -> AudioRuntimeStatus {
    #[cfg(feature = "raw-recorder")]
    let raw_recording = state.raw_recorder.is_recording();
    #[cfg(not(feature = "raw-recorder"))]
    let raw_recording = false;

    AudioRuntimeStatus {
        capturing: state.audio.is_running(),
        active_device: state.audio.active_device_name(),
        channel_mode: state.pipeline.dual_channel.channel_mode(),
        mic_status: current_mic_handle_status(),
        raw_recording,
    }
}

#[tauri::command]
pub fn start_audio_capture(
    app: AppHandle,
    state: State<'_, AppState>,
    device_name: Option<String>,
) -> Result<String, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Config lock poisoned".to_string())?
        .clone();
    let preferred = device_name
        .filter(|s| !s.trim().is_empty())
        .or_else(|| (!cfg.preferred_output_device.trim().is_empty()).then(|| cfg.preferred_output_device.clone()));

    #[cfg(feature = "streaming-stt")]
    if cfg.transcription_provider == crate::config::TranscriptionProviderKind::DeepgramWs
        && !cfg.deepgram_api_key.is_empty()
    {
        if let Ok(pcm_tx) = state.pipeline.start_deepgram_streaming(&app, &cfg) {
            state.audio.set_pcm_stream_sender(Some(pcm_tx));
        }
    }

    state
        .audio
        .start(app, preferred, state.utterance_tx.clone())
}

#[tauri::command]
pub fn stop_audio_capture(state: State<'_, AppState>) -> Result<(), String> {
    #[cfg(feature = "streaming-stt")]
    state.pipeline.stop_deepgram_streaming();
    state.audio.stop();
    Ok(())
}

#[tauri::command]
pub fn flush_audio_segment(state: State<'_, AppState>) -> Result<(), String> {
    state.audio.request_flush();
    Ok(())
}

#[tauri::command]
pub fn set_audio_channel_mode(
    state: State<'_, AppState>,
    mode: AudioChannelMode,
) -> Result<AudioChannelMode, String> {
    let applied = state.pipeline.dual_channel.set_channel_mode(mode)?;
    if let Ok(mut cfg) = state.config.lock() {
        cfg.enable_dual_channel_mic = applied.uses_mic();
    }
    Ok(applied)
}

#[tauri::command]
pub fn submit_manual_transcript(
    app: AppHandle,
    state: State<'_, AppState>,
    text: String,
    channel: Option<TranscriptChannel>,
) -> Result<TranscriptEntry, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Config lock poisoned".to_string())?
        .clone();
    let target_channel = channel.unwrap_or(TranscriptChannel::SystemLoopback);
    state
        .pipeline
        .record_and_index_transcript(&app, &cfg, target_channel, &text, "manual_input".to_string(), 0)
        .ok_or_else(|| "Transcript text must not be empty.".to_string())
}

#[tauri::command]
pub fn start_raw_wav_recording(
    app: AppHandle,
    state: State<'_, AppState>,
    include_mic: bool,
) -> Result<(), String> {
    #[cfg(feature = "raw-recorder")]
    {
        let preferred = state
            .config
            .lock()
            .ok()
            .map(|g| g.preferred_output_device.clone())
            .filter(|s| !s.trim().is_empty());
        state.raw_recorder.start(
            app,
            preferred,
            include_mic,
            state.raw_auto_stop_tx.clone(),
        )
    }
    #[cfg(not(feature = "raw-recorder"))]
    {
        let _ = (app, state, include_mic);
        Err("Raw WAV recorder is disabled in the lite build profile (compile with --features full).".to_string())
    }
}

#[tauri::command]
pub fn stop_raw_wav_recording(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<crate::ram_store::RamArtifactMetadata, String> {
    #[cfg(feature = "raw-recorder")]
    {
        let recorded = state.raw_recorder.stop_and_collect(&app)?;
        crate::audio::save_raw_audio_in_ram(&recorded)
    }
    #[cfg(not(feature = "raw-recorder"))]
    {
        let _ = (app, state);
        Err("Raw WAV recorder is disabled in the lite build profile (compile with --features full).".to_string())
    }
}
