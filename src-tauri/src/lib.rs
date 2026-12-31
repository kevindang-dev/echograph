pub mod ai;
pub mod audio;
mod commands;
pub mod config;
pub mod core;
pub mod feature_stubs;
pub mod knowledge;
pub mod logging;
pub mod perf;
pub mod portable_paths;
pub mod ports;
pub mod ram_store;
pub mod vocab_fixer;

pub use commands::AppState;

use ai::EchoPipeline;
use audio::vad::VadConfig;
use audio::{AudioGraphHost, AudioUtterance};
use config::load_config;
use std::sync::{Arc, Mutex};
use tauri::Manager;
use tokio::sync::mpsc;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let handle = app.handle().clone();
            let initial_cfg = load_config(&handle);
            logging::init_logging(&handle, false);

            let vad_cfg = VadConfig {
                rms_threshold: initial_cfg.vad_rms_threshold,
                silence_hangover_ms: initial_cfg.vad_silence_hangover_ms,
            };

            let config_arc = Arc::new(Mutex::new(initial_cfg.clone()));
            let pipeline = Arc::new(EchoPipeline::new());
            if initial_cfg.enable_local_rag {
                pipeline.rebuild_knowledge_index(&handle);
            }

            let (utterance_tx, utterance_rx) = mpsc::unbounded_channel::<AudioUtterance>();
            Arc::clone(&pipeline).spawn_audio_worker(
                handle.clone(),
                Arc::clone(&config_arc),
                utterance_rx,
            );

            #[cfg(feature = "raw-recorder")]
            let (raw_auto_stop_tx, mut raw_auto_stop_rx) = mpsc::unbounded_channel::<()>();
            #[cfg(feature = "raw-recorder")]
            let raw_recorder = Arc::new(audio::RawAudioRecorder::new());
            #[cfg(feature = "raw-recorder")]
            {
                let h_raw = handle.clone();
                let rec_clone = Arc::clone(&raw_recorder);
                tauri::async_runtime::spawn(async move {
                    while raw_auto_stop_rx.recv().await.is_some() {
                        if let Ok(rec) = rec_clone.stop_and_collect(&h_raw) {
                            let _ = audio::save_raw_audio_in_ram(&rec);
                        }
                    }
                });
            }

            app.manage(AppState {
                config: config_arc,
                audio: AudioGraphHost::new(vad_cfg),
                utterance_tx,
                pipeline,
                #[cfg(feature = "raw-recorder")]
                raw_recorder,
                #[cfg(feature = "raw-recorder")]
                raw_auto_stop_tx,
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            feature_stubs::get_build_capabilities,
            commands::list_audio_devices,
            commands::get_audio_status,
            commands::start_audio_capture,
            commands::stop_audio_capture,
            commands::flush_audio_segment,
            commands::set_audio_channel_mode,
            commands::submit_manual_transcript,
            commands::start_raw_wav_recording,
            commands::stop_raw_wav_recording,
            commands::knowledge::get_knowledge_stats,
            commands::knowledge::search_knowledge_index,
            commands::knowledge::add_knowledge_note,
            commands::knowledge::rebuild_knowledge_index,
            commands::synthesis::run_rag_synthesis,
            commands::synthesis::cancel_synthesis,
            commands::session::get_session_snapshot,
            commands::session::configure_session,
            commands::session::export_session_markdown,
            commands::session::wipe_session,
            commands::config::get_config,
            commands::config::update_config,
            commands::config::get_health_diagnostics,
            commands::config::export_diagnostic_logs,
        ])
        .run(tauri::generate_context!())
        .expect("error while running EchoGraph");
}
