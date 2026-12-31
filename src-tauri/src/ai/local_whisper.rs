//! Feature-gated (`local-whisper`) offline `whisper.cpp` HTTP server manager and `TranscriptionPort` adapter.
//! Runs local GGML speech-to-text completely offline without external cloud APIs.

use crate::ai::transcription::filter_stt_hallucinations;
use crate::ports::{BoxFuture, TranscriptionOutput, TranscriptionPort};
use crate::vocab_fixer::VocabCorrection;
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::AppHandle;
use tokio_util::sync::CancellationToken;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhisperModelId {
    BaseQ5_1,
    #[default]
    SmallQ5_1,
    Small,
    LargeV3TurboQ5_0,
}

impl WhisperModelId {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "base_q5_1" => Self::BaseQ5_1,
            "small" => Self::Small,
            "large_v3_turbo_q5_0" => Self::LargeV3TurboQ5_0,
            _ => Self::SmallQ5_1,
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::BaseQ5_1 => "ggml-base-q5_1.bin",
            Self::SmallQ5_1 => "ggml-small-q5_1.bin",
            Self::Small => "ggml-small.bin",
            Self::LargeV3TurboQ5_0 => "ggml-large-v3-turbo-q5_0.bin",
        }
    }

    pub fn approx_size_mb(self) -> u32 {
        match self {
            Self::BaseQ5_1 => 60,
            Self::SmallQ5_1 => 190,
            Self::Small => 488,
            Self::LargeV3TurboQ5_0 => 574,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalWhisperStatus {
    pub binary_installed: bool,
    pub model_installed: bool,
    pub binary_path: String,
    pub model_path: String,
    pub installed_models: Vec<String>,
}

pub fn whisper_bin_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = crate::portable_paths::resolve_data_dir(app)?.join("whisper-bin");
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create whisper-bin directory: {e}"))?;
    Ok(dir)
}

pub fn whisper_models_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = crate::portable_paths::resolve_data_dir(app)?.join("whisper-models");
    fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed to create whisper-models directory: {e}"))?;
    Ok(dir)
}

pub fn inspect_local_whisper_status(
    app: &AppHandle,
    selected: WhisperModelId,
) -> LocalWhisperStatus {
    let bin_dir = whisper_bin_dir(app).ok();
    let models_dir = whisper_models_dir(app).ok();
    let exe_name = if cfg!(target_os = "windows") {
        "whisper-server.exe"
    } else {
        "whisper-server"
    };
    let bin_path = bin_dir.map(|d| d.join(exe_name));
    let model_path = models_dir.as_ref().map(|d| d.join(selected.filename()));

    let binary_installed = bin_path.as_ref().is_some_and(|p| p.is_file());
    let model_installed = model_path.as_ref().is_some_and(|p| p.is_file());

    let mut installed_models = Vec::new();
    if let Some(dir) = models_dir {
        for cand in [
            WhisperModelId::BaseQ5_1,
            WhisperModelId::SmallQ5_1,
            WhisperModelId::Small,
            WhisperModelId::LargeV3TurboQ5_0,
        ] {
            if dir.join(cand.filename()).is_file() {
                installed_models.push(cand.filename().to_string());
            }
        }
    }

    LocalWhisperStatus {
        binary_installed,
        model_installed,
        binary_path: bin_path
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        model_path: model_path
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        installed_models,
    }
}

pub fn build_whisper_server_args(
    model_path: &Path,
    port: u16,
    threads: usize,
    disable_gpu: bool,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model_path.display().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-t".to_string(),
        threads.max(1).to_string(),
    ];
    if disable_gpu {
        args.push("-ng".to_string());
    }
    args
}

pub fn build_whisper_initial_prompt(
    glossary: &[String],
    corrections: &[VocabCorrection],
) -> String {
    let mut terms: Vec<String> = Vec::new();
    for term in glossary {
        let t = term.trim();
        if !t.is_empty() && !terms.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            terms.push(t.to_string());
        }
    }
    for pair in corrections {
        let t = pair.correct_term.trim();
        if !t.is_empty() && !terms.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            terms.push(t.to_string());
        }
    }
    if terms.is_empty() {
        String::new()
    } else {
        format!(
            "Technical glossary: {}.",
            terms.into_iter().take(32).collect::<Vec<_>>().join(", ")
        )
    }
}

struct RunningServer {
    port: u16,
    model_path: PathBuf,
    child: Child,
}

/// Manages a persistent local `whisper-server` child process on loopback `127.0.0.1`.
#[derive(Default)]
pub struct WhisperServerManager {
    running: Mutex<Option<RunningServer>>,
}

impl WhisperServerManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.running.lock() {
            if let Some(mut srv) = guard.take() {
                let _ = srv.child.kill();
                let _ = srv.child.wait();
            }
        }
    }

    pub async fn ensure_port(
        &self,
        server_exe: &Path,
        model_path: &Path,
        client: &reqwest::Client,
    ) -> Result<u16, String> {
        {
            let mut guard = self
                .running
                .lock()
                .map_err(|_| "Whisper server lock poisoned".to_string())?;
            if let Some(srv) = guard.as_mut() {
                if srv.model_path == model_path && srv.child.try_wait().ok().flatten().is_none() {
                    return Ok(srv.port);
                }
                let _ = srv.child.kill();
                let _ = srv.child.wait();
                *guard = None;
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Failed to reserve local port for whisper-server: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("Failed to inspect local port: {e}"))?
            .port();
        drop(listener);

        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 6))
            .unwrap_or(4);
        let args = build_whisper_server_args(model_path, port, threads, false);

        let mut cmd = Command::new(server_exe);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        cmd.creation_flags(crate::perf::CREATE_NO_WINDOW_BELOW_NORMAL);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start local whisper-server: {e}"))?;

        let probe_url = format!("http://127.0.0.1:{port}/");
        for _ in 0..80 {
            if let Ok(Some(exit_status)) = child.try_wait() {
                return Err(format!("whisper-server exited early ({exit_status})"));
            }
            if let Ok(Ok(_)) =
                tokio::time::timeout(Duration::from_millis(250), client.get(&probe_url).send())
                    .await
            {
                if let Ok(mut guard) = self.running.lock() {
                    *guard = Some(RunningServer {
                        port,
                        model_path: model_path.to_path_buf(),
                        child,
                    });
                }
                return Ok(port);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let _ = child.kill();
        let _ = child.wait();
        Err("Timed out waiting for local whisper-server readiness.".to_string())
    }
}

impl Drop for WhisperServerManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// `TranscriptionPort` adapter backed by a local `whisper.cpp` HTTP server.
pub struct LocalWhisperTranscriber {
    client: reqwest::Client,
    manager: Arc<WhisperServerManager>,
    server_exe: PathBuf,
    model_path: PathBuf,
    corrections: Vec<VocabCorrection>,
}

impl LocalWhisperTranscriber {
    pub fn new(
        client: reqwest::Client,
        manager: Arc<WhisperServerManager>,
        server_exe: PathBuf,
        model_path: PathBuf,
        corrections: Vec<VocabCorrection>,
    ) -> Self {
        Self {
            client,
            manager,
            server_exe,
            model_path,
            corrections,
        }
    }
}

impl TranscriptionPort for LocalWhisperTranscriber {
    fn provider_name(&self) -> &'static str {
        "local_whisper_cpp"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: Vec<u8>,
        glossary: &'a [String],
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<TranscriptionOutput, String>> {
        Box::pin(async move {
            let started = Instant::now();
            if !self.server_exe.is_file() || !self.model_path.is_file() {
                return Err(
                    "Local whisper-server binary or GGML model file is not installed in data directory."
                        .to_string(),
                );
            }
            let port = self
                .manager
                .ensure_port(&self.server_exe, &self.model_path, &self.client)
                .await?;
            let prompt = build_whisper_initial_prompt(glossary, &self.corrections);

            let file_part = Part::bytes(wav_bytes)
                .file_name("speech.wav")
                .mime_str("audio/wav")
                .map_err(|e| format!("Multipart MIME error: {e}"))?;
            let mut form = Form::new()
                .part("file", file_part)
                .text("response_format", "json")
                .text("temperature", "0.0")
                .text("language", "auto")
                .text("no_timestamps", "true")
                .text("suppress_nst", "true");
            if !prompt.is_empty() {
                form = form.text("prompt", prompt);
            }

            let url = format!("http://127.0.0.1:{port}/inference");
            let send_fut = self.client.post(&url).multipart(form).send();
            let resp = tokio::select! {
                _ = cancel_token.cancelled() => return Ok(TranscriptionOutput {
                    text: String::new(),
                    provider: self.provider_name().to_string(),
                    latency_ms: started.elapsed().as_millis() as u64,
                }),
                res = tokio::time::timeout(Duration::from_secs(25), send_fut) => {
                    res.map_err(|_| "Local whisper-server inference timed out".to_string())?
                        .map_err(|e| format!("Local whisper-server HTTP error: {e}"))?
                }
            };

            if !resp.status().is_success() {
                return Err(format!("Local whisper-server HTTP {}", resp.status().as_u16()));
            }
            let body: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| format!("Invalid local whisper-server JSON: {e}"))?;
            let text = filter_stt_hallucinations(body["text"].as_str().unwrap_or(""));
            Ok(TranscriptionOutput {
                text,
                provider: self.provider_name().to_string(),
                latency_ms: started.elapsed().as_millis() as u64,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_whisper_server_cli_args_and_initial_prompt() {
        let args = build_whisper_server_args(Path::new("models/ggml-small-q5_1.bin"), 9091, 4, true);
        assert!(args.contains(&"--host".to_string()));
        assert!(args.contains(&"127.0.0.1".to_string()));
        assert!(args.contains(&"9091".to_string()));
        assert!(args.contains(&"-ng".to_string()));

        let prompt = build_whisper_initial_prompt(
            &["Rust".to_string(), "WASAPI".to_string()],
            &[VocabCorrection {
                spoken_hint: "rust".to_string(),
                correct_term: "Rust".to_string(),
            }],
        );
        assert_eq!(prompt, "Technical glossary: Rust, WASAPI.");
    }
}
