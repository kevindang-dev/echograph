//! Transcription adapters implementing `TranscriptionPort`:
//! - `DeterministicMockTranscriber`: 100% offline default for local dev, demos, and CI.
//! - `HttpSttTranscriber`: opt-in OpenAI-compatible or Gemini REST transcription via env vars/config.
//! - Feature-gated `streaming-stt`: Deepgram WebSocket streaming helper and URL builder.

use crate::config::{AppConfig, TranscriptionProviderKind};
use crate::ports::{BoxFuture, TranscriptionOutput, TranscriptionPort};
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use reqwest::multipart;
use serde::Serialize;
use serde_json::json;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

const STT_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InterimTranscriptEvent {
    pub text: String,
    pub is_final: bool,
    pub provider: String,
}

/// Remove known silence/noise hallucination artifacts emitted by Whisper/cloud STT models.
pub fn filter_stt_hallucinations(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_lowercase();
    const ARTIFACTS: &[&str] = &[
        "empty",
        "empty.",
        "thank you.",
        "thank you",
        "thanks for watching.",
        "thanks for watching!",
        "you",
        "uh",
        "uh.",
        "um",
        "um.",
        "hmm",
        "hmm.",
        "mhm",
        "[blank_audio]",
        "[inaudible]",
        "(inaudible)",
        "[silence]",
        "(silence)",
        "silence",
        "[music]",
        "(music)",
        "[noise]",
        "(noise)",
        "(applause)",
        "(laughter)",
        "00:00",
        "...",
    ];
    if ARTIFACTS.contains(&lower.as_str()) {
        return String::new();
    }
    trimmed.to_string()
}

/// Deterministic offline `TranscriptionPort` adapter requiring zero API keys or network access.
/// Inspects incoming WAV headers/PCM16 payload to report deterministic clip metrics or returns a
/// fixed seeded transcript in tests.
#[derive(Debug, Clone, Default)]
pub struct DeterministicMockTranscriber {
    seeded_response: Option<String>,
}

impl DeterministicMockTranscriber {
    pub fn new() -> Self {
        Self {
            seeded_response: None,
        }
    }

    pub fn with_fixed_text(text: impl Into<String>) -> Self {
        Self {
            seeded_response: Some(text.into()),
        }
    }
}

fn summarize_wav_metrics(wav_bytes: &[u8]) -> (u32, f32, f32) {
    if wav_bytes.len() <= 44 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return (16_000, 0.0, 0.0);
    }
    let sample_rate = u32::from_le_bytes(wav_bytes[24..28].try_into().unwrap_or([0; 4])).max(1);
    let pcm = &wav_bytes[44..];
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return (sample_rate, 0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    for pair in pcm.as_chunks::<2>().0 {
        let s = i16::from_le_bytes([pair[0], pair[1]]) as f64 / 32_767.0;
        sum_sq += s * s;
    }
    let rms = (sum_sq / sample_count as f64).sqrt() as f32;
    let duration_sec = sample_count as f32 / sample_rate as f32;
    (sample_rate, duration_sec, rms)
}

impl TranscriptionPort for DeterministicMockTranscriber {
    fn provider_name(&self) -> &'static str {
        "deterministic_mock_stt"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: Vec<u8>,
        glossary: &'a [String],
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<TranscriptionOutput, String>> {
        Box::pin(async move {
            if cancel_token.is_cancelled() {
                return Ok(TranscriptionOutput {
                    text: String::new(),
                    provider: self.provider_name().to_string(),
                    latency_ms: 0,
                });
            }
            if let Some(ref fixed) = self.seeded_response {
                return Ok(TranscriptionOutput {
                    text: filter_stt_hallucinations(fixed),
                    provider: self.provider_name().to_string(),
                    latency_ms: 1,
                });
            }
            let (sr, dur_sec, rms) = summarize_wav_metrics(&wav_bytes);
            let glossary_hint = if glossary.is_empty() {
                String::new()
            } else {
                format!(
                    " | glossary: {}",
                    glossary.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
                )
            };
            Ok(TranscriptionOutput {
                text: format!(
                    "[Offline Mock Transcript] Captured {:.2}s speech segment ({} Hz, RMS {:.4}){}",
                    dur_sec, sr, rms, glossary_hint
                ),
                provider: self.provider_name().to_string(),
                latency_ms: 1,
            })
        })
    }
}

/// Opt-in standard HTTP REST transcription adapter (OpenAI-compatible `/v1/audio/transcriptions`
/// or Gemini REST `:generateContent`). Disabled cleanly unless explicitly configured.
#[derive(Clone)]
pub struct HttpSttTranscriber {
    client: reqwest::Client,
    config: AppConfig,
}

impl HttpSttTranscriber {
    pub fn new(client: reqwest::Client, config: AppConfig) -> Self {
        Self { client, config }
    }

    pub fn is_configured(&self) -> bool {
        match self.config.transcription_provider {
            TranscriptionProviderKind::OpenAiCompatible => {
                !self.config.stt_api_key.is_empty()
                    || self.config.stt_base_url.starts_with("http://127.0.0.1")
                    || self.config.stt_base_url.starts_with("http://localhost")
            }
            TranscriptionProviderKind::GeminiRest => !self.config.stt_api_key.is_empty(),
            _ => false,
        }
    }
}

pub fn build_gemini_stt_payload(model: &str, audio_b64: &str, glossary: &[String]) -> serde_json::Value {
    let mut gen_cfg = serde_json::Map::new();
    gen_cfg.insert("maxOutputTokens".to_string(), json!(384));
    let m = model.trim().to_ascii_lowercase();
    if m.starts_with("gemini-2.5-") {
        gen_cfg.insert("thinkingConfig".to_string(), json!({ "thinkingBudget": 0 }));
    }

    let prompt_text = if glossary.is_empty() {
        "Transcribe the spoken audio verbatim as plain text without labels. If silence or noise only, output: EMPTY".to_string()
    } else {
        format!(
            "Transcribe the spoken audio verbatim as plain text without labels. If silence or noise only, output: EMPTY. Prefer spelling: {}",
            glossary.iter().take(24).cloned().collect::<Vec<_>>().join(", ")
        )
    };

    json!({
        "contents": [{
            "role": "user",
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "audio/wav",
                        "data": audio_b64
                    }
                },
                {
                    "text": prompt_text
                }
            ]
        }],
        "generationConfig": serde_json::Value::Object(gen_cfg),
    })
}

impl TranscriptionPort for HttpSttTranscriber {
    fn provider_name(&self) -> &'static str {
        match self.config.transcription_provider {
            TranscriptionProviderKind::GeminiRest => "gemini_rest_stt",
            _ => "openai_compatible_stt",
        }
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: Vec<u8>,
        glossary: &'a [String],
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<TranscriptionOutput, String>> {
        Box::pin(async move {
            let started = Instant::now();
            if !self.is_configured() {
                return Err(
                    "HTTP STT provider is not configured (set ECHOGRAPH_STT_API_KEY or switch to Mock/Local Whisper)."
                        .to_string(),
                );
            }

            match self.config.transcription_provider {
                TranscriptionProviderKind::GeminiRest => {
                    let model = if self.config.stt_model.trim().is_empty() {
                        "gemini-2.5-flash-lite"
                    } else {
                        self.config.stt_model.trim()
                    };
                    let url = format!(
                        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    );
                    let b64 = BASE64_STANDARD.encode(&wav_bytes);
                    let payload = build_gemini_stt_payload(model, &b64, glossary);
                    let send_fut = self
                        .client
                        .post(&url)
                        .header("x-goog-api-key", self.config.stt_api_key.as_str())
                        .json(&payload)
                        .send();

                    let resp = tokio::select! {
                        _ = cancel_token.cancelled() => return Ok(TranscriptionOutput {
                            text: String::new(),
                            provider: self.provider_name().to_string(),
                            latency_ms: started.elapsed().as_millis() as u64,
                        }),
                        res = tokio::time::timeout(STT_REQUEST_TIMEOUT, send_fut) => {
                            res.map_err(|_| format!("Gemini STT request timed out after {}s", STT_REQUEST_TIMEOUT.as_secs()))?
                                .map_err(|e| format!("Gemini STT network error: {e}"))?
                        }
                    };

                    if !resp.status().is_success() {
                        let code = resp.status().as_u16();
                        let body = resp.text().await.unwrap_or_default();
                        return Err(format!("Gemini STT HTTP {code}: {}", body.trim()));
                    }

                    let parsed: serde_json::Value = resp
                        .json()
                        .await
                        .map_err(|e| format!("Invalid Gemini STT JSON response: {e}"))?;
                    let mut text = String::new();
                    if let Some(parts) = parsed["candidates"][0]["content"]["parts"].as_array() {
                        for part in parts {
                            if part["thought"].as_bool() == Some(true) {
                                continue;
                            }
                            if let Some(t) = part["text"].as_str() {
                                text.push_str(t);
                            }
                        }
                    }
                    Ok(TranscriptionOutput {
                        text: filter_stt_hallucinations(&text),
                        provider: format!("gemini:{model}"),
                        latency_ms: started.elapsed().as_millis() as u64,
                    })
                }
                _ => {
                    let endpoint = if self.config.stt_base_url.trim().is_empty() {
                        "https://api.openai.com/v1/audio/transcriptions".to_string()
                    } else {
                        self.config.stt_base_url.trim().to_string()
                    };
                    let file_part = multipart::Part::bytes(wav_bytes)
                        .file_name("segment.wav")
                        .mime_str("audio/wav")
                        .map_err(|e| format!("Failed to encode WAV multipart payload: {e}"))?;
                    let mut form = multipart::Form::new()
                        .part("file", file_part)
                        .text("model", self.config.stt_model.clone())
                        .text("response_format", "json");
                    if !glossary.is_empty() {
                        form = form.text(
                            "prompt",
                            glossary.iter().take(24).cloned().collect::<Vec<_>>().join(", "),
                        );
                    }

                    let mut req = self.client.post(&endpoint).multipart(form);
                    if !self.config.stt_api_key.is_empty() {
                        req = req.bearer_auth(self.config.stt_api_key.as_str());
                    }

                    let resp = tokio::select! {
                        _ = cancel_token.cancelled() => return Ok(TranscriptionOutput {
                            text: String::new(),
                            provider: self.provider_name().to_string(),
                            latency_ms: started.elapsed().as_millis() as u64,
                        }),
                        res = tokio::time::timeout(STT_REQUEST_TIMEOUT, req.send()) => {
                            res.map_err(|_| format!("HTTP STT request timed out after {}s", STT_REQUEST_TIMEOUT.as_secs()))?
                                .map_err(|e| format!("HTTP STT network error: {e}"))?
                        }
                    };

                    if !resp.status().is_success() {
                        let code = resp.status().as_u16();
                        let body = resp.text().await.unwrap_or_default();
                        return Err(format!("HTTP STT error {code}: {}", body.trim()));
                    }

                    let parsed: serde_json::Value = resp
                        .json()
                        .await
                        .map_err(|e| format!("Invalid HTTP STT JSON response: {e}"))?;
                    let raw = parsed["text"].as_str().unwrap_or("");
                    Ok(TranscriptionOutput {
                        text: filter_stt_hallucinations(raw),
                        provider: format!("http_stt:{}", self.config.stt_model),
                        latency_ms: started.elapsed().as_millis() as u64,
                    })
                }
            }
        })
    }
}

#[cfg(feature = "streaming-stt")]
pub mod deepgram_ws {
    use super::{filter_stt_hallucinations, InterimTranscriptEvent};
    use crate::config::SecretString;
    use futures_util::{SinkExt, StreamExt};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tauri::{AppHandle, Emitter};
    use tokio::sync::mpsc;
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::HeaderValue;
    use tokio_tungstenite::tungstenite::Message;
    use tokio_util::sync::CancellationToken;

    #[derive(Debug, Clone)]
    pub struct StreamingFinalUtterance {
        pub text: String,
        pub vad_end_at: Instant,
        pub stt_ms: u64,
        pub provider: String,
    }

    #[derive(Debug, Default)]
    pub struct ManualDeepgramBuffer {
        pub committed: Vec<String>,
        pub interim: String,
    }

    impl ManualDeepgramBuffer {
        pub fn clear(&mut self) {
            self.committed.clear();
            self.interim.clear();
        }

        pub fn combined_text(&self) -> String {
            let mut parts = self.committed.clone();
            let trimmed_interim = self.interim.trim();
            if !trimmed_interim.is_empty() {
                parts.push(trimmed_interim.to_string());
            }
            filter_stt_hallucinations(&parts.join(" "))
        }
    }

    fn percent_encode_query_param(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        for byte in raw.as_bytes() {
            match *byte {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    out.push(*byte as char);
                }
                _ => {
                    out.push('%');
                    out.push_str(&format!("{:02X}", byte));
                }
            }
        }
        out
    }

    pub fn build_deepgram_ws_url_with_glossary(model: &str, glossary: &[String]) -> String {
        let clean_model = match model.trim() {
            "nova-2" | "nova-3" => model.trim(),
            _ => "nova-3",
        };
        let mut url = format!(
            "wss://api.deepgram.com/v1/listen?model={clean_model}&language=en&encoding=linear16&sample_rate=16000&channels=1&interim_results=true&endpointing=300&utterance_end_ms=700&smart_format=true"
        );
        let param_name = if clean_model == "nova-3" {
            "keyterm"
        } else {
            "keywords"
        };
        for term in glossary.iter().take(24) {
            let trimmed = term.trim();
            if trimmed.is_empty() {
                continue;
            }
            let encoded = percent_encode_query_param(trimmed);
            if clean_model == "nova-3" {
                url.push_str(&format!("&{param_name}={encoded}"));
            } else {
                url.push_str(&format!("&{param_name}={encoded}:2"));
            }
        }
        url
    }

    /// Spawn a persistent Deepgram WebSocket streaming STT task consuming 16 kHz PCM16 frames.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_deepgram_stream(
        app: AppHandle,
        api_key: SecretString,
        model: String,
        glossary: Vec<String>,
        mut pcm_rx: mpsc::UnboundedReceiver<Vec<u8>>,
        final_tx: mpsc::UnboundedSender<StreamingFinalUtterance>,
        manual_buffer: Option<Arc<Mutex<ManualDeepgramBuffer>>>,
        cancel_token: CancellationToken,
    ) {
        tauri::async_runtime::spawn(async move {
            let last_audio_at: Arc<Mutex<Instant>> = Arc::new(Mutex::new(Instant::now()));

            while !cancel_token.is_cancelled() {
                let url = build_deepgram_ws_url_with_glossary(&model, &glossary);
                let mut req = match url.into_client_request() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = app.emit("audio:error", format!("Deepgram URL error: {e}"));
                        break;
                    }
                };
                let auth_val = match HeaderValue::from_str(&format!("Token {}", api_key.trim())) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = app.emit("audio:error", format!("Deepgram auth header error: {e}"));
                        break;
                    }
                };
                req.headers_mut().insert("Authorization", auth_val);

                let ws_stream = match tokio::select! {
                    _ = cancel_token.cancelled() => return,
                    res = connect_async(req) => res,
                } {
                    Ok((stream, _)) => stream,
                    Err(e) => {
                        crate::logging::log_warn(
                            "stt",
                            &format!("Deepgram WebSocket reconnect scheduled: {e}"),
                        );
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        continue;
                    }
                };

                let (mut ws_write, mut ws_read) = ws_stream.split();
                let mut keepalive = tokio::time::interval(Duration::from_secs(5));
                let mut pending_final_parts: Vec<String> = Vec::new();

                loop {
                    tokio::select! {
                        _ = cancel_token.cancelled() => {
                            let _ = ws_write.close().await;
                            return;
                        }
                        _ = keepalive.tick() => {
                            if ws_write
                                .send(Message::Text(r#"{"type":"KeepAlive"}"#.into()))
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                        maybe_pcm = pcm_rx.recv() => {
                            match maybe_pcm {
                                Some(bytes) if !bytes.is_empty() => {
                                    if let Ok(mut g) = last_audio_at.lock() {
                                        *g = Instant::now();
                                    }
                                    if ws_write.send(Message::Binary(bytes.into())).await.is_err() {
                                        break;
                                    }
                                }
                                Some(_) => {}
                                None => {
                                    let _ = ws_write.close().await;
                                    return;
                                }
                            }
                        }
                        maybe_msg = ws_read.next() => {
                            let Some(Ok(msg)) = maybe_msg else {
                                break;
                            };
                            let Message::Text(raw_txt) = msg else {
                                continue;
                            };
                            let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_txt) else {
                                continue;
                            };
                            let transcript = val["channel"]["alternatives"][0]["transcript"]
                                .as_str()
                                .unwrap_or("")
                                .trim();
                            let is_final = val["is_final"].as_bool().unwrap_or(false);
                            let speech_final = val["speech_final"].as_bool().unwrap_or(false);
                            if !transcript.is_empty() {
                                let _ = app.emit(
                                    "stt:interim",
                                    InterimTranscriptEvent {
                                        text: transcript.to_string(),
                                        is_final,
                                        provider: format!("deepgram:{model}"),
                                    },
                                );
                                if let Some(ref mb) = manual_buffer {
                                    if let Ok(mut g) = mb.lock() {
                                        if is_final {
                                            g.committed.push(transcript.to_string());
                                            g.interim.clear();
                                        } else {
                                            g.interim = transcript.to_string();
                                        }
                                    }
                                } else if is_final {
                                    pending_final_parts.push(transcript.to_string());
                                }
                            }
                            if speech_final && manual_buffer.is_none() && !pending_final_parts.is_empty() {
                                let combined = filter_stt_hallucinations(&pending_final_parts.join(" "));
                                pending_final_parts.clear();
                                if !combined.is_empty() {
                                    let stt_ms = last_audio_at
                                        .lock()
                                        .map(|t| t.elapsed().as_millis() as u64)
                                        .unwrap_or(0);
                                    let _ = final_tx.send(StreamingFinalUtterance {
                                        text: combined,
                                        vad_end_at: Instant::now(),
                                        stt_ms,
                                        provider: format!("deepgram:{model}"),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::encode_wav_16khz_mono;

    #[test]
    fn filters_silence_hallucination_artifacts() {
        assert_eq!(filter_stt_hallucinations("EMPTY"), "");
        assert_eq!(filter_stt_hallucinations("00:00"), "");
        assert_eq!(filter_stt_hallucinations("Thank you."), "");
        assert_eq!(filter_stt_hallucinations("  [BLANK_AUDIO]  "), "");
        assert_eq!(filter_stt_hallucinations("[inaudible]"), "");
        assert_eq!(
            filter_stt_hallucinations("Let us review the PostgreSQL partitioning benchmarks."),
            "Let us review the PostgreSQL partitioning benchmarks."
        );
    }

    #[tokio::test]
    async fn deterministic_mock_transcriber_runs_offline_and_reports_wav_metrics() {
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.2 * ((i as f32) * 0.1).sin())
            .collect();
        let wav = encode_wav_16khz_mono(&samples);

        let mock = DeterministicMockTranscriber::new();
        let out = mock
            .transcribe_wav(wav, &["WASAPI".to_string()], CancellationToken::new())
            .await
            .expect("mock transcriber must succeed offline");
        assert!(out.text.contains("1.00s"));
        assert!(out.text.contains("16000 Hz"));
        assert!(out.text.contains("WASAPI"));
    }

    #[cfg(feature = "streaming-stt")]
    #[test]
    fn builds_deepgram_streaming_url_with_glossary_params() {
        let n3 = deepgram_ws::build_deepgram_ws_url_with_glossary(
            "nova-3",
            &["Spring Boot".to_string(), "PostgreSQL".to_string()],
        );
        assert!(n3.starts_with("wss://api.deepgram.com/v1/listen?"));
        assert!(n3.contains("encoding=linear16"));
        assert!(n3.contains("&keyterm=Spring%20Boot"));
        assert!(n3.contains("&keyterm=PostgreSQL"));

        let n2 = deepgram_ws::build_deepgram_ws_url_with_glossary(
            "nova-2",
            &["Redis".to_string()],
        );
        assert!(n2.contains("&keywords=Redis:2"));
    }
}
