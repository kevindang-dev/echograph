//! UTF-8-safe Server-Sent Events (SSE) parser supporting standard OpenAI-compatible
//! and Gemini REST streaming responses.

use crate::ports::EventSink;
use futures_util::StreamExt;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StreamFormat {
    OpenAiSse,
    GeminiSse,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SseFrame {
    Delta(String),
    MaxTokens,
    Error { code: u16, message: String },
    Blocked(String),
}

#[derive(Debug)]
pub enum StreamAttemptError {
    BeforeTokens { code: u16, message: String },
    MidStream { message: String },
    Cancelled,
}

pub fn parse_sse_frame(data: &str, model: &str, format: StreamFormat) -> Option<SseFrame> {
    let parsed: serde_json::Value = serde_json::from_str(data).ok()?;

    if let Some(err_obj) = parsed.get("error") {
        let code = err_obj["code"].as_u64().unwrap_or(503) as u16;
        let msg = err_obj["message"]
            .as_str()
            .unwrap_or("Upstream streaming error")
            .to_string();
        return Some(SseFrame::Error {
            code,
            message: format!("Model '{model}' error ({code}): {msg}"),
        });
    }

    match format {
        StreamFormat::OpenAiSse => {
            if let Some(delta) = parsed["choices"][0]["delta"]["content"].as_str() {
                if !delta.is_empty() {
                    return Some(SseFrame::Delta(delta.to_string()));
                }
            }
            if parsed["choices"][0]["finish_reason"].as_str() == Some("length") {
                return Some(SseFrame::MaxTokens);
            }
        }
        StreamFormat::GeminiSse => {
            if let Some(parts) = parsed["candidates"][0]["content"]["parts"].as_array() {
                let mut out = String::new();
                for part in parts {
                    if part["thought"].as_bool() == Some(true) {
                        continue;
                    }
                    if let Some(t) = part["text"].as_str() {
                        out.push_str(t);
                    }
                }
                if !out.is_empty() {
                    return Some(SseFrame::Delta(out));
                }
            }

            if let Some(reason) = parsed["candidates"][0]["finishReason"].as_str() {
                if matches!(reason, "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT") {
                    return Some(SseFrame::Blocked(format!(
                        "Model '{model}' stopped generation due to safety filter ({reason})."
                    )));
                }
                if reason == "MAX_TOKENS" {
                    return Some(SseFrame::MaxTokens);
                }
            }
        }
    }

    None
}

/// Extract buffered `\n`-terminated SSE lines while keeping any incomplete trailing line
/// intact so multi-byte UTF-8 sequences split across TCP chunks never corrupt.
pub fn drain_complete_lines(raw_buf: &mut Vec<u8>) -> Vec<Vec<u8>> {
    let mut lines = Vec::new();
    while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
        lines.push(raw_buf.drain(..=pos).collect());
    }
    lines
}

pub fn drain_remaining_eof_line(raw_buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    if raw_buf.is_empty() {
        return None;
    }
    Some(std::mem::take(raw_buf))
}

#[allow(clippy::too_many_arguments)]
fn handle_sse_line_bytes(
    line_bytes: &[u8],
    model: &str,
    format: StreamFormat,
    generation_id: u64,
    active_generation_id: &Arc<AtomicU64>,
    cancel_token: &CancellationToken,
    sink: &dyn EventSink,
    full_text: &mut String,
    max_tokens_notified: &mut bool,
) -> Result<(), StreamAttemptError> {
    let line = String::from_utf8_lossy(line_bytes).trim().to_string();
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }
    match parse_sse_frame(data, model, format) {
        Some(SseFrame::Delta(token)) => {
            if !token.is_empty() {
                if cancel_token.is_cancelled()
                    || active_generation_id.load(Ordering::SeqCst) != generation_id
                {
                    return Err(StreamAttemptError::Cancelled);
                }
                full_text.push_str(&token);
                sink.emit_json(
                    "llm:delta",
                    json!({
                        "generationId": generation_id,
                        "token": token
                    }),
                );
            }
        }
        Some(SseFrame::MaxTokens) => {
            if !*max_tokens_notified {
                *max_tokens_notified = true;
                sink.notice(&format!(
                    "Model '{model}' reached output token limit; partial output preserved."
                ));
            }
        }
        Some(SseFrame::Error { code, message }) => {
            if full_text.is_empty() {
                return Err(StreamAttemptError::BeforeTokens { code, message });
            }
            return Err(StreamAttemptError::MidStream { message });
        }
        Some(SseFrame::Blocked(message)) => {
            if full_text.is_empty() {
                return Err(StreamAttemptError::BeforeTokens { code: 400, message });
            }
            return Err(StreamAttemptError::MidStream { message });
        }
        None => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn consume_sse_stream(
    resp: reqwest::Response,
    model: &str,
    format: StreamFormat,
    generation_id: u64,
    active_generation_id: &Arc<AtomicU64>,
    cancel_token: &CancellationToken,
    sink: &dyn EventSink,
    started: Instant,
    chunk_timeout: Duration,
) -> Result<String, StreamAttemptError> {
    let mut byte_stream = resp.bytes_stream();
    let mut raw_buf: Vec<u8> = Vec::with_capacity(2048);
    let mut full_text = String::new();
    let mut max_tokens_notified = false;

    loop {
        let next_chunk = tokio::select! {
            _ = cancel_token.cancelled() => return Err(StreamAttemptError::Cancelled),
            res = tokio::time::timeout(chunk_timeout, byte_stream.next()) => {
                match res {
                    Ok(item) => item,
                    Err(_) => {
                        let msg = format!("Stream stalled after {}s on model '{model}'.", chunk_timeout.as_secs());
                        if full_text.is_empty() {
                            return Err(StreamAttemptError::BeforeTokens { code: 504, message: msg });
                        }
                        return Err(StreamAttemptError::MidStream { message: msg });
                    }
                }
            }
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.map_err(|e| {
            let msg = format!("Stream read error on '{model}': {e}");
            if full_text.is_empty() {
                StreamAttemptError::BeforeTokens { code: 0, message: msg }
            } else {
                StreamAttemptError::MidStream { message: msg }
            }
        })?;

        raw_buf.extend_from_slice(&chunk);
        for line_bytes in drain_complete_lines(&mut raw_buf) {
            handle_sse_line_bytes(
                &line_bytes,
                model,
                format,
                generation_id,
                active_generation_id,
                cancel_token,
                sink,
                &mut full_text,
                &mut max_tokens_notified,
            )?;
        }
    }

    if let Some(last_line) = drain_remaining_eof_line(&mut raw_buf) {
        handle_sse_line_bytes(
            &last_line,
            model,
            format,
            generation_id,
            active_generation_id,
            cancel_token,
            sink,
            &mut full_text,
            &mut max_tokens_notified,
        )?;
    }

    sink.emit_json(
        "llm:done",
        json!({
            "generationId": generation_id,
            "fullText": full_text,
            "latencyMs": started.elapsed().as_millis() as u64,
        }),
    );

    Ok(full_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_and_gemini_sse_deltas_and_preserves_multibyte_utf8() {
        let openai = r#"{"choices":[{"delta":{"content":"Hello "}}]}"#;
        assert_eq!(
            parse_sse_frame(openai, "gpt-4o-mini", StreamFormat::OpenAiSse),
            Some(SseFrame::Delta("Hello ".to_string()))
        );

        let gemini = r#"{"candidates":[{"content":{"parts":[{"text":"EchoGraph"}]}}]}"#;
        assert_eq!(
            parse_sse_frame(gemini, "gemini-2.5-flash", StreamFormat::GeminiSse),
            Some(SseFrame::Delta("EchoGraph".to_string()))
        );

        // Multi-byte UTF-8 character split across chunks must stay intact until '\n'.
        let full = "data: {\"text\":\"café\"}\n".as_bytes();
        let split_at = full.len() - 4;
        let mut buf = full[..split_at].to_vec();
        assert!(drain_complete_lines(&mut buf).is_empty());
        buf.extend_from_slice(&full[split_at..]);
        let lines = drain_complete_lines(&mut buf);
        assert_eq!(lines.len(), 1);
        assert_eq!(String::from_utf8(lines[0].clone()).unwrap(), "data: {\"text\":\"café\"}\n");
    }
}
