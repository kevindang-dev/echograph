//! Hexagonal `LlmProvider` adapters:
//! - `DeterministicMockProvider`: default 100% offline extractive synthesizer grounded in Local RAG
//!   hits and session transcripts (zero network calls or API keys required).
//! - `HttpLlmProvider`: opt-in standard HTTP SSE adapter supporting OpenAI-compatible endpoints
//!   (OpenAI, Groq, local Ollama) and Gemini REST API via sanitized config or environment variables.

pub mod sse;

use crate::ai::circuit_breaker::CircuitBreaker;
use crate::ai::synthesis::sse::{consume_sse_stream, StreamAttemptError, StreamFormat};
use crate::config::{AppConfig, SynthesisProviderKind};
use crate::ports::{BoxFuture, EventSink, LlmProvider, SynthesisOutput, SynthesisRequest};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

const REQUEST_HEADER_TIMEOUT: Duration = Duration::from_secs(12);
const STREAM_CHUNK_TIMEOUT: Duration = Duration::from_secs(15);

/// Default offline `LlmProvider` producing structured, source-cited extractive synthesis
/// directly from BM25 Local RAG hits and recent session transcripts.
#[derive(Debug, Default, Clone)]
pub struct DeterministicMockProvider;

impl DeterministicMockProvider {
    pub fn new() -> Self {
        Self
    }
}

impl LlmProvider for DeterministicMockProvider {
    fn provider_name(&self) -> &'static str {
        "deterministic_mock_rag"
    }

    fn is_configured(&self) -> bool {
        true
    }

    fn synthesize<'a>(
        &'a self,
        request: SynthesisRequest,
        sink: &'a dyn EventSink,
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<SynthesisOutput, String>> {
        Box::pin(async move {
            let started = Instant::now();
            if cancel_token.is_cancelled() {
                return Ok(SynthesisOutput {
                    text: String::new(),
                    provider: self.provider_name().to_string(),
                    latency_ms: 0,
                    citations: Vec::new(),
                });
            }

            let mut citations: Vec<String> = Vec::new();
            let mut out = format!("### Local RAG Synthesis (Offline)\n**Query:** {}\n\n", request.prompt);

            if request.rag_hits.is_empty() {
                out.push_str(
                    "No indexed local knowledge snippets matched this query yet. Add notes in the Knowledge Search tab or capture transcript turns first.\n",
                );
            } else {
                out.push_str("**Grounded Local Knowledge Matches:**\n");
                for hit in &request.rag_hits {
                    if !citations.contains(&hit.source) {
                        citations.push(hit.source.clone());
                    }
                    let compact: String = hit.text.split_whitespace().collect::<Vec<_>>().join(" ");
                    let excerpt: String = compact.chars().take(220).collect();
                    out.push_str(&format!(
                        "- `[{}]` (BM25 {:.2}): {}\n",
                        hit.source, hit.score, excerpt
                    ));
                }
            }

            if !request.recent_transcripts.is_empty() {
                out.push_str("\n**Recent Session Transcript Context:**\n");
                for tr in request.recent_transcripts.iter().rev().take(3).rev() {
                    out.push_str(&format!("- `[{} #{}]`: {}\n", tr.channel, tr.id, tr.text));
                }
            }

            // Stream deterministically in small line chunks so frontend stream consumers work identically offline.
            for line in out.split_inclusive('\n') {
                if cancel_token.is_cancelled()
                    || request.generation_counter.load(Ordering::SeqCst) != request.generation_id
                {
                    break;
                }
                sink.emit_json(
                    "llm:delta",
                    json!({
                        "generationId": request.generation_id,
                        "token": line
                    }),
                );
            }

            let latency_ms = started.elapsed().as_millis() as u64;
            sink.emit_json(
                "llm:done",
                json!({
                    "generationId": request.generation_id,
                    "fullText": out,
                    "latencyMs": latency_ms
                }),
            );

            Ok(SynthesisOutput {
                text: out,
                provider: self.provider_name().to_string(),
                latency_ms,
                citations,
            })
        })
    }
}

/// Optional, opt-in standard HTTP SSE adapter supporting OpenAI-compatible APIs (OpenAI, Groq,
/// local Ollama) and Gemini REST API. Cleanly disabled when unconfigured.
#[derive(Clone)]
pub struct HttpLlmProvider {
    client: reqwest::Client,
    config: AppConfig,
    breaker: Arc<CircuitBreaker>,
}

impl HttpLlmProvider {
    pub fn new(client: reqwest::Client, config: AppConfig, breaker: Arc<CircuitBreaker>) -> Self {
        Self {
            client,
            config,
            breaker,
        }
    }

    fn is_local_endpoint(url: &str) -> bool {
        url.starts_with("http://127.0.0.1") || url.starts_with("http://localhost")
    }

    fn compose_user_prompt(req: &SynthesisRequest) -> String {
        let mut block = String::new();
        if !req.rag_hits.is_empty() {
            block.push_str("[Retrieved Local Knowledge]\n");
            for hit in &req.rag_hits {
                block.push_str(&format!("- [{}] {}\n", hit.source, hit.text));
            }
            block.push('\n');
        }
        if !req.recent_transcripts.is_empty() {
            block.push_str("[Recent Session Transcript]\n");
            for tr in req.recent_transcripts.iter().rev().take(6).rev() {
                block.push_str(&format!("- [{}] {}\n", tr.channel, tr.text));
            }
            block.push('\n');
        }
        block.push_str("[User Request]\n");
        block.push_str(&req.prompt);
        block
    }
}

impl LlmProvider for HttpLlmProvider {
    fn provider_name(&self) -> &'static str {
        match self.config.synthesis_provider {
            SynthesisProviderKind::GeminiRest => "gemini_rest_llm",
            SynthesisProviderKind::OpenAiCompatible => "openai_compatible_llm",
            SynthesisProviderKind::Mock => "deterministic_mock_rag",
        }
    }

    fn is_configured(&self) -> bool {
        match self.config.synthesis_provider {
            SynthesisProviderKind::OpenAiCompatible => {
                !self.config.llm_api_key.is_empty()
                    || Self::is_local_endpoint(&self.config.llm_base_url)
            }
            SynthesisProviderKind::GeminiRest => !self.config.llm_api_key.is_empty(),
            SynthesisProviderKind::Mock => false,
        }
    }

    fn synthesize<'a>(
        &'a self,
        request: SynthesisRequest,
        sink: &'a dyn EventSink,
        cancel_token: CancellationToken,
    ) -> BoxFuture<'a, Result<SynthesisOutput, String>> {
        Box::pin(async move {
            let started = Instant::now();
            if !self.is_configured() {
                return Err(
                    "HTTP LLM provider is disabled (set ECHOGRAPH_LLM_API_KEY or a local Ollama base URL, or use DeterministicMockProvider)."
                        .to_string(),
                );
            }
            if self.breaker.should_bypass_primary(Instant::now()) {
                return Err(
                    "HTTP LLM circuit breaker is currently open; retry after cooldown or switch to offline mock mode."
                        .to_string(),
                );
            }

            let citations: Vec<String> = request
                .rag_hits
                .iter()
                .map(|h| h.source.clone())
                .collect();
            let user_prompt = Self::compose_user_prompt(&request);

            let (resp, format, model) = match self.config.synthesis_provider {
                SynthesisProviderKind::GeminiRest => {
                    let model = if self.config.llm_model.trim().is_empty() {
                        "gemini-2.5-flash".to_string()
                    } else {
                        self.config.llm_model.trim().to_string()
                    };
                    let url = format!(
                        "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
                    );
                    let mut contents = Vec::new();
                    for turn in &request.history {
                        contents.push(json!({
                            "role": if turn.role == "assistant" { "model" } else { "user" },
                            "parts": [{ "text": turn.content }]
                        }));
                    }
                    contents.push(json!({
                        "role": "user",
                        "parts": [{ "text": user_prompt }]
                    }));
                    let payload = json!({
                        "system_instruction": { "parts": [{ "text": request.system_instruction }] },
                        "contents": contents,
                        "generationConfig": { "temperature": 0.3, "maxOutputTokens": 768 }
                    });
                    let send_fut = self
                        .client
                        .post(&url)
                        .header("x-goog-api-key", self.config.llm_api_key.as_str())
                        .json(&payload)
                        .send();
                    let resp = tokio::select! {
                        _ = cancel_token.cancelled() => return Ok(SynthesisOutput {
                            text: String::new(),
                            provider: self.provider_name().to_string(),
                            latency_ms: started.elapsed().as_millis() as u64,
                            citations,
                        }),
                        res = tokio::time::timeout(REQUEST_HEADER_TIMEOUT, send_fut) => {
                            res.map_err(|_| format!("Gemini REST timed out after {}s", REQUEST_HEADER_TIMEOUT.as_secs()))?
                                .map_err(|e| format!("Gemini REST connection error: {e}"))?
                        }
                    };
                    (resp, StreamFormat::GeminiSse, model)
                }
                _ => {
                    let endpoint = if self.config.llm_base_url.trim().is_empty() {
                        "https://api.openai.com/v1/chat/completions".to_string()
                    } else {
                        self.config.llm_base_url.trim().to_string()
                    };
                    let model = self.config.llm_model.trim().to_string();
                    let mut messages = Vec::with_capacity(request.history.len() + 2);
                    messages.push(json!({ "role": "system", "content": request.system_instruction }));
                    for turn in &request.history {
                        messages.push(json!({
                            "role": if turn.role == "assistant" { "assistant" } else { "user" },
                            "content": turn.content,
                        }));
                    }
                    messages.push(json!({ "role": "user", "content": user_prompt }));
                    let payload = json!({
                        "model": model,
                        "messages": messages,
                        "stream": true,
                        "temperature": 0.3,
                        "max_tokens": 768
                    });
                    let mut req_builder = self.client.post(&endpoint).json(&payload);
                    if !self.config.llm_api_key.is_empty() {
                        req_builder = req_builder.bearer_auth(self.config.llm_api_key.as_str());
                    }
                    let resp = tokio::select! {
                        _ = cancel_token.cancelled() => return Ok(SynthesisOutput {
                            text: String::new(),
                            provider: self.provider_name().to_string(),
                            latency_ms: started.elapsed().as_millis() as u64,
                            citations,
                        }),
                        res = tokio::time::timeout(REQUEST_HEADER_TIMEOUT, req_builder.send()) => {
                            res.map_err(|_| format!("HTTP LLM timed out after {}s", REQUEST_HEADER_TIMEOUT.as_secs()))?
                                .map_err(|e| format!("HTTP LLM connection error: {e}"))?
                        }
                    };
                    (resp, StreamFormat::OpenAiSse, model)
                }
            };

            if !resp.status().is_success() {
                let code = resp.status().as_u16();
                let body = resp.text().await.unwrap_or_default();
                self.breaker.record_failure(Instant::now());
                return Err(format!("Upstream LLM HTTP {code}: {}", body.trim()));
            }

            match consume_sse_stream(
                resp,
                &model,
                format,
                request.generation_id,
                &request.generation_counter,
                &cancel_token,
                sink,
                started,
                STREAM_CHUNK_TIMEOUT,
            )
            .await
            {
                Ok(text) => {
                    self.breaker.record_success();
                    Ok(SynthesisOutput {
                        text,
                        provider: format!("{}:{model}", self.provider_name()),
                        latency_ms: started.elapsed().as_millis() as u64,
                        citations,
                    })
                }
                Err(StreamAttemptError::Cancelled) => Ok(SynthesisOutput {
                    text: String::new(),
                    provider: self.provider_name().to_string(),
                    latency_ms: started.elapsed().as_millis() as u64,
                    citations,
                }),
                Err(StreamAttemptError::BeforeTokens { message, .. })
                | Err(StreamAttemptError::MidStream { message }) => {
                    self.breaker.record_failure(Instant::now());
                    Err(message)
                }
            }
        })
    }
}
