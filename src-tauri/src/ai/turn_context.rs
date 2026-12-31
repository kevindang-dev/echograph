use serde::Serialize;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineTelemetryEvent {
    pub generation_id: u64,
    pub stt_ms: u64,
    pub llm_ttft_ms: u64,
    pub total_e2e_ms: u64,
    pub stt_provider: String,
    pub llm_provider: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineErrorEvent {
    pub stage: String,
    pub message: String,
}

/// Tracks temporary per-model cooldowns so overloaded (503/504) or rate-limited (429)
/// endpoints are not hammered on subsequent turns.
#[derive(Debug, Default)]
pub struct ModelCooldowns {
    until: Mutex<HashMap<String, (Instant, u16)>>,
}

impl ModelCooldowns {
    pub fn mark(&self, model: &str, code: u16, duration: Duration) {
        if let Ok(mut map) = self.until.lock() {
            map.insert(model.to_string(), (Instant::now() + duration, code));
        }
    }

    pub fn active_code(&self, model: &str) -> Option<u16> {
        let mut map = self.until.lock().ok()?;
        if let Some(&(expiry, code)) = map.get(model) {
            if Instant::now() < expiry {
                return Some(code);
            }
            map.remove(model);
        }
        None
    }

    pub fn clear(&self) {
        if let Ok(mut map) = self.until.lock() {
            map.clear();
        }
    }
}
