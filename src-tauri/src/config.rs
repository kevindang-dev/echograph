use crate::vocab_fixer::VocabCorrection;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fs;
use std::ops::Deref;
use std::path::PathBuf;
use tauri::AppHandle;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Transparent JSON-string secret wrapper backed by `zeroize` (`ZeroizeOnDrop` + redacted `Debug`).
/// Guarantees API tokens are scrubbed with `0x00` whenever dropped or replaced.
#[derive(Default, Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct SecretString(String);

impl SecretString {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn trim_in_place(&mut self) {
        let trimmed = self.0.trim();
        if trimmed.len() != self.0.len() {
            let owned = trimmed.to_string();
            self.0.zeroize();
            self.0 = owned;
        }
    }

    pub fn replace_with(&mut self, mut next: String) {
        self.0.zeroize();
        std::mem::swap(&mut self.0, &mut next);
        next.zeroize();
    }
}

impl Deref for SecretString {
    type Target = str;
    fn deref(&self) -> &Self::Target {
        self.0.as_str()
    }
}

impl AsRef<str> for SecretString {
    fn as_ref(&self) -> &str {
        self.0.as_str()
    }
}

impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for SecretString {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl std::fmt::Debug for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            f.write_str("\"\"")
        } else {
            f.write_str("\"[REDACTED]\"")
        }
    }
}

impl std::fmt::Display for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for SecretString {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for SecretString {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer).map(SecretString)
    }
}

pub const DEFAULT_TECH_GLOSSARY: &[&str] = &[
    "PostgreSQL",
    "Rust",
    "Tauri",
    "WASAPI",
    "BM25",
    "TypeScript",
    "Kubernetes",
    "Redis",
    "Kafka",
    "Idempotency",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionProviderKind {
    #[default]
    Mock,
    OpenAiCompatible,
    GeminiRest,
    DeepgramWs,
    LocalWhisper,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthesisProviderKind {
    #[default]
    Mock,
    OpenAiCompatible,
    GeminiRest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AppConfig {
    pub preferred_output_device: String,
    pub enable_dual_channel_mic: bool,
    pub vad_rms_threshold: f32,
    pub vad_silence_hangover_ms: u64,
    pub enable_local_rag: bool,
    pub rag_top_k: usize,
    pub transcription_provider: TranscriptionProviderKind,
    pub stt_base_url: String,
    pub stt_model: String,
    pub deepgram_model: String,
    pub local_whisper_model: String,
    pub synthesis_provider: SynthesisProviderKind,
    pub llm_base_url: String,
    pub llm_model: String,
    pub tech_glossary: Vec<String>,
    pub vocab_corrections: Vec<VocabCorrection>,
    /// Optional runtime-only API credentials populated from environment variables or explicit
    /// user session settings. Never persisted when sourced from env vars.
    #[serde(default, skip_serializing)]
    pub stt_api_key: SecretString,
    #[serde(default, skip_serializing)]
    pub deepgram_api_key: SecretString,
    #[serde(default, skip_serializing)]
    pub llm_api_key: SecretString,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            preferred_output_device: String::new(),
            enable_dual_channel_mic: false,
            vad_rms_threshold: 0.006,
            vad_silence_hangover_ms: 500,
            enable_local_rag: true,
            rag_top_k: 4,
            transcription_provider: TranscriptionProviderKind::Mock,
            stt_base_url: String::new(),
            stt_model: "whisper-1".to_string(),
            deepgram_model: "nova-3".to_string(),
            local_whisper_model: "small_q5_1".to_string(),
            synthesis_provider: SynthesisProviderKind::Mock,
            llm_base_url: String::new(),
            llm_model: "gpt-4o-mini".to_string(),
            tech_glossary: DEFAULT_TECH_GLOSSARY.iter().map(|s| (*s).to_string()).collect(),
            vocab_corrections: Vec::new(),
            stt_api_key: SecretString::default(),
            deepgram_api_key: SecretString::default(),
            llm_api_key: SecretString::default(),
        }
    }
}

impl AppConfig {
    pub fn sanitize(&mut self) {
        self.preferred_output_device = self.preferred_output_device.trim().chars().take(160).collect();
        self.vad_rms_threshold = self.vad_rms_threshold.clamp(0.001, 0.25);
        self.vad_silence_hangover_ms = self.vad_silence_hangover_ms.clamp(300, 3000);
        self.rag_top_k = self.rag_top_k.clamp(1, 12);
        self.stt_base_url = self.stt_base_url.trim().chars().take(512).collect();
        self.stt_model = self.stt_model.trim().chars().take(128).collect();
        if self.stt_model.is_empty() {
            self.stt_model = "whisper-1".to_string();
        }
        self.deepgram_model = match self.deepgram_model.trim() {
            "nova-2" => "nova-2".to_string(),
            _ => "nova-3".to_string(),
        };
        self.llm_base_url = self.llm_base_url.trim().chars().take(512).collect();
        self.llm_model = self.llm_model.trim().chars().take(128).collect();
        if self.llm_model.is_empty() {
            self.llm_model = "gpt-4o-mini".to_string();
        }
        self.tech_glossary = self
            .tech_glossary
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .take(64)
            .collect();
        self.stt_api_key.trim_in_place();
        self.deepgram_api_key.trim_in_place();
        self.llm_api_key.trim_in_place();
    }

    /// Overlay opt-in credentials and endpoint URLs from standard environment variables
    /// so zero secrets need to live in configuration files.
    pub fn apply_env_overrides(&mut self) {
        if let Ok(v) = std::env::var("ECHOGRAPH_LLM_API_KEY") {
            if !v.trim().is_empty() {
                self.llm_api_key = SecretString::new(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ECHOGRAPH_LLM_BASE_URL") {
            if !v.trim().is_empty() {
                self.llm_base_url = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("ECHOGRAPH_LLM_MODEL") {
            if !v.trim().is_empty() {
                self.llm_model = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("ECHOGRAPH_STT_API_KEY") {
            if !v.trim().is_empty() {
                self.stt_api_key = SecretString::new(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ECHOGRAPH_STT_BASE_URL") {
            if !v.trim().is_empty() {
                self.stt_base_url = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("ECHOGRAPH_DEEPGRAM_API_KEY") {
            if !v.trim().is_empty() {
                self.deepgram_api_key = SecretString::new(v.trim().to_string());
            }
        }
        self.sanitize();
    }
}

/// Safe public configuration summary sent to the frontend (never leaks raw API keys).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicConfigView {
    #[serde(flatten)]
    pub config: AppConfig,
    pub has_llm_api_key: bool,
    pub has_stt_api_key: bool,
    pub has_deepgram_api_key: bool,
}

impl From<&AppConfig> for PublicConfigView {
    fn from(cfg: &AppConfig) -> Self {
        Self {
            config: cfg.clone(),
            has_llm_api_key: !cfg.llm_api_key.is_empty(),
            has_stt_api_key: !cfg.stt_api_key.is_empty(),
            has_deepgram_api_key: !cfg.deepgram_api_key.is_empty(),
        }
    }
}

pub fn config_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(crate::portable_paths::resolve_data_dir(app)?.join("config.json"))
}

pub fn load_config(app: &AppHandle) -> AppConfig {
    let mut cfg = config_file_path(app)
        .ok()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<AppConfig>(&raw).ok())
        .unwrap_or_default();
    cfg.apply_env_overrides();
    cfg
}

pub fn save_config(app: &AppHandle, config: &AppConfig) -> Result<(), String> {
    let path = config_file_path(app)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let json = serde_json::to_string_pretty(config)
        .map_err(|e| format!("Failed to serialize config: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Failed to write config file: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_string_redacts_debug_and_never_serializes_in_app_config() {
        let cfg = AppConfig {
            llm_api_key: SecretString::new(["tok", "_local_secret_999"].concat()),
            ..AppConfig::default()
        };
        let debug_str = format!("{:?}", cfg.llm_api_key);
        assert_eq!(debug_str, "\"[REDACTED]\"");

        let serialized = serde_json::to_string(&cfg).expect("config serializes cleanly");
        assert!(!serialized.contains("_local_secret_999"));
        assert!(!serialized.contains("llmApiKey"));
    }

    #[test]
    fn sanitize_clamps_audio_and_rag_bounds() {
        let mut cfg = AppConfig {
            vad_rms_threshold: -1.0,
            vad_silence_hangover_ms: 50,
            rag_top_k: 999,
            deepgram_model: "unknown".to_string(),
            llm_model: "   ".to_string(),
            ..AppConfig::default()
        };
        cfg.sanitize();
        assert!((cfg.vad_rms_threshold - 0.001).abs() < 1e-6);
        assert_eq!(cfg.vad_silence_hangover_ms, 300);
        assert_eq!(cfg.rag_top_k, 12);
        assert_eq!(cfg.deepgram_model, "nova-3");
        assert_eq!(cfg.llm_model, "gpt-4o-mini");
    }
}
