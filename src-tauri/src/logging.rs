use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::AppHandle;
use zeroize::Zeroize;

const MAX_LOG_BYTES: u64 = 512 * 1024; // 512 KB per rotated file when disk logging is explicitly enabled.
const MAX_MEMORY_LOG_LINES: usize = 500;

static LOG_SINK: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
static MEMORY_LOG_RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
/// Privacy-first default: keep diagnostic logs in a bounded in-memory ring buffer
/// unless the user explicitly enables disk logging or exports diagnostics.
static DISK_LOGGING_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_disk_logging_enabled(enabled: bool) {
    DISK_LOGGING_ENABLED.store(enabled, Ordering::SeqCst);
}

pub fn is_disk_logging_enabled() -> bool {
    DISK_LOGGING_ENABLED.load(Ordering::Relaxed)
}

pub fn init_logging(app: &AppHandle, enable_disk_logging: bool) {
    set_disk_logging_enabled(enable_disk_logging);
    let _ = MEMORY_LOG_RING
        .get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_MEMORY_LOG_LINES)));
    if let Ok(dir) = crate::portable_paths::resolve_data_dir(app) {
        let log_dir = dir.join("logs");
        let log_path = log_dir.join("echograph.log");
        if enable_disk_logging {
            let _ = fs::create_dir_all(&log_dir);
        }
        let lock = LOG_SINK.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(log_path);
        }
    }
    log_info(
        "system",
        if enable_disk_logging {
            "EchoGraph diagnostics initialized (in-memory ring + rotating disk log)"
        } else {
            "EchoGraph diagnostics initialized (in-memory ring buffer)"
        },
    );
}

pub fn clear_memory_logs() {
    if let Some(lock) = MEMORY_LOG_RING.get() {
        if let Ok(mut guard) = lock.lock() {
            for mut line in guard.drain(..) {
                line.zeroize();
            }
        }
    }
}

pub fn snapshot_memory_logs() -> String {
    let Some(lock) = MEMORY_LOG_RING.get() else {
        return String::new();
    };
    let Ok(guard) = lock.lock() else {
        return String::new();
    };
    guard.iter().cloned().collect::<Vec<_>>().join("")
}

/// Explicitly export the in-memory diagnostic ring buffer to `<data_dir>/logs/` on user demand.
pub fn export_logs_to_app_data(app: &AppHandle) -> Result<String, String> {
    let dir = crate::portable_paths::resolve_data_dir(app)?;
    let log_dir = dir.join("logs");
    fs::create_dir_all(&log_dir)
        .map_err(|e| format!("Failed to create diagnostics log directory: {e}"))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out_path = log_dir.join(format!("diagnostic_export_{ts}.log"));
    let content = snapshot_memory_logs();
    fs::write(&out_path, content.as_bytes())
        .map_err(|e| format!("Failed to export diagnostic logs: {e}"))?;
    Ok(out_path.display().to_string())
}

/// Scrub API keys, Bearer tokens, and query-string secrets before buffering or persisting logs.
pub fn redact_secrets(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    let bytes = raw.as_bytes();

    while i < bytes.len() {
        let rest = &raw[i..];
        let matched_prefix = if rest.starts_with("AIza") {
            Some(("AIza", 4usize))
        } else if rest.starts_with("gsk_") {
            Some(("gsk_", 4usize))
        } else if rest.starts_with("sk-") {
            Some(("sk-", 3usize))
        } else if rest.starts_with("?key=") || rest.starts_with("&key=") {
            Some((&rest[..5], 5usize))
        } else {
            None
        };

        if let Some((prefix, plen)) = matched_prefix {
            let after = &rest[plen..];
            let token_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
                .count();
            if token_len >= 8 {
                out.push_str(prefix);
                out.push_str("[REDACTED]");
                i += plen + token_len;
                continue;
            }
        }

        if rest.len() >= 7 && rest[..7].eq_ignore_ascii_case("bearer ") {
            let after = &rest[7..];
            let token_len = after
                .bytes()
                .take_while(|b| !b.is_ascii_whitespace() && *b != b'"' && *b != b'\'')
                .count();
            if token_len >= 6 {
                out.push_str(&rest[..7]);
                out.push_str("[REDACTED]");
                i += 7 + token_len;
                continue;
            }
        }

        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

fn rotate_if_needed(path: &Path) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() < MAX_LOG_BYTES {
        return;
    }
    let backup = path.with_extension("log.1");
    let _ = fs::remove_file(&backup);
    let _ = fs::rename(path, backup);
}

pub fn write_log(level: &str, component: &str, message: &str) {
    let sanitized = redact_secrets(message);
    let ts_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("[{ts_secs}] [{level}] [{component}] {sanitized}\n");

    if level == "ERROR" || level == "WARN" {
        eprint!("{line}");
    }

    let ring = MEMORY_LOG_RING
        .get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_MEMORY_LOG_LINES)));
    if let Ok(mut guard) = ring.lock() {
        if guard.len() >= MAX_MEMORY_LOG_LINES {
            if let Some(mut evicted) = guard.pop_front() {
                evicted.zeroize();
            }
        }
        guard.push_back(line.clone());
    }

    if !DISK_LOGGING_ENABLED.load(Ordering::Relaxed) {
        return;
    }

    let Some(lock) = LOG_SINK.get() else {
        return;
    };
    let Ok(guard) = lock.lock() else {
        return;
    };
    let Some(ref path) = *guard else {
        return;
    };

    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    rotate_if_needed(path);
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

pub fn log_info(component: &str, message: &str) {
    write_log("INFO", component, message);
}

pub fn log_warn(component: &str, message: &str) {
    write_log("WARN", component, message);
}

pub fn log_error(component: &str, message: &str) {
    write_log("ERROR", component, message);
}

#[cfg(test)]
mod tests {
    use super::*;

    static LOG_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    #[test]
    fn redacts_api_keys_and_bearer_tokens_without_touching_normal_text() {
        // Assemble synthetic credential fixtures at runtime so static secret scanners never false-positive.
        let google_tok = ["AIza", "SyntheticTest", "Token9999"].concat();
        let groq_tok = ["gsk_", "synthetic_test_", "123456"].concat();
        let openai_tok = ["sk-", "synthetic_test_", "654321"].concat();
        let raw = format!(
            "Error calling ?key={google_tok} with {google_tok}, {groq_tok}, {openai_tok}, and Authorization: Bearer tok_fixture_999"
        );
        let clean = redact_secrets(&raw);
        assert!(!clean.contains("SyntheticTest"));
        assert!(!clean.contains("synthetic_test_"));
        assert!(!clean.contains("tok_fixture_999"));
        assert!(clean.contains("?key=[REDACTED]"));
        assert!(clean.contains("AIza[REDACTED]"));
        assert!(clean.contains("gsk_[REDACTED]"));
        assert!(clean.contains("sk-[REDACTED]"));
        assert!(clean.contains("Bearer [REDACTED]"));
    }

    #[test]
    fn rotates_log_file_when_exceeding_cap() {
        let dir = std::env::temp_dir().join(format!("eg_log_rot_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("echograph.log");
        fs::write(&path, vec![b'x'; (MAX_LOG_BYTES as usize) + 16]).unwrap();

        rotate_if_needed(&path);
        assert!(!path.exists());
        assert!(path.with_extension("log.1").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_buffer_stores_and_clears_logs_in_ram_without_disk_writes() {
        let _guard = LOG_TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_disk_logging_enabled(false);
        clear_memory_logs();
        let fake_key = ["gsk_", "ram_fixture_", "987654"].concat();
        log_info("audit", &format!("ram-only line with {fake_key}"));
        let snap = snapshot_memory_logs();
        assert!(snap.contains("ram-only line with gsk_[REDACTED]"));
        clear_memory_logs();
        assert!(snapshot_memory_logs().is_empty());
    }

    #[test]
    fn ring_buffer_caps_lines_and_evicts_oldest_without_disk_writes() {
        let _guard = LOG_TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_disk_logging_enabled(false);
        clear_memory_logs();
        for idx in 0..(MAX_MEMORY_LOG_LINES + 10) {
            log_info("evict", &format!("entry-{idx}"));
        }
        let snap = snapshot_memory_logs();
        let line_count = snap.lines().count();
        assert_eq!(line_count, MAX_MEMORY_LOG_LINES);
        assert!(!snap.contains("entry-0\n"));
        assert!(!snap.contains("entry-9\n"));
        assert!(snap.contains(&format!("entry-{}", MAX_MEMORY_LOG_LINES + 9)));
        clear_memory_logs();
        assert!(snapshot_memory_logs().is_empty());
    }
}
