//! Bounded in-memory binary buffer store (`mem://...`) with deterministic `zeroize` cleanup.
//! Keeps recorded audio clips and transient session artifacts in RAM with strict memory caps
//! and wipes buffers cleanly on eviction, session reset, or RAII drop.

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use zeroize::{Zeroize, ZeroizeOnDrop};

pub const MEM_URI_PREFIX: &str = "mem://";
pub const MAX_RAM_ITEM_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_RAM_TOTAL_BYTES: usize = 48 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RamArtifactMetadata {
    pub name: String,
    pub uri: String,
    pub size_bytes: u64,
    pub extension: String,
    pub modified_ms: u64,
    pub category: String,
    pub mime_type: String,
}

#[derive(Debug, Clone, Zeroize, ZeroizeOnDrop)]
struct RamEntry {
    uri: String,
    name: String,
    category: String,
    mime_type: String,
    bytes: Vec<u8>,
}

pub struct RamAttachmentStore {
    entries: Mutex<Vec<RamEntry>>,
}

static GLOBAL_RAM_STORE: OnceLock<RamAttachmentStore> = OnceLock::new();
static MEM_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn global_ram_store() -> &'static RamAttachmentStore {
    GLOBAL_RAM_STORE.get_or_init(RamAttachmentStore::new)
}

#[inline]
pub fn zeroize_vec(buf: &mut Vec<u8>) {
    buf.zeroize();
    buf.clear();
}

impl Default for RamAttachmentStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RamAttachmentStore {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }

    pub fn insert_bytes(
        &self,
        category: &str,
        extension: &str,
        mime_type: &str,
        name_prefix: &str,
        bytes: Vec<u8>,
    ) -> Result<RamArtifactMetadata, String> {
        if bytes.len() > MAX_RAM_ITEM_BYTES {
            return Err(format!(
                "In-memory artifact exceeds 20 MB limit ({:.1} MB).",
                bytes.len() as f64 / (1024.0 * 1024.0)
            ));
        }

        let seq = MEM_SEQ.fetch_add(1, Ordering::Relaxed);
        let modified_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let ext = extension.trim_start_matches('.').to_ascii_lowercase();
        let name = if ext.is_empty() {
            format!("{name_prefix}_{seq}_{modified_ms}")
        } else {
            format!("{name_prefix}_{seq}_{modified_ms}.{ext}")
        };
        let uri = format!("{MEM_URI_PREFIX}{category}/{name}");
        let size_bytes = bytes.len() as u64;

        let mut guard = self
            .entries
            .lock()
            .map_err(|_| "RAM buffer store lock poisoned".to_string())?;

        // Evict and zeroize oldest entries whenever the aggregate RAM cap would overflow.
        let incoming = bytes.len();
        loop {
            let total: usize = guard.iter().map(|e| e.bytes.len()).sum();
            if total.saturating_add(incoming) <= MAX_RAM_TOTAL_BYTES || guard.is_empty() {
                break;
            }
            let mut oldest = guard.remove(0);
            zeroize_vec(&mut oldest.bytes);
        }

        guard.push(RamEntry {
            uri: uri.clone(),
            name: name.clone(),
            category: category.to_string(),
            mime_type: mime_type.to_string(),
            bytes,
        });

        Ok(RamArtifactMetadata {
            name,
            uri,
            size_bytes,
            extension: ext,
            modified_ms,
            category: category.to_string(),
            mime_type: mime_type.to_string(),
        })
    }

    pub fn get(&self, mem_uri: &str) -> Option<(String, String, String, Vec<u8>)> {
        let guard = self.entries.lock().ok()?;
        let found = guard.iter().find(|e| e.uri == mem_uri)?;
        Some((
            found.name.clone(),
            found.category.clone(),
            found.mime_type.clone(),
            found.bytes.clone(),
        ))
    }

    pub fn remove_and_zeroize(&self, mem_uri: &str) -> bool {
        let Ok(mut guard) = self.entries.lock() else {
            return false;
        };
        if let Some(pos) = guard.iter().position(|e| e.uri == mem_uri) {
            let mut removed = guard.remove(pos);
            zeroize_vec(&mut removed.bytes);
            true
        } else {
            false
        }
    }

    pub fn wipe_all_and_zeroize(&self) -> usize {
        let Ok(mut guard) = self.entries.lock() else {
            return 0;
        };
        let count = guard.len();
        for mut entry in guard.drain(..) {
            zeroize_vec(&mut entry.bytes);
        }
        count
    }

    pub fn stats(&self) -> (usize, usize) {
        let Ok(guard) = self.entries.lock() else {
            return (0, 0);
        };
        let total_bytes = guard.iter().map(|e| e.bytes.len()).sum();
        (guard.len(), total_bytes)
    }
}

/// RAII guard guaranteeing a `mem://` RAM buffer is removed and zeroized on every exit path
/// (normal return, early error propagation, panic, or cancelled async task).
pub struct RamAttachmentGuard<'a> {
    store: &'a RamAttachmentStore,
    mem_uri: String,
}

impl<'a> RamAttachmentGuard<'a> {
    pub fn new(store: &'a RamAttachmentStore, mem_uri: String) -> Self {
        Self { store, mem_uri }
    }

    pub fn uri(&self) -> &str {
        &self.mem_uri
    }
}

impl Drop for RamAttachmentGuard<'_> {
    fn drop(&mut self) {
        self.store.remove_and_zeroize(&self.mem_uri);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_retrieves_and_zeroizes_ram_buffers_without_disk() {
        let store = RamAttachmentStore::new();
        let meta = store
            .insert_bytes("audio", "wav", "audio/wav", "clip", vec![1, 2, 3, 4])
            .unwrap();
        assert!(meta.uri.starts_with("mem://audio/clip_"));
        assert_eq!(store.stats(), (1, 4));
        assert!(store.get(&meta.uri).is_some());

        assert!(store.remove_and_zeroize(&meta.uri));
        assert_eq!(store.stats(), (0, 0));
        assert!(store.get(&meta.uri).is_none());
    }

    #[test]
    fn raii_guard_cleans_up_on_drop() {
        let store = RamAttachmentStore::new();
        let meta = store
            .insert_bytes("audio", "wav", "audio/wav", "ephemeral", vec![9; 32])
            .unwrap();
        {
            let guard = RamAttachmentGuard::new(&store, meta.uri.clone());
            assert_eq!(guard.uri(), meta.uri);
            assert_eq!(store.stats(), (1, 32));
        }
        assert_eq!(store.stats(), (0, 0));
    }
}
