//! Feature-gated (`streaming-stt`) ordered speculative chunk merger for long utterances.
//! Allows concurrent background STT tasks to finish out-of-order while reassembling the
//! transcript deterministically by chunk sequence index.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

static LAST_POST_STOP_STT_MS: AtomicU64 = AtomicU64::new(0);

pub fn record_last_post_stop_stt_ms(ms: u64) {
    LAST_POST_STOP_STT_MS.store(ms, Ordering::Relaxed);
}

pub fn get_last_post_stop_stt_ms() -> u64 {
    LAST_POST_STOP_STT_MS.load(Ordering::Relaxed)
}

#[derive(Default)]
pub struct SpeculativeTranscriptMerger {
    next_idx: AtomicUsize,
    committed: Mutex<BTreeMap<usize, String>>,
}

impl SpeculativeTranscriptMerger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reserve_index(&self) -> usize {
        self.next_idx.fetch_add(1, Ordering::SeqCst)
    }

    pub fn commit_chunk(&self, idx: usize, text: String) -> String {
        let trimmed = text.trim();
        if let Ok(mut guard) = self.committed.lock() {
            if !trimmed.is_empty() {
                guard.insert(idx, trimmed.to_string());
            }
            return merge_ordered_chunks(&guard);
        }
        String::new()
    }

    pub fn merged(&self) -> String {
        self.committed
            .lock()
            .map(|g| merge_ordered_chunks(&g))
            .unwrap_or_default()
    }

    pub fn clear(&self) {
        self.next_idx.store(0, Ordering::SeqCst);
        if let Ok(mut guard) = self.committed.lock() {
            guard.clear();
        }
    }
}

pub fn merge_ordered_chunks(chunks: &BTreeMap<usize, String>) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(chunks.len());
    for v in chunks.values() {
        let t = v.trim();
        if !t.is_empty() {
            parts.push(t);
        }
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassembles_out_of_order_chunks_deterministically() {
        let merger = SpeculativeTranscriptMerger::new();
        let i0 = merger.reserve_index();
        let i1 = merger.reserve_index();
        let i2 = merger.reserve_index();

        merger.commit_chunk(i2, "at sub-3ms latency.".to_string());
        merger.commit_chunk(i0, "EchoGraph indexes".to_string());
        let merged = merger.commit_chunk(i1, "local markdown notes".to_string());
        assert_eq!(merged, "EchoGraph indexes local markdown notes at sub-3ms latency.");
    }
}
