//! RAII microphone handle reference tracker.
//! Guarantees OS microphone capture handles are accounted for atomically across
//! concurrent subsystems and released deterministically via Rust drop ordering.

use serde::Serialize;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicUsageKind {
    DualChannel,
    RawWavMic,
    LineIn,
}

static ACTIVE_TOTAL: AtomicU32 = AtomicU32::new(0);
static ACTIVE_DUAL_CHANNEL_COUNT: AtomicU32 = AtomicU32::new(0);
static ACTIVE_RAW_MIC_COUNT: AtomicU32 = AtomicU32::new(0);
static ACTIVE_LINE_IN_COUNT: AtomicU32 = AtomicU32::new(0);

fn counter_for(kind: MicUsageKind) -> &'static AtomicU32 {
    match kind {
        MicUsageKind::DualChannel => &ACTIVE_DUAL_CHANNEL_COUNT,
        MicUsageKind::RawWavMic => &ACTIVE_RAW_MIC_COUNT,
        MicUsageKind::LineIn => &ACTIVE_LINE_IN_COUNT,
    }
}

#[inline]
fn saturating_dec(counter: &AtomicU32) {
    let mut cur = counter.load(Ordering::SeqCst);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

/// RAII handle wrapping any active OS microphone capture stream.
/// Per-kind atomic reference counters ensure overlapping starts/stops never underflow or
/// misreport microphone occupancy; decrements happen strictly after the underlying `cpal::Stream` drops.
pub struct MicHandleGuard {
    kind: MicUsageKind,
}

impl MicHandleGuard {
    pub fn acquire(kind: MicUsageKind) -> Self {
        ACTIVE_TOTAL.fetch_add(1, Ordering::SeqCst);
        counter_for(kind).fetch_add(1, Ordering::SeqCst);
        Self { kind }
    }
}

impl Drop for MicHandleGuard {
    fn drop(&mut self) {
        saturating_dec(counter_for(self.kind));
        saturating_dec(&ACTIVE_TOTAL);
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MicHandleStatus {
    pub active: bool,
    pub active_count: u32,
    pub sources: Vec<String>,
}

/// Pure gate ensuring microphone capture is never opened after a recording session
/// has already stopped or been cancelled.
#[inline]
pub fn should_open_mic_stream(include_mic: bool, active: bool, cancelled: bool) -> bool {
    include_mic && active && !cancelled
}

/// Inspect live microphone handle occupancy across all active audio capture subsystems.
pub fn current_mic_handle_status() -> MicHandleStatus {
    let mut sources = Vec::new();
    if ACTIVE_DUAL_CHANNEL_COUNT.load(Ordering::SeqCst) > 0 {
        sources.push("Dual-Channel Mic".to_string());
    }
    if ACTIVE_RAW_MIC_COUNT.load(Ordering::SeqCst) > 0 {
        sources.push("Raw WAV Mic".to_string());
    }
    if ACTIVE_LINE_IN_COUNT.load(Ordering::SeqCst) > 0 {
        sources.push("Hardware Line-In".to_string());
    }
    let count = ACTIVE_TOTAL.load(Ordering::SeqCst);
    MicHandleStatus {
        active: count > 0 || !sources.is_empty(),
        active_count: count,
        sources,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn mic_guard_resets_status_to_closed_on_drop() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let before = current_mic_handle_status().active_count;
        {
            let _guard = MicHandleGuard::acquire(MicUsageKind::DualChannel);
            let during = current_mic_handle_status();
            assert!(during.active);
            assert!(during.active_count > before);
            assert!(during.sources.iter().any(|s| s == "Dual-Channel Mic"));
        }
        assert_eq!(current_mic_handle_status().active_count, before);
    }

    #[test]
    fn mic_guard_handles_overlapping_same_kind_restarts_cleanly() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let before = current_mic_handle_status().active_count;
        let g1 = MicHandleGuard::acquire(MicUsageKind::RawWavMic);
        let g2 = MicHandleGuard::acquire(MicUsageKind::RawWavMic);
        assert_eq!(current_mic_handle_status().active_count, before + 2);

        drop(g1);
        assert_eq!(current_mic_handle_status().active_count, before + 1);
        assert!(current_mic_handle_status()
            .sources
            .iter()
            .any(|s| s == "Raw WAV Mic"));

        drop(g2);
        assert_eq!(current_mic_handle_status().active_count, before);
    }

    #[test]
    fn should_open_mic_stream_respects_lifecycle_flags() {
        assert!(should_open_mic_stream(true, true, false));
        assert!(!should_open_mic_stream(false, true, false));
        assert!(!should_open_mic_stream(true, false, false));
        assert!(!should_open_mic_stream(true, true, true));
    }
}
