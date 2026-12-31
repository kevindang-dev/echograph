//! Dual-channel audio context tracker and `AudioCapturePort` adapter.
//! Keeps system loopback and local participant microphone context strictly separated
//! while bounding microphone lifetimes with RAII `MicHandleGuard`.

use crate::audio::mic_guard::{current_mic_handle_status, MicHandleGuard, MicUsageKind};
use crate::ports::{AudioCapturePort, AudioChannelMode, TranscriptChannel};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const MAX_LOCAL_MIC_TURNS: usize = 5;
const MAX_TURN_CHARS: usize = 220;
const MIC_CONTEXT_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
struct LocalMicUtterance {
    text: String,
    recorded_at: Instant,
}

/// Rolling, TTL-bounded local microphone utterance tracker.
#[derive(Debug, Default)]
pub struct DualChannelContextTracker {
    turns: Mutex<VecDeque<LocalMicUtterance>>,
}

impl DualChannelContextTracker {
    pub fn new() -> Self {
        Self {
            turns: Mutex::new(VecDeque::with_capacity(MAX_LOCAL_MIC_TURNS + 1)),
        }
    }

    pub fn record_local_utterance(&self, raw: &str) {
        self.record_local_utterance_at(raw, Instant::now());
    }

    pub fn record_local_utterance_at(&self, raw: &str, now: Instant) {
        let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.chars().count() < 4 {
            return;
        }
        let clipped: String = collapsed.chars().take(MAX_TURN_CHARS).collect();
        if let Ok(mut guard) = self.turns.lock() {
            while let Some(front) = guard.front() {
                if now.saturating_duration_since(front.recorded_at) > MIC_CONTEXT_TTL {
                    guard.pop_front();
                } else {
                    break;
                }
            }
            if guard.len() >= MAX_LOCAL_MIC_TURNS {
                guard.pop_front();
            }
            guard.push_back(LocalMicUtterance {
                text: clipped,
                recorded_at: now,
            });
        }
    }

    pub fn latest_summary_line(&self) -> Option<String> {
        self.latest_summary_line_at(Instant::now())
    }

    pub fn latest_summary_line_at(&self, now: Instant) -> Option<String> {
        let mut guard = self.turns.lock().ok()?;
        while let Some(front) = guard.front() {
            if now.saturating_duration_since(front.recorded_at) > MIC_CONTEXT_TTL {
                guard.pop_front();
            } else {
                break;
            }
        }
        if guard.is_empty() {
            return None;
        }
        let joined = guard
            .iter()
            .map(|u| u.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        Some(format!("[Local Mic Context] {joined}"))
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.turns.lock() {
            guard.clear();
        }
    }
}

/// Production `AudioCapturePort` adapter coordinating channel mode, RAII `MicHandleGuard`,
/// and speaker channel routing.
pub struct DualChannelAudioAdapter {
    dual_enabled: AtomicBool,
    mic_guard: Mutex<Option<MicHandleGuard>>,
    tracker: DualChannelContextTracker,
}

impl Default for DualChannelAudioAdapter {
    fn default() -> Self {
        Self::new(false)
    }
}

impl DualChannelAudioAdapter {
    pub fn new(initial_dual: bool) -> Self {
        Self {
            dual_enabled: AtomicBool::new(initial_dual),
            mic_guard: Mutex::new(None),
            tracker: DualChannelContextTracker::new(),
        }
    }

    pub fn latest_local_context(&self) -> Option<String> {
        self.tracker.latest_summary_line()
    }
}

impl AudioCapturePort for DualChannelAudioAdapter {
    fn channel_mode(&self) -> AudioChannelMode {
        AudioChannelMode::from_dual_channel_enabled(self.dual_enabled.load(Ordering::SeqCst))
    }

    fn set_channel_mode(&self, mode: AudioChannelMode) -> Result<AudioChannelMode, String> {
        let want_mic = mode.uses_mic();
        let mut guard_slot = self
            .mic_guard
            .lock()
            .map_err(|_| "Audio channel mode lock poisoned".to_string())?;
        if want_mic {
            if guard_slot.is_none() {
                *guard_slot = Some(MicHandleGuard::acquire(MicUsageKind::DualChannel));
            }
            self.dual_enabled.store(true, Ordering::SeqCst);
            Ok(AudioChannelMode::SystemPlusMic)
        } else {
            *guard_slot = None;
            self.dual_enabled.store(false, Ordering::SeqCst);
            Ok(AudioChannelMode::SystemOnly)
        }
    }

    fn is_mic_active(&self) -> bool {
        self.mic_guard
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
            || current_mic_handle_status().active
    }

    fn release_mic_handle(&self) {
        if let Ok(mut guard_slot) = self.mic_guard.lock() {
            *guard_slot = None;
        }
        self.dual_enabled.store(false, Ordering::SeqCst);
        self.tracker.clear();
    }

    fn route_utterance(&self, channel: TranscriptChannel, text: String) -> bool {
        match channel {
            TranscriptChannel::SystemLoopback => true,
            TranscriptChannel::LocalMic => {
                self.tracker.record_local_utterance(&text);
                false
            }
        }
    }
}
