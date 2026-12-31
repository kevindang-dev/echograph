//! Monotonic generation-gated Finite State Machine preventing out-of-order async tasks
//! from leaving stale status indicators in the desktop UI.

use crate::ports::EventSink;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelinePhase {
    #[default]
    Idle,
    Listening,
    Transcribing,
    Synthesizing,
    Error,
}

impl PipelinePhase {
    pub fn as_status_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Transcribing => "transcribing",
            Self::Synthesizing => "thinking",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Default)]
struct FsmInner {
    phase: PipelinePhase,
    generation_id: u64,
}

/// Finite State Machine governing concurrent audio capture, transcription, and synthesis turns.
#[derive(Debug, Default)]
pub struct PipelineFsm {
    inner: Mutex<FsmInner>,
}

impl PipelineFsm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current_phase(&self) -> PipelinePhase {
        self.inner
            .lock()
            .map(|g| g.phase)
            .unwrap_or(PipelinePhase::Idle)
    }

    pub fn transition(&self, gen_id: u64, next: PipelinePhase) -> PipelinePhase {
        let Ok(mut guard) = self.inner.lock() else {
            return next;
        };
        if gen_id < guard.generation_id
            && !matches!(next, PipelinePhase::Idle | PipelinePhase::Listening)
        {
            return guard.phase;
        }
        guard.generation_id = guard.generation_id.max(gen_id);
        guard.phase = next;
        next
    }

    pub fn emit_transition(&self, sink: &dyn EventSink, gen_id: u64, next: PipelinePhase) {
        let applied = self.transition(gen_id, next);
        sink.pipeline_status(applied.as_status_str());
    }

    pub fn finish_generation(
        &self,
        sink: &dyn EventSink,
        gen_id: u64,
        return_to_listening: bool,
    ) {
        let next = if return_to_listening {
            PipelinePhase::Listening
        } else {
            PipelinePhase::Idle
        };
        let Ok(mut guard) = self.inner.lock() else {
            sink.pipeline_status(next.as_status_str());
            return;
        };
        if gen_id >= guard.generation_id {
            guard.phase = next;
            sink.pipeline_status(next.as_status_str());
        }
    }

    pub fn force_reset(&self, sink: &dyn EventSink) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.phase = PipelinePhase::Idle;
        }
        sink.pipeline_status(PipelinePhase::Idle.as_status_str());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_monotonic_generation_and_status_strings() {
        let fsm = PipelineFsm::new();
        assert_eq!(fsm.current_phase(), PipelinePhase::Idle);

        assert_eq!(
            fsm.transition(1, PipelinePhase::Transcribing),
            PipelinePhase::Transcribing
        );
        assert_eq!(
            fsm.transition(2, PipelinePhase::Synthesizing),
            PipelinePhase::Synthesizing
        );
        // Superseded generation 1 cannot overwrite active generation 2.
        assert_eq!(
            fsm.transition(1, PipelinePhase::Error),
            PipelinePhase::Synthesizing
        );
        assert_eq!(PipelinePhase::Synthesizing.as_status_str(), "thinking");
    }
}
