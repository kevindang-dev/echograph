//! Thread-safe circuit breaker (`Closed` -> `Open` -> `HalfOpen`) protecting external HTTP
//! transcription and synthesis providers from cascading latency or repeated upstream failures.

use serde::Serialize;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_FAILURE_THRESHOLD: u32 = 2;
const DEFAULT_CIRCUIT_COOLDOWN: Duration = Duration::from_secs(45);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitStateSnapshot {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed,
    Open { opened_at: Instant },
    HalfOpen,
}

#[derive(Debug)]
struct TrackerInner {
    state: CircuitState,
    consecutive_failures: u32,
    failure_threshold: u32,
    cooldown: Duration,
}

/// Circuit breaker guarding remote HTTP adapters against stalled streams or upstream outages.
#[derive(Debug)]
pub struct CircuitBreaker {
    inner: Mutex<TrackerInner>,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::with_policy(DEFAULT_FAILURE_THRESHOLD, DEFAULT_CIRCUIT_COOLDOWN)
    }
}

impl CircuitBreaker {
    pub fn with_cooldown(cooldown: Duration) -> Self {
        Self::with_policy(1, cooldown)
    }

    pub fn with_policy(failure_threshold: u32, cooldown: Duration) -> Self {
        Self {
            inner: Mutex::new(TrackerInner {
                state: CircuitState::Closed,
                consecutive_failures: 0,
                failure_threshold: failure_threshold.max(1),
                cooldown,
            }),
        }
    }

    pub fn should_bypass_primary(&self, now: Instant) -> bool {
        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };
        match guard.state {
            CircuitState::Closed | CircuitState::HalfOpen => false,
            CircuitState::Open { opened_at } => {
                if now.duration_since(opened_at) >= guard.cooldown {
                    guard.state = CircuitState::HalfOpen;
                    false
                } else {
                    true
                }
            }
        }
    }

    pub fn record_success(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.state = CircuitState::Closed;
            guard.consecutive_failures = 0;
        }
    }

    pub fn record_failure(&self, now: Instant) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.consecutive_failures = guard.consecutive_failures.saturating_add(1);
            if guard.consecutive_failures >= guard.failure_threshold
                || matches!(guard.state, CircuitState::HalfOpen)
            {
                guard.state = CircuitState::Open { opened_at: now };
            }
        }
    }

    pub fn reset(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.state = CircuitState::Closed;
            guard.consecutive_failures = 0;
        }
    }

    pub fn state_snapshot(&self) -> CircuitStateSnapshot {
        match self
            .inner
            .lock()
            .map(|g| g.state)
            .unwrap_or(CircuitState::Closed)
        {
            CircuitState::Closed => CircuitStateSnapshot::Closed,
            CircuitState::Open { .. } => CircuitStateSnapshot::Open,
            CircuitState::HalfOpen => CircuitStateSnapshot::HalfOpen,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_opens_on_failure_and_recovers_after_cooldown() {
        let cb = CircuitBreaker::with_cooldown(Duration::from_secs(30));
        let t0 = Instant::now();

        assert!(!cb.should_bypass_primary(t0));
        cb.record_failure(t0);
        assert_eq!(cb.state_snapshot(), CircuitStateSnapshot::Open);
        assert!(cb.should_bypass_primary(t0 + Duration::from_secs(10)));

        // After cooldown -> transitions to HalfOpen and permits a single probe.
        assert!(!cb.should_bypass_primary(t0 + Duration::from_secs(31)));
        assert_eq!(cb.state_snapshot(), CircuitStateSnapshot::HalfOpen);

        cb.record_success();
        assert_eq!(cb.state_snapshot(), CircuitStateSnapshot::Closed);
    }
}
