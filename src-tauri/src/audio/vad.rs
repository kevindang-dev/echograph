use std::collections::VecDeque;
use std::time::Instant;

const SAMPLE_RATE: usize = 16_000;
const FRAME_SAMPLES: usize = 320; // 20ms per frame at 16 kHz
const PRE_ROLL_FRAMES: usize = 25; // 500ms pre-roll so word onsets are preserved
const MIN_SPEECH_MS: u64 = 300;
const SHORT_BREATH_PAUSE_MS: u64 = 300;
const MAX_UTTERANCE_MS: u64 = 20_000;
const PROGRESSIVE_CHUNK_SAMPLES: usize = SAMPLE_RATE * 45 / 10; // 4.5s continuous speech
const PROGRESSIVE_OVERLAP_SAMPLES: usize = SAMPLE_RATE * 3 / 10; // 300ms overlap

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub rms_threshold: f32,
    pub silence_hangover_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            rms_threshold: 0.006,
            silence_hangover_ms: 500,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VadUtterance {
    pub samples: Vec<f32>,
    pub vad_end_at: Instant,
}

#[derive(Debug, Clone)]
pub struct VadStepOutput {
    pub completed: Vec<VadUtterance>,
    pub progressive_previews: Vec<Vec<f32>>,
    pub latest_rms: f32,
}

/// Adaptive RMS Voice Activity Detector with 500ms pre-roll ring buffer,
/// short-breath vs end-of-utterance differentiation, Audio Sanity Gate, and 4.5s progressive chunks.
pub struct VadProcessor {
    config: VadConfig,
    pending_samples: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    speech_buffer: Vec<f32>,
    last_preview_end: usize,
    in_speech: bool,
    speech_ms: u64,
    silence_ms: u64,
    noise_floor: f32,
}

impl VadProcessor {
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            pending_samples: Vec::with_capacity(FRAME_SAMPLES * 2),
            pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES + 1),
            speech_buffer: Vec::new(),
            last_preview_end: 0,
            in_speech: false,
            speech_ms: 0,
            silence_ms: 0,
            noise_floor: 0.004,
        }
    }

    pub fn update_config(&mut self, config: VadConfig) {
        self.config = config;
    }

    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Feed 16 kHz mono PCM samples. Returns completed utterances, progressive previews, and latest RMS.
    pub fn push_samples_detailed(&mut self, samples: &[f32]) -> VadStepOutput {
        self.pending_samples.extend_from_slice(samples);
        let mut completed = Vec::new();
        let mut progressive_previews = Vec::new();
        let mut latest_rms = 0.0f32;

        // Enforce at least SHORT_BREATH_PAUSE_MS (300ms) so brief pauses do not split phrases.
        let effective_hangover_ms = self.config.silence_hangover_ms.max(SHORT_BREATH_PAUSE_MS);

        while self.pending_samples.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending_samples.drain(..FRAME_SAMPLES).collect();
            let rms = compute_rms(&frame);
            latest_rms = rms;

            let dynamic_threshold = self.config.rms_threshold.max(self.noise_floor * 2.4);
            let is_voice = rms >= dynamic_threshold;

            if !self.in_speech {
                if is_voice {
                    self.in_speech = true;
                    self.speech_ms = 20;
                    self.silence_ms = 0;
                    self.last_preview_end = 0;
                    for pre in self.pre_roll.drain(..) {
                        self.speech_buffer.extend_from_slice(&pre);
                    }
                    self.speech_buffer.extend_from_slice(&frame);
                } else {
                    self.noise_floor = (self.noise_floor * 0.96 + rms * 0.04).clamp(0.001, 0.025);
                    if self.pre_roll.len() >= PRE_ROLL_FRAMES {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back(frame);
                }
            } else {
                self.speech_buffer.extend_from_slice(&frame);
                if is_voice {
                    self.speech_ms += 20;
                    self.silence_ms = 0;
                } else {
                    self.silence_ms += 20;
                }

                // Emit progressive chunked preview with 300ms overlap during continuous speech (>4.5s).
                let new_samples = self
                    .speech_buffer
                    .len()
                    .saturating_sub(self.last_preview_end);
                if new_samples >= PROGRESSIVE_CHUNK_SAMPLES
                    && self.silence_ms < SHORT_BREATH_PAUSE_MS
                {
                    let start_idx = self
                        .last_preview_end
                        .saturating_sub(PROGRESSIVE_OVERLAP_SAMPLES);
                    let chunk = self.speech_buffer[start_idx..].to_vec();
                    if passes_audio_sanity_gate(&chunk).passed {
                        progressive_previews.push(chunk);
                    }
                    self.last_preview_end = self.speech_buffer.len();
                }

                let total_ms = (self.speech_buffer.len() as u64 * 1000) / SAMPLE_RATE as u64;
                let end_by_silence = self.silence_ms >= effective_hangover_ms;
                let end_by_cap = total_ms >= MAX_UTTERANCE_MS;

                if end_by_silence || end_by_cap {
                    if self.speech_ms >= MIN_SPEECH_MS
                        && passes_audio_sanity_gate(&self.speech_buffer).passed
                    {
                        completed.push(VadUtterance {
                            samples: std::mem::take(&mut self.speech_buffer),
                            vad_end_at: Instant::now(),
                        });
                    } else {
                        self.speech_buffer.clear();
                    }
                    self.in_speech = false;
                    self.speech_ms = 0;
                    self.silence_ms = 0;
                    self.last_preview_end = 0;
                    self.pre_roll.clear();
                }
            }
        }

        VadStepOutput {
            completed,
            progressive_previews,
            latest_rms,
        }
    }

    pub fn push_samples(&mut self, samples: &[f32]) -> (Vec<Vec<f32>>, f32) {
        let out = self.push_samples_detailed(samples);
        (
            out.completed.into_iter().map(|u| u.samples).collect(),
            out.latest_rms,
        )
    }

    /// Force flush any buffered speech (e.g., when the user stops capture cleanly).
    pub fn flush(&mut self) -> Option<VadUtterance> {
        if self.in_speech
            && self.speech_ms >= MIN_SPEECH_MS
            && !self.speech_buffer.is_empty()
            && passes_audio_sanity_gate(&self.speech_buffer).passed
        {
            let samples = std::mem::take(&mut self.speech_buffer);
            self.in_speech = false;
            self.speech_ms = 0;
            self.silence_ms = 0;
            self.last_preview_end = 0;
            self.pre_roll.clear();
            Some(VadUtterance {
                samples,
                vad_end_at: Instant::now(),
            })
        } else {
            self.reset();
            None
        }
    }

    pub fn reset(&mut self) {
        self.pending_samples.clear();
        self.pre_roll.clear();
        self.speech_buffer.clear();
        self.last_preview_end = 0;
        self.in_speech = false;
        self.speech_ms = 0;
        self.silence_ms = 0;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioSanityResult {
    pub passed: bool,
    pub ac_rms: f32,
    pub ac_peak: f32,
    pub reason: &'static str,
}

/// Reject silent, empty, non-finite, or flat DC-offset audio buffers before STT
/// so speech recognition models do not hallucinate text on silence.
pub fn passes_audio_sanity_gate(samples: &[f32]) -> AudioSanityResult {
    if samples.len() < 1600 {
        return AudioSanityResult {
            passed: false,
            ac_rms: 0.0,
            ac_peak: 0.0,
            reason: "audio_too_short",
        };
    }

    let mut sum = 0.0f64;
    for &s in samples {
        if !s.is_finite() {
            return AudioSanityResult {
                passed: false,
                ac_rms: 0.0,
                ac_peak: 0.0,
                reason: "non_finite_samples",
            };
        }
        sum += s as f64;
    }

    let mean = sum / samples.len() as f64;
    let mut sq_sum = 0.0f64;
    let mut ac_peak = 0.0f32;
    for &s in samples {
        let centered = (s as f64 - mean) as f32;
        sq_sum += (centered as f64) * (centered as f64);
        ac_peak = ac_peak.max(centered.abs());
    }
    let ac_rms = (sq_sum / samples.len() as f64).sqrt() as f32;

    if ac_rms < 0.00085 || ac_peak < 0.003 {
        return AudioSanityResult {
            passed: false,
            ac_rms,
            ac_peak,
            reason: "silence_or_flat_dc",
        };
    }

    AudioSanityResult {
        passed: true,
        ac_rms,
        ac_peak,
        reason: "ok",
    }
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Trim excessive leading/trailing silence from a recorded clip and compact long internal pauses
/// (>1.5s) down to 1.5s so STT stays fast without losing spoken content.
pub fn trim_manual_recording_silence(samples: &[f32], rms_threshold: f32) -> Option<Vec<f32>> {
    if samples.len() < FRAME_SAMPLES {
        return None;
    }

    let frames: Vec<&[f32]> = samples
        .as_chunks::<FRAME_SAMPLES>()
        .0
        .iter()
        .map(|chunk| chunk.as_slice())
        .collect();
    if frames.is_empty() {
        return None;
    }

    let primary_thresh = rms_threshold.clamp(0.0012, 0.0025);
    let mut threshold = primary_thresh;
    let mut active_flags = Vec::with_capacity(frames.len());
    let mut active_count: usize = 0;
    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;

    for (idx, frame) in frames.iter().enumerate() {
        let is_voice = compute_rms(frame) >= threshold;
        active_flags.push(is_voice);
        if is_voice {
            active_count += 1;
            if first_active.is_none() {
                first_active = Some(idx);
            }
            last_active = Some(idx);
        }
    }

    let mut min_frames = 10usize;
    if active_count < min_frames {
        threshold = 0.0008;
        min_frames = 6;
        active_flags.clear();
        active_count = 0;
        first_active = None;
        last_active = None;
        for (idx, frame) in frames.iter().enumerate() {
            let is_voice = compute_rms(frame) >= threshold;
            active_flags.push(is_voice);
            if is_voice {
                active_count += 1;
                if first_active.is_none() {
                    first_active = Some(idx);
                }
                last_active = Some(idx);
            }
        }
    }

    let (Some(first), Some(last)) = (first_active, last_active) else {
        return None;
    };
    if active_count < min_frames {
        return None;
    }

    let start_frame = first.saturating_sub(PRE_ROLL_FRAMES);
    let end_frame = (last + 1 + 12).min(frames.len());

    const MAX_INTERNAL_SILENCE_FRAMES: usize = 75;

    let mut out = Vec::with_capacity((end_frame - start_frame) * FRAME_SAMPLES);
    let mut silent_run: usize = 0;

    for idx in start_frame..end_frame {
        if active_flags[idx] {
            silent_run = 0;
            out.extend_from_slice(frames[idx]);
        } else {
            silent_run += 1;
            if silent_run <= MAX_INTERNAL_SILENCE_FRAMES {
                out.extend_from_slice(frames[idx]);
            }
        }
    }

    if out.len() < FRAME_SAMPLES * 12 {
        None
    } else {
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silence(ms: usize) -> Vec<f32> {
        vec![0.0; ms * 16]
    }

    fn tone(ms: usize, amp: f32) -> Vec<f32> {
        (0..ms * 16)
            .map(|i| amp * ((i as f32) * 0.15).sin())
            .collect()
    }

    #[test]
    fn defaults_to_500ms_hangover_for_fast_turn_detection() {
        let cfg = VadConfig::default();
        assert_eq!(cfg.silence_hangover_ms, 500);
    }

    #[test]
    fn ignores_short_breath_pause_under_300ms_and_emits_after_500ms_hangover() {
        let mut vad = VadProcessor::new(VadConfig {
            rms_threshold: 0.015,
            silence_hangover_ms: 500,
        });

        let _ = vad.push_samples(&silence(300));
        let _ = vad.push_samples(&tone(500, 0.2));
        let (chunks, _) = vad.push_samples(&silence(240));
        assert!(chunks.is_empty());
        assert!(vad.is_in_speech());

        let (chunks, _) = vad.push_samples(&tone(400, 0.2));
        assert!(chunks.is_empty());

        let (chunks, _) = vad.push_samples(&silence(520));
        assert_eq!(chunks.len(), 1);
        assert!(!vad.is_in_speech());
        assert!(chunks[0].len() >= 1400 * 16);
    }

    #[test]
    fn emits_progressive_preview_with_300ms_overlap_during_long_speech() {
        let mut vad = VadProcessor::new(VadConfig {
            rms_threshold: 0.015,
            silence_hangover_ms: 500,
        });

        let out1 = vad.push_samples_detailed(&tone(4600, 0.2));
        assert!(out1.completed.is_empty());
        assert_eq!(out1.progressive_previews.len(), 1);

        let out2 = vad.push_samples_detailed(&tone(4600, 0.2));
        assert_eq!(out2.progressive_previews.len(), 1);
        assert!(
            out2.progressive_previews[0].len()
                >= PROGRESSIVE_CHUNK_SAMPLES + PROGRESSIVE_OVERLAP_SAMPLES
        );
    }

    #[test]
    fn rejects_transient_click_shorter_than_min_speech() {
        let mut vad = VadProcessor::new(VadConfig {
            rms_threshold: 0.015,
            silence_hangover_ms: 500,
        });

        let _ = vad.push_samples(&tone(100, 0.25));
        let (chunks, _) = vad.push_samples(&silence(600));
        assert!(chunks.is_empty());
    }

    #[test]
    fn manual_trim_returns_none_for_pure_silence() {
        let buf = silence(3000);
        assert!(trim_manual_recording_silence(&buf, 0.006).is_none());
    }

    #[test]
    fn manual_trim_strips_long_edges_and_compacts_long_internal_pause() {
        let mut buf = Vec::new();
        buf.extend(silence(2000));
        buf.extend(tone(600, 0.2));
        buf.extend(silence(4000));
        buf.extend(tone(600, 0.2));
        buf.extend(silence(2000));

        let trimmed = trim_manual_recording_silence(&buf, 0.01).expect("should keep speech");
        assert!(trimmed.len() >= 1400 * 16);
        assert!(trimmed.len() <= 3500 * 16);
    }

    #[test]
    fn audio_sanity_gate_rejects_silence_dc_and_short_bursts() {
        assert!(!passes_audio_sanity_gate(&silence(50)).passed);
        assert!(!passes_audio_sanity_gate(&silence(1000)).passed);
        let flat_dc = vec![0.25f32; 8000];
        let dc_res = passes_audio_sanity_gate(&flat_dc);
        assert!(!dc_res.passed);
        assert_eq!(dc_res.reason, "silence_or_flat_dc");

        let real_voice = tone(500, 0.02);
        let ok_res = passes_audio_sanity_gate(&real_voice);
        assert!(ok_res.passed);
        assert_eq!(ok_res.reason, "ok");
    }
}
