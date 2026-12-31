use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

const TARGET_SAMPLE_RATE: u32 = 16_000;
const RESAMPLER_CHUNK_FRAMES: usize = 512;

/// Downmix multi-channel audio to mono and linearly resample to 16,000 Hz for stateless helpers/tests.
pub fn downsample_to_16k_mono(interleaved: &[f32], src_rate: u32, channels: u16) -> Vec<f32> {
    if interleaved.is_empty() || src_rate == 0 || channels == 0 {
        return Vec::new();
    }

    let ch = channels as usize;
    let frame_count = interleaved.len() / ch;
    if frame_count == 0 {
        return Vec::new();
    }

    let mut mono = Vec::with_capacity(frame_count);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / ch as f32);
    }

    if src_rate == TARGET_SAMPLE_RATE {
        return mono;
    }

    let ratio = src_rate as f64 / TARGET_SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono[idx];
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }

    out
}

/// Anti-aliased stateful 16 kHz mono resampler powered by `rubato::SincFixedIn` with
/// zero steady-state allocations and gentle RMS auto-gain + soft peak limiting.
pub struct Streaming16kResampler {
    src_rate: u32,
    channels: usize,
    sinc: Option<SincFixedIn<f32>>,
    pending_mono: Vec<f32>,
    in_buf: Vec<Vec<f32>>,
    out_buf: Vec<Vec<f32>>,
    max_auto_gain: f32,
    smoothed_gain: f32,
}

impl Streaming16kResampler {
    /// Create a stateful resampler targeting 16 kHz mono PCM.
    /// Set `max_auto_gain` > 1.0 (e.g., `4.0` for loopback or `2.0` for mic) to safely lift quiet speech.
    pub fn new(src_rate: u32, channels: u16, max_auto_gain: f32) -> Self {
        let ch = (channels as usize).max(1);
        let max_gain = max_auto_gain.clamp(1.0, 6.0);
        if src_rate == 0 || src_rate == TARGET_SAMPLE_RATE {
            return Self {
                src_rate: src_rate.max(1),
                channels: ch,
                sinc: None,
                pending_mono: Vec::with_capacity(2048),
                in_buf: Vec::new(),
                out_buf: Vec::new(),
                max_auto_gain: max_gain,
                smoothed_gain: 1.0,
            };
        }

        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.92,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = TARGET_SAMPLE_RATE as f64 / src_rate as f64;
        let sinc = SincFixedIn::<f32>::new(ratio, 1.0, params, RESAMPLER_CHUNK_FRAMES, 1).ok();
        let (in_buf, out_buf) = match sinc.as_ref() {
            Some(r) => (r.input_buffer_allocate(true), r.output_buffer_allocate(true)),
            None => (Vec::new(), Vec::new()),
        };

        Self {
            src_rate,
            channels: ch,
            sinc,
            pending_mono: Vec::with_capacity(RESAMPLER_CHUNK_FRAMES * 4),
            in_buf,
            out_buf,
            max_auto_gain: max_gain,
            smoothed_gain: 1.0,
        }
    }

    /// Push interleaved multi-channel PCM samples and receive resampled, gain-leveled 16 kHz mono output.
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> Vec<f32> {
        if interleaved.is_empty() {
            return Vec::new();
        }

        let ch = self.channels;
        for frame in interleaved.chunks_exact(ch) {
            let sum: f32 = frame.iter().copied().sum();
            self.pending_mono.push(sum / ch as f32);
        }

        let mut out = if self.src_rate == TARGET_SAMPLE_RATE {
            std::mem::take(&mut self.pending_mono)
        } else if let Some(ref mut sinc) = self.sinc {
            let mut produced = Vec::with_capacity(self.pending_mono.len());
            loop {
                let needed = sinc.input_frames_next();
                if self.pending_mono.len() < needed {
                    break;
                }
                self.in_buf[0][..needed].copy_from_slice(&self.pending_mono[..needed]);
                self.pending_mono.drain(..needed);
                if let Ok((_, out_frames)) =
                    sinc.process_into_buffer(&self.in_buf, &mut self.out_buf, None)
                {
                    produced.extend_from_slice(&self.out_buf[0][..out_frames]);
                }
            }
            produced
        } else {
            let mono = std::mem::take(&mut self.pending_mono);
            downsample_to_16k_mono(&mono, self.src_rate, 1)
        };

        self.apply_auto_gain_and_limiter(&mut out);
        out
    }

    /// Flush remaining buffered source frames cleanly when stopping or switching devices.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.pending_mono.is_empty() {
            return Vec::new();
        }
        let mut out = if self.src_rate == TARGET_SAMPLE_RATE {
            std::mem::take(&mut self.pending_mono)
        } else if let Some(ref mut sinc) = self.sinc {
            let rem = std::mem::take(&mut self.pending_mono);
            let mut produced = Vec::new();
            let in_slice = [rem];
            if let Ok(chunks) = sinc.process_partial(Some(&in_slice), None) {
                if let Some(ch0) = chunks.into_iter().next() {
                    produced = ch0;
                }
            }
            produced
        } else {
            let rem = std::mem::take(&mut self.pending_mono);
            downsample_to_16k_mono(&rem, self.src_rate, 1)
        };

        self.apply_auto_gain_and_limiter(&mut out);
        out
    }

    fn apply_auto_gain_and_limiter(&mut self, samples: &mut [f32]) {
        if samples.is_empty() || self.max_auto_gain <= 1.0 {
            return;
        }
        let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / samples.len() as f32).sqrt();
        let peak = samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));

        // Only lift genuine quiet speech above digital noise floor (>= 0.0012 RMS);
        // keep background silence untouched at 1.0x gain.
        let desired_gain = if (0.0012..0.065).contains(&rms) {
            (0.065 / rms).clamp(1.0, self.max_auto_gain)
        } else {
            1.0
        };
        let alpha = if desired_gain > self.smoothed_gain {
            0.22
        } else {
            0.10
        };
        self.smoothed_gain = self.smoothed_gain * (1.0 - alpha) + desired_gain * alpha;

        // Prevent hard digital clipping on transient peaks.
        let safe_gain = if peak * self.smoothed_gain > 0.94 && peak > 1e-6 {
            (0.94 / peak).min(self.smoothed_gain)
        } else {
            self.smoothed_gain
        };

        if (safe_gain - 1.0).abs() < 0.02 {
            return;
        }
        for s in samples.iter_mut() {
            *s = (*s * safe_gain).clamp(-0.98, 0.98);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmixes_stereo_and_resamples_48k_to_16k() {
        let mut stereo = Vec::with_capacity(480 * 2);
        for _ in 0..480 {
            stereo.push(0.5);
            stereo.push(-0.1);
        }
        let out = downsample_to_16k_mono(&stereo, 48_000, 2);
        assert_eq!(out.len(), 160);
        for sample in out {
            assert!((sample - 0.2).abs() < 1e-5);
        }
    }

    #[test]
    fn preserves_16k_mono_identity() {
        let input = vec![0.1, -0.2, 0.3, 0.0];
        let out = downsample_to_16k_mono(&input, 16_000, 1);
        assert_eq!(out, input);
    }

    #[test]
    fn streaming_rubato_resampler_converts_44k1_and_96k_stereo_to_16k() {
        for src_rate in [44_100u32, 48_000u32, 96_000u32] {
            let mut r = Streaming16kResampler::new(src_rate, 2, 1.0);
            let total_frames = src_rate as usize;
            let mut stereo = Vec::with_capacity(total_frames * 2);
            for i in 0..total_frames {
                let v = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / src_rate as f32)
                    .sin()
                    * 0.25;
                stereo.push(v);
                stereo.push(v);
            }

            let mut out = Vec::new();
            for chunk in stereo.chunks(960 * 2) {
                out.extend_from_slice(&r.push_interleaved(chunk));
            }
            out.extend_from_slice(&r.flush());

            assert!(
                out.len() >= 15_000 && out.len() <= 16_500,
                "unexpected 16k output length {} for src_rate {}",
                out.len(),
                src_rate
            );
            assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 0.99));
        }
    }

    #[test]
    fn auto_gain_lifts_quiet_speech_but_spares_silence() {
        let mut r = Streaming16kResampler::new(16_000, 1, 4.0);
        let silence = vec![0.0002f32; 1600];
        let sil_out = r.push_interleaved(&silence);
        assert!(sil_out.iter().all(|&s| s.abs() < 0.0005));

        let quiet_speech: Vec<f32> = (0..3200)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.01)
            .collect();
        let lifted = r.push_interleaved(&quiet_speech);
        let in_rms = (quiet_speech.iter().map(|s| s * s).sum::<f32>()
            / quiet_speech.len() as f32)
            .sqrt();
        let out_rms = (lifted.iter().map(|s| s * s).sum::<f32>() / lifted.len() as f32).sqrt();
        assert!(
            out_rms > in_rms * 1.2,
            "expected RMS lift: in={in_rms} out={out_rms}"
        );
    }
}
