//! Feature-gated (`raw-recorder`) 16 kHz mono PCM16 WAV session recorder storing captured
//! buffers directly in the bounded `RamAttachmentStore` without touching OS temp directories.

use crate::audio::mic_guard::MicUsageKind;
use crate::audio::resampler::Streaming16kResampler;
use crate::audio::ring_capture::{drain_ring_frames, spawn_lockfree_stream, LockFreeAudioStream};
use crate::audio::wav::encode_wav_16khz_mono;
use crate::ram_store::{global_ram_store, RamArtifactMetadata};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::StreamConfig;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
use tokio::sync::mpsc;

pub const DEFAULT_RAW_AUDIO_MAX_SECS: u64 = 300; // 5 minutes = ~9.6 MB @ 16 kHz mono PCM16 WAV

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RawAudioStateEvent {
    pub recording: bool,
    pub elapsed_sec: u64,
    pub include_mic: bool,
}

#[derive(Debug, Clone)]
pub struct RecordedRawAudio {
    pub wav_bytes: Vec<u8>,
    pub duration_ms: u64,
    pub has_mic: bool,
}

pub struct RawAudioRecorder {
    active: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
    worker: Mutex<Option<std::thread::JoinHandle<Result<RecordedRawAudio, String>>>>,
}

impl Default for RawAudioRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawAudioRecorder {
    pub fn new() -> Self {
        Self {
            active: Arc::new(AtomicBool::new(false)),
            cancelled: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        }
    }

    pub fn is_recording(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn start(
        &self,
        app: AppHandle,
        preferred_device: Option<String>,
        include_mic: bool,
        auto_stop_tx: mpsc::UnboundedSender<()>,
    ) -> Result<(), String> {
        if self.active.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.cancelled.store(false, Ordering::SeqCst);

        let active = Arc::clone(&self.active);
        let cancelled = Arc::clone(&self.cancelled);
        let app_clone = app.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        let handle = std::thread::spawn(move || -> Result<RecordedRawAudio, String> {
            let host = cpal::default_host();
            let mut active_streams: Vec<LockFreeAudioStream> = Vec::new();
            #[cfg(target_os = "windows")]
            let mut native_loopback_opt: Option<crate::audio::wasapi_loopback::NativeLoopbackStream> =
                None;
            let started_at = Instant::now();

            struct ConsumerTap {
                cons: rtrb::Consumer<f32>,
                resampler: Streaming16kResampler,
                channels: u16,
                scratch: Vec<f32>,
            }

            let mut lb_tap: Option<ConsumerTap> = None;
            #[cfg(target_os = "windows")]
            {
                let broken = Arc::new(AtomicBool::new(false));
                match crate::audio::wasapi_loopback::spawn_wasapi_loopback_polling(
                    preferred_device.as_deref(),
                    &broken,
                ) {
                    Ok((native, cons, _dev_name, sr, ch)) => {
                        native_loopback_opt = Some(native);
                        lb_tap = Some(ConsumerTap {
                            cons,
                            resampler: Streaming16kResampler::new(sr, ch, 4.0),
                            channels: ch,
                            scratch: Vec::with_capacity(8192),
                        });
                    }
                    Err(e) => {
                        crate::logging::log_warn(
                            "raw-audio",
                            &format!(
                                "Native polling WASAPI loopback failed ({e}); falling back to cpal"
                            ),
                        );
                    }
                }
            }
            if lb_tap.is_none() {
                let out_device = if let Some(ref target) = preferred_device {
                    host.output_devices()
                        .ok()
                        .and_then(|mut list| {
                            list.find(|d| d.name().ok().as_deref() == Some(target))
                        })
                        .or_else(|| host.default_output_device())
                } else {
                    host.default_output_device()
                };
                if let Some(dev) = out_device {
                    if let Ok(cfg) = dev.default_output_config() {
                        let fmt = cfg.sample_format();
                        let sc: StreamConfig = cfg.into();
                        let cap = (sc.sample_rate.0 as usize) * (sc.channels as usize).max(1) * 3;
                        if let Ok((stream, cons)) =
                            spawn_lockfree_stream(&dev, &sc, fmt, cap, None, |err| {
                                crate::logging::log_warn(
                                    "raw-audio",
                                    &format!("Raw loopback stream warning: {err}"),
                                );
                            })
                        {
                            active_streams.push(stream);
                            lb_tap = Some(ConsumerTap {
                                cons,
                                resampler: Streaming16kResampler::new(
                                    sc.sample_rate.0,
                                    sc.channels,
                                    4.0,
                                ),
                                channels: sc.channels,
                                scratch: Vec::with_capacity(8192),
                            });
                        }
                    }
                }
            }

            let mut has_mic = false;
            let mut mic_tap: Option<ConsumerTap> = None;
            if crate::audio::mic_guard::should_open_mic_stream(
                include_mic,
                active.load(Ordering::SeqCst),
                cancelled.load(Ordering::SeqCst),
            ) {
                if let Some(dev) = host.default_input_device() {
                    if let Ok(cfg) = dev.default_input_config() {
                        let fmt = cfg.sample_format();
                        let sc: StreamConfig = cfg.into();
                        let cap = (sc.sample_rate.0 as usize) * (sc.channels as usize).max(1) * 3;
                        if let Ok((stream, cons)) = spawn_lockfree_stream(
                            &dev,
                            &sc,
                            fmt,
                            cap,
                            Some(MicUsageKind::RawWavMic),
                            |err| {
                                crate::logging::log_warn(
                                    "raw-audio",
                                    &format!("Raw mic stream warning: {err}"),
                                );
                            },
                        ) {
                            active_streams.push(stream);
                            has_mic = true;
                            mic_tap = Some(ConsumerTap {
                                cons,
                                resampler: Streaming16kResampler::new(
                                    sc.sample_rate.0,
                                    sc.channels,
                                    2.0,
                                ),
                                channels: sc.channels,
                                scratch: Vec::with_capacity(8192),
                            });
                        }
                    }
                }
            }

            #[cfg(target_os = "windows")]
            let has_any_stream = !active_streams.is_empty() || native_loopback_opt.is_some();
            #[cfg(not(target_os = "windows"))]
            let has_any_stream = !active_streams.is_empty();
            if !has_any_stream {
                let msg = "No audio output or microphone device found for WAV capture.".to_string();
                active.store(false, Ordering::SeqCst);
                let _ = ready_tx.send(Err(msg.clone()));
                return Err(msg);
            }

            let _ = app_clone.emit(
                "raw-audio:state",
                RawAudioStateEvent {
                    recording: true,
                    elapsed_sec: 0,
                    include_mic: has_mic,
                },
            );
            let _ = ready_tx.send(Ok(()));

            let mut loopback_buf: Vec<f32> = Vec::with_capacity(16_000 * 15);
            let mut mic_buf: Vec<f32> = Vec::with_capacity(16_000 * 15);
            let mut last_tick_sec = 0u64;

            while active.load(Ordering::SeqCst) {
                let now = Instant::now();
                if let Some(tap) = lb_tap.as_mut() {
                    if drain_ring_frames(&mut tap.cons, &mut tap.scratch, tap.channels) {
                        let mono = tap.resampler.push_interleaved(&tap.scratch);
                        align_append(&mut loopback_buf, &mono, started_at, now);
                    }
                }
                if let Some(tap) = mic_tap.as_mut() {
                    if drain_ring_frames(&mut tap.cons, &mut tap.scratch, tap.channels) {
                        let mono = tap.resampler.push_interleaved(&tap.scratch);
                        align_append(&mut mic_buf, &mono, started_at, now);
                    }
                }

                let elapsed_sec = started_at.elapsed().as_secs();
                if elapsed_sec != last_tick_sec {
                    last_tick_sec = elapsed_sec;
                    let _ = app_clone.emit(
                        "raw-audio:state",
                        RawAudioStateEvent {
                            recording: true,
                            elapsed_sec,
                            include_mic: has_mic,
                        },
                    );
                }

                if elapsed_sec >= DEFAULT_RAW_AUDIO_MAX_SECS {
                    let _ = auto_stop_tx.send(());
                    break;
                }

                std::thread::sleep(Duration::from_millis(15));
            }

            #[cfg(target_os = "windows")]
            drop(native_loopback_opt.take());
            drop(active_streams);
            let flush_at = Instant::now();
            if let Some(tap) = lb_tap.as_mut() {
                if drain_ring_frames(&mut tap.cons, &mut tap.scratch, tap.channels) {
                    let mono = tap.resampler.push_interleaved(&tap.scratch);
                    align_append(&mut loopback_buf, &mono, started_at, flush_at);
                }
                let rem = tap.resampler.flush();
                align_append(&mut loopback_buf, &rem, started_at, flush_at);
            }
            if let Some(tap) = mic_tap.as_mut() {
                if drain_ring_frames(&mut tap.cons, &mut tap.scratch, tap.channels) {
                    let mono = tap.resampler.push_interleaved(&tap.scratch);
                    align_append(&mut mic_buf, &mono, started_at, flush_at);
                }
                let rem = tap.resampler.flush();
                align_append(&mut mic_buf, &rem, started_at, flush_at);
            }

            let _ = app_clone.emit(
                "raw-audio:state",
                RawAudioStateEvent {
                    recording: false,
                    elapsed_sec: 0,
                    include_mic: has_mic,
                },
            );

            if cancelled.load(Ordering::SeqCst) {
                return Err("CANCELLED".to_string());
            }

            let duration_ms = (started_at.elapsed().as_millis() as u64).max(200);
            let max_len = loopback_buf.len().max(mic_buf.len());
            if max_len < 800 {
                return Err("Captured audio clip was too short or silent.".to_string());
            }

            let mut mixed = Vec::with_capacity(max_len);
            for i in 0..max_len {
                let lb = loopback_buf.get(i).copied().unwrap_or(0.0);
                let mc = mic_buf.get(i).copied().unwrap_or(0.0);
                mixed.push((lb + mc).clamp(-1.0, 1.0));
            }

            let wav_bytes = encode_wav_16khz_mono(&mixed);

            Ok(RecordedRawAudio {
                wav_bytes,
                duration_ms,
                has_mic,
            })
        });

        match ready_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(())) => {
                if let Ok(mut guard) = self.worker.lock() {
                    *guard = Some(handle);
                }
                Ok(())
            }
            Ok(Err(err)) => {
                self.active.store(false, Ordering::SeqCst);
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                self.cancelled.store(true, Ordering::SeqCst);
                self.active.store(false, Ordering::SeqCst);
                Err("Timed out initializing raw WAV recorder.".to_string())
            }
        }
    }

    pub fn stop_and_collect(&self, app: &AppHandle) -> Result<RecordedRawAudio, String> {
        self.active.store(false, Ordering::SeqCst);
        let _ = app.emit(
            "raw-audio:state",
            RawAudioStateEvent {
                recording: false,
                elapsed_sec: 0,
                include_mic: true,
            },
        );
        let handle = self
            .worker
            .lock()
            .map_err(|_| "Raw audio recorder lock poisoned".to_string())?
            .take()
            .ok_or_else(|| "ALREADY_STOPPED".to_string())?;

        handle
            .join()
            .map_err(|_| "Raw WAV capture worker exited unexpectedly.".to_string())?
    }

    pub fn cancel(&self, app: &AppHandle) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
        let _ = app.emit(
            "raw-audio:state",
            RawAudioStateEvent {
                recording: false,
                elapsed_sec: 0,
                include_mic: true,
            },
        );
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

fn align_append(buf: &mut Vec<f32>, chunk: &[f32], started_at: Instant, arrival: Instant) {
    if chunk.is_empty() {
        return;
    }
    const TARGET_SR: f64 = 16_000.0;
    const MAX_SAMPLES: usize = 16_000 * (DEFAULT_RAW_AUDIO_MAX_SECS as usize);
    let elapsed_s = arrival.saturating_duration_since(started_at).as_secs_f64();
    let expected_end = (elapsed_s * TARGET_SR).round() as usize;
    let target_start = expected_end.saturating_sub(chunk.len());
    if target_start > buf.len() && (target_start - buf.len()) > 640 && target_start <= MAX_SAMPLES {
        buf.resize(target_start, 0.0);
    }
    if buf.len() < MAX_SAMPLES {
        let take = chunk.len().min(MAX_SAMPLES - buf.len());
        buf.extend_from_slice(&chunk[..take]);
    }
}

/// Store raw WAV audio inside the bounded in-memory RAM buffer store (`mem://audio/...`).
pub fn save_raw_audio_in_ram(audio: &RecordedRawAudio) -> Result<RamArtifactMetadata, String> {
    global_ram_store().insert_bytes(
        "audio",
        "wav",
        "audio/wav",
        "raw_audio",
        audio.wav_bytes.clone(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_raw_wav_into_ram_store_without_disk_artifacts() {
        let wav = encode_wav_16khz_mono(&vec![0.1; 1600]);
        let rec = RecordedRawAudio {
            wav_bytes: wav.clone(),
            duration_ms: 100,
            has_mic: true,
        };
        let meta = save_raw_audio_in_ram(&rec).unwrap();
        assert_eq!(meta.category, "audio");
        assert_eq!(meta.mime_type, "audio/wav");
        assert!(meta.uri.starts_with(crate::ram_store::MEM_URI_PREFIX));
        assert_eq!(meta.size_bytes as usize, wav.len());
        assert!(global_ram_store().remove_and_zeroize(&meta.uri));
    }
}
