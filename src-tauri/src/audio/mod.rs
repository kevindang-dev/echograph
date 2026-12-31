//! `AudioGraphHost`: real-time desktop audio capture, wait-free SPSC ring buffering,
//! anti-aliased 16 kHz resampling, adaptive RMS VAD, and automatic COM device rebind.

pub mod device_watcher;
pub mod dual_channel_adapter;
pub mod mic_guard;
#[cfg(feature = "raw-recorder")]
pub mod raw_recorder;
pub mod resampler;
pub mod ring_capture;
pub mod vad;
pub mod wasapi_loopback;
pub mod wav;

#[cfg(feature = "raw-recorder")]
pub use raw_recorder::{save_raw_audio_in_ram, RawAudioRecorder};

use crate::audio::device_watcher::{
    DefaultRenderWatcher, DeviceRebindDebouncer, DEVICE_REBIND_DEBOUNCE_MS,
};
use crate::audio::resampler::Streaming16kResampler;
use crate::audio::ring_capture::{drain_ring_frames, spawn_lockfree_stream, LockFreeAudioStream};
use crate::audio::vad::{compute_rms, VadConfig, VadProcessor};
use crate::audio::wav::{encode_wav_16khz_mono, f32_samples_to_pcm16_le};
use crate::ports::TranscriptChannel;
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::StreamConfig;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioReboundEvent {
    pub device_name: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioLevelPayload {
    pub rms: f32,
    pub speech_active: bool,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct AudioUtterance {
    pub wav_bytes: Vec<u8>,
    pub channel: TranscriptChannel,
    pub vad_end_at: Instant,
    pub is_preview: bool,
}

#[allow(dead_code)]
enum CaptureStreamHandle {
    LockFree(LockFreeAudioStream),
    #[cfg(target_os = "windows")]
    NativeLoopback(wasapi_loopback::NativeLoopbackStream),
}

struct OpenedCaptureSession {
    _stream: CaptureStreamHandle,
    consumer: rtrb::Consumer<f32>,
    device_name: String,
    sample_rate: u32,
    channels: u16,
}

fn open_cpal_loopback_session(
    preferred_device: Option<&str>,
    stream_broken: &Arc<AtomicBool>,
) -> Result<OpenedCaptureSession, String> {
    let host = cpal::default_host();
    let device = if let Some(target) = preferred_device.filter(|s| !s.trim().is_empty()) {
        host.output_devices()
            .ok()
            .and_then(|mut list| list.find(|d| d.name().ok().as_deref() == Some(target)))
            .or_else(|| host.default_output_device())
    } else {
        host.default_output_device()
    }
    .ok_or_else(|| "No system output audio device found for loopback capture.".to_string())?;

    let device_name = device
        .name()
        .unwrap_or_else(|_| "Default System Output".to_string());
    let supported_config = device
        .default_output_config()
        .map_err(|e| format!("Failed to query output audio config: {e}"))?;
    let sample_format = supported_config.sample_format();
    let stream_config: StreamConfig = supported_config.into();
    let sample_rate = stream_config.sample_rate.0;
    let channels = stream_config.channels;
    let ring_cap = (sample_rate as usize) * (channels as usize).max(1) * 3;
    let broken_clone = Arc::clone(stream_broken);

    let (stream, consumer) = spawn_lockfree_stream(
        &device,
        &stream_config,
        sample_format,
        ring_cap,
        None,
        move |err: cpal::StreamError| {
            crate::logging::log_warn(
                "audio",
                &format!("Loopback stream interrupted ({err}); scheduling auto-rebind"),
            );
            broken_clone.store(true, Ordering::Release);
        },
    )
    .map_err(|e| format!("Failed to open loopback stream on '{device_name}': {e}"))?;

    Ok(OpenedCaptureSession {
        _stream: CaptureStreamHandle::LockFree(stream),
        consumer,
        device_name,
        sample_rate,
        channels,
    })
}

fn open_loopback_session(
    preferred_device: Option<&str>,
    stream_broken: &Arc<AtomicBool>,
) -> Result<OpenedCaptureSession, String> {
    #[cfg(target_os = "windows")]
    {
        match wasapi_loopback::spawn_wasapi_loopback_polling(preferred_device, stream_broken) {
            Ok((native, consumer, device_name, sample_rate, channels)) => {
                return Ok(OpenedCaptureSession {
                    _stream: CaptureStreamHandle::NativeLoopback(native),
                    consumer,
                    device_name,
                    sample_rate,
                    channels,
                });
            }
            Err(e) => {
                crate::logging::log_warn(
                    "audio",
                    &format!("Native polling WASAPI loopback failed ({e}); falling back to cpal"),
                );
            }
        }
    }
    open_cpal_loopback_session(preferred_device, stream_broken)
}

/// Enumerate available system output playback devices suitable for loopback capture.
pub fn list_output_devices() -> Vec<AudioDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host
        .default_output_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();

    let mut devices = Vec::new();
    if let Ok(list) = host.output_devices() {
        for dev in list {
            if let Ok(name) = dev.name() {
                let is_default = !default_name.is_empty() && name == default_name;
                devices.push(AudioDeviceInfo { name, is_default });
            }
        }
    }
    devices.sort_by(|a, b| b.is_default.cmp(&a.is_default).then(a.name.cmp(&b.name)));
    devices
}

/// Core desktop audio capture host orchestrating the real-time loopback thread,
/// lock-free ring consumer, 16 kHz resampler, VAD segmentation, and device hot-plug rebind.
pub struct AudioGraphHost {
    running: Arc<AtomicBool>,
    flush_requested: Arc<AtomicBool>,
    vad_config: Arc<Mutex<VadConfig>>,
    active_device: Arc<Mutex<String>>,
    pcm_stream_tx: Arc<Mutex<Option<mpsc::UnboundedSender<Vec<u8>>>>>,
    worker_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AudioGraphHost {
    pub fn new(initial_vad: VadConfig) -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            flush_requested: Arc::new(AtomicBool::new(false)),
            vad_config: Arc::new(Mutex::new(initial_vad)),
            active_device: Arc::new(Mutex::new(String::new())),
            pcm_stream_tx: Arc::new(Mutex::new(None)),
            worker_handle: Mutex::new(None),
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn active_device_name(&self) -> String {
        self.active_device
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn update_vad_config(&self, config: VadConfig) {
        if let Ok(mut guard) = self.vad_config.lock() {
            *guard = config;
        }
    }

    pub fn set_pcm_stream_sender(&self, sender: Option<mpsc::UnboundedSender<Vec<u8>>>) {
        if let Ok(mut guard) = self.pcm_stream_tx.lock() {
            *guard = sender;
        }
    }

    pub fn request_flush(&self) {
        self.flush_requested.store(true, Ordering::SeqCst);
    }

    pub fn start(
        &self,
        app: AppHandle,
        preferred_device: Option<String>,
        utterance_tx: mpsc::UnboundedSender<AudioUtterance>,
    ) -> Result<String, String> {
        if self.running.swap(true, Ordering::SeqCst) {
            return Ok(self.active_device_name());
        }
        self.flush_requested.store(false, Ordering::SeqCst);

        let running = Arc::clone(&self.running);
        let flush_requested = Arc::clone(&self.flush_requested);
        let vad_config = Arc::clone(&self.vad_config);
        let active_device = Arc::clone(&self.active_device);
        let pcm_stream_tx = Arc::clone(&self.pcm_stream_tx);

        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<String, String>>();

        let handle = std::thread::Builder::new()
            .name("echograph-audio-worker".to_string())
            .spawn(move || {
                crate::perf::apply_background_thread_priority();
                let stream_broken = Arc::new(AtomicBool::new(false));
                let mut session = match open_loopback_session(
                    preferred_device.as_deref(),
                    &stream_broken,
                ) {
                    Ok(s) => s,
                    Err(err) => {
                        running.store(false, Ordering::SeqCst);
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };

                if let Ok(mut g) = active_device.lock() {
                    *g = session.device_name.clone();
                }
                let _ = ready_tx.send(Ok(session.device_name.clone()));

                let watcher = DefaultRenderWatcher::start();
                let mut debouncer =
                    DeviceRebindDebouncer::new(Duration::from_millis(DEVICE_REBIND_DEBOUNCE_MS));
                debouncer.sync_initial(watcher.epoch());

                let mut resampler =
                    Streaming16kResampler::new(session.sample_rate, session.channels, 4.0);
                let initial_vad = vad_config
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let mut vad = VadProcessor::new(initial_vad);
                let mut scratch = Vec::<f32>::with_capacity(8192);
                let mut last_level_emit = Instant::now();

                while running.load(Ordering::SeqCst) {
                    if let Ok(cfg) = vad_config.lock() {
                        vad.update_config(cfg.clone());
                    }

                    let now = Instant::now();
                    let need_rebind = stream_broken.swap(false, Ordering::AcqRel)
                        || (preferred_device.as_deref().unwrap_or("").trim().is_empty()
                            && debouncer.poll_ready(watcher.epoch(), now));

                    if need_rebind {
                        let rebind_started = Instant::now();
                        let flushed = resampler.flush();
                        if !flushed.is_empty() {
                            let step = vad.push_samples_detailed(&flushed);
                            for utt in step.completed {
                                let _ = utterance_tx.send(AudioUtterance {
                                    wav_bytes: encode_wav_16khz_mono(&utt.samples),
                                    channel: TranscriptChannel::SystemLoopback,
                                    vad_end_at: utt.vad_end_at,
                                    is_preview: false,
                                });
                            }
                        }
                        if let Ok(next_session) = open_loopback_session(
                            preferred_device.as_deref(),
                            &stream_broken,
                        ) {
                            session = next_session;
                            resampler = Streaming16kResampler::new(
                                session.sample_rate,
                                session.channels,
                                4.0,
                            );
                            if let Ok(mut g) = active_device.lock() {
                                *g = session.device_name.clone();
                            }
                            let _ = app.emit(
                                "audio:rebound",
                                AudioReboundEvent {
                                    device_name: session.device_name.clone(),
                                    elapsed_ms: rebind_started.elapsed().as_millis() as u64,
                                },
                            );
                        }
                    }

                    if drain_ring_frames(&mut session.consumer, &mut scratch, session.channels) {
                        let mono_16k = resampler.push_interleaved(&scratch);
                        if !mono_16k.is_empty() {
                            if let Ok(guard) = pcm_stream_tx.lock() {
                                if let Some(tx) = guard.as_ref() {
                                    let _ = tx.send(f32_samples_to_pcm16_le(&mono_16k));
                                }
                            }

                            let step = vad.push_samples_detailed(&mono_16k);
                            for preview in step.progressive_previews {
                                let _ = utterance_tx.send(AudioUtterance {
                                    wav_bytes: encode_wav_16khz_mono(&preview),
                                    channel: TranscriptChannel::SystemLoopback,
                                    vad_end_at: Instant::now(),
                                    is_preview: true,
                                });
                            }
                            for utt in step.completed {
                                let _ = utterance_tx.send(AudioUtterance {
                                    wav_bytes: encode_wav_16khz_mono(&utt.samples),
                                    channel: TranscriptChannel::SystemLoopback,
                                    vad_end_at: utt.vad_end_at,
                                    is_preview: false,
                                });
                            }

                            if last_level_emit.elapsed() >= Duration::from_millis(75) {
                                last_level_emit = Instant::now();
                                let rms = if step.latest_rms > 0.0 {
                                    step.latest_rms
                                } else {
                                    compute_rms(&mono_16k)
                                };
                                let _ = app.emit(
                                    "audio:level",
                                    AudioLevelPayload {
                                        rms,
                                        speech_active: vad.is_in_speech(),
                                        device_name: session.device_name.clone(),
                                        sample_rate: session.sample_rate,
                                        channels: session.channels,
                                    },
                                );
                            }
                        }
                    } else if last_level_emit.elapsed() >= Duration::from_millis(250) {
                        last_level_emit = Instant::now();
                        let _ = app.emit(
                            "audio:level",
                            AudioLevelPayload {
                                rms: 0.0,
                                speech_active: vad.is_in_speech(),
                                device_name: session.device_name.clone(),
                                sample_rate: session.sample_rate,
                                channels: session.channels,
                            },
                        );
                    }

                    if flush_requested.swap(false, Ordering::SeqCst) {
                        if let Some(utt) = vad.flush() {
                            let _ = utterance_tx.send(AudioUtterance {
                                wav_bytes: encode_wav_16khz_mono(&utt.samples),
                                channel: TranscriptChannel::SystemLoopback,
                                vad_end_at: utt.vad_end_at,
                                is_preview: false,
                            });
                        }
                    }

                    std::thread::sleep(Duration::from_millis(12));
                }

                let tail = resampler.flush();
                if !tail.is_empty() {
                    let _ = vad.push_samples_detailed(&tail);
                }
                if let Some(utt) = vad.flush() {
                    let _ = utterance_tx.send(AudioUtterance {
                        wav_bytes: encode_wav_16khz_mono(&utt.samples),
                        channel: TranscriptChannel::SystemLoopback,
                        vad_end_at: utt.vad_end_at,
                        is_preview: false,
                    });
                }
                let _ = app.emit(
                    "audio:level",
                    AudioLevelPayload {
                        rms: 0.0,
                        speech_active: false,
                        device_name: session.device_name.clone(),
                        sample_rate: session.sample_rate,
                        channels: session.channels,
                    },
                );
            })
            .map_err(|e| format!("Failed to spawn audio capture worker: {e}"))?;

        match ready_rx.recv_timeout(Duration::from_secs(4)) {
            Ok(Ok(device_name)) => {
                if let Ok(mut guard) = self.worker_handle.lock() {
                    *guard = Some(handle);
                }
                Ok(device_name)
            }
            Ok(Err(err)) => {
                self.running.store(false, Ordering::SeqCst);
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                self.running.store(false, Ordering::SeqCst);
                Err("Timed out waiting for audio capture initialization.".to_string())
            }
        }
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        self.set_pcm_stream_sender(None);
        if let Ok(mut guard) = self.worker_handle.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}
