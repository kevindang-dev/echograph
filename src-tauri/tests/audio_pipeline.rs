use echograph_lib::ai::transcription::DeterministicMockTranscriber;
use echograph_lib::audio::device_watcher::DeviceRebindDebouncer;
use echograph_lib::audio::dual_channel_adapter::DualChannelAudioAdapter;
use echograph_lib::audio::mic_guard::{current_mic_handle_status, MicHandleGuard, MicUsageKind};
use echograph_lib::audio::resampler::Streaming16kResampler;
use echograph_lib::audio::vad::{passes_audio_sanity_gate, VadConfig, VadProcessor};
use echograph_lib::audio::wav::encode_wav_16khz_mono;
use echograph_lib::config::AppConfig;
use echograph_lib::ports::{
    AudioCapturePort, AudioChannelMode, TranscriptChannel, TranscriptionPort,
};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[test]
fn dual_channel_defaults_to_system_only_and_releases_mic_guard_via_raii() {
    assert_eq!(AudioChannelMode::default(), AudioChannelMode::SystemOnly);
    assert!(!AppConfig::default().enable_dual_channel_mic);

    let baseline = current_mic_handle_status().active_count;
    let adapter = DualChannelAudioAdapter::new(false);
    assert_eq!(adapter.channel_mode(), AudioChannelMode::SystemOnly);

    let enabled = adapter
        .set_channel_mode(AudioChannelMode::SystemPlusMic)
        .expect("enabling dual channel mode should succeed");
    assert_eq!(enabled, AudioChannelMode::SystemPlusMic);
    assert!(adapter.is_mic_active());
    assert!(current_mic_handle_status().active_count > baseline);

    // Local microphone turns enrich passive context without triggering loopback dispatch.
    assert!(!adapter.route_utterance(
        TranscriptChannel::LocalMic,
        "Let us verify the PostgreSQL partition plan".to_string()
    ));
    let ctx = adapter
        .latest_local_context()
        .expect("expected local mic context line");
    assert!(ctx.contains("[Local Mic Context]"));
    assert!(ctx.contains("PostgreSQL partition plan"));

    // System loopback turns trigger primary transcript dispatch.
    assert!(adapter.route_utterance(
        TranscriptChannel::SystemLoopback,
        "Can we benchmark the BM25 query latency next?".to_string()
    ));

    adapter.release_mic_handle();
    assert_eq!(adapter.channel_mode(), AudioChannelMode::SystemOnly);
    assert_eq!(current_mic_handle_status().active_count, baseline);
    assert!(adapter.latest_local_context().is_none());
}

#[test]
fn mic_guard_ref_counting_balances_across_concurrent_usages() {
    let baseline = current_mic_handle_status().active_count;
    let g_dual = MicHandleGuard::acquire(MicUsageKind::DualChannel);
    let g_raw = MicHandleGuard::acquire(MicUsageKind::RawWavMic);
    assert_eq!(current_mic_handle_status().active_count, baseline + 2);

    drop(g_dual);
    assert_eq!(current_mic_handle_status().active_count, baseline + 1);

    drop(g_raw);
    assert_eq!(current_mic_handle_status().active_count, baseline);
}

#[tokio::test]
async fn synthetic_48khz_stereo_signal_flows_through_resampler_vad_wav_and_mock_stt() {
    // Generate 1.2s of 48 kHz stereo speech-band tone + 0.6s trailing silence.
    let src_rate = 48_000u32;
    let mut stereo = Vec::with_capacity((src_rate as usize) * 2 * 2);
    for i in 0..((src_rate as usize) * 12 / 10) {
        let s = (2.0 * std::f32::consts::PI * 320.0 * (i as f32) / src_rate as f32).sin() * 0.2;
        stereo.push(s);
        stereo.push(s);
    }
    stereo.resize(stereo.len() + ((src_rate as usize) * 6 / 10) * 2, 0.0);

    let mut resampler = Streaming16kResampler::new(src_rate, 2, 1.0);
    let mut mono_16k = Vec::new();
    for chunk in stereo.chunks(960 * 2) {
        mono_16k.extend_from_slice(&resampler.push_interleaved(chunk));
    }
    mono_16k.extend_from_slice(&resampler.flush());

    let mut vad = VadProcessor::new(VadConfig {
        rms_threshold: 0.015,
        silence_hangover_ms: 500,
    });
    let step = vad.push_samples_detailed(&mono_16k);
    assert_eq!(step.completed.len(), 1, "expected exactly 1 completed utterance");
    assert!(passes_audio_sanity_gate(&step.completed[0].samples).passed);

    let wav = encode_wav_16khz_mono(&step.completed[0].samples);
    assert_eq!(&wav[0..4], b"RIFF");

    let stt = DeterministicMockTranscriber::new();
    let out = stt
        .transcribe_wav(wav, &["WASAPI".to_string()], CancellationToken::new())
        .await
        .expect("offline mock transcription should succeed");
    assert!(out.text.contains("16000 Hz"));
    assert!(out.text.contains("WASAPI"));
}

#[test]
fn device_rebind_debouncer_coalesces_endpoint_notification_bursts() {
    let mut debouncer = DeviceRebindDebouncer::new(Duration::from_millis(250));
    let t0 = Instant::now();
    debouncer.sync_initial(10);

    assert!(!debouncer.poll_ready(11, t0 + Duration::from_millis(20)));
    assert!(!debouncer.poll_ready(12, t0 + Duration::from_millis(70)));
    assert!(!debouncer.poll_ready(12, t0 + Duration::from_millis(290)));
    assert!(debouncer.poll_ready(12, t0 + Duration::from_millis(330)));
    assert!(!debouncer.poll_ready(12, t0 + Duration::from_millis(600)));
}
