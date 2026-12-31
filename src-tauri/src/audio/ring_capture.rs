use crate::audio::mic_guard::{MicHandleGuard, MicUsageKind};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use rtrb::{Consumer, Producer, RingBuffer};

/// Wrapper tying a `cpal::Stream` lifetime strictly before an optional `MicHandleGuard`
/// so Rust's field drop order guarantees the OS audio handle closes before telemetry updates.
pub struct LockFreeAudioStream {
    _stream: cpal::Stream,
    _mic_guard: Option<MicHandleGuard>,
}

#[inline]
fn aligned_push_count(slots: usize, data_len: usize, channels: usize) -> usize {
    let ch = channels.max(1);
    (slots.min(data_len) / ch) * ch
}

#[inline]
fn push_slice_f32(prod: &mut Producer<f32>, data: &[f32], channels: usize) {
    let n = aligned_push_count(prod.slots(), data.len(), channels);
    if n == 0 {
        return;
    }
    if let Ok(chunk) = prod.write_chunk_uninit(n) {
        chunk.fill_from_iter(data[..n].iter().copied());
    }
}

#[inline]
fn push_slice_i16(prod: &mut Producer<f32>, data: &[i16], channels: usize) {
    let n = aligned_push_count(prod.slots(), data.len(), channels);
    if n == 0 {
        return;
    }
    const INV_I16_MAX: f32 = 1.0 / (i16::MAX as f32);
    if let Ok(chunk) = prod.write_chunk_uninit(n) {
        chunk.fill_from_iter(data[..n].iter().map(|&s| (s as f32) * INV_I16_MAX));
    }
}

#[inline]
fn push_slice_u16(prod: &mut Producer<f32>, data: &[u16], channels: usize) {
    let n = aligned_push_count(prod.slots(), data.len(), channels);
    if n == 0 {
        return;
    }
    const TWO_OVER_U16_MAX: f32 = 2.0 / (u16::MAX as f32);
    if let Ok(chunk) = prod.write_chunk_uninit(n) {
        chunk.fill_from_iter(data[..n].iter().map(|&s| (s as f32) * TWO_OVER_U16_MAX - 1.0));
    }
}

/// Build and start a `cpal` capture stream backed by a wait-free SPSC `rtrb::RingBuffer<f32>`.
/// Inside the real-time audio callback:
/// - Zero heap allocations
/// - Zero mutex locks
/// - Zero resampling or disk/network I/O
pub fn spawn_lockfree_stream<E>(
    device: &cpal::Device,
    stream_config: &StreamConfig,
    sample_format: SampleFormat,
    ring_capacity_samples: usize,
    mic_usage: Option<MicUsageKind>,
    err_fn: E,
) -> Result<(LockFreeAudioStream, Consumer<f32>), String>
where
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let ch = (stream_config.channels as usize).max(1);
    let cap = ((ring_capacity_samples.max(8192) / ch).max(1)) * ch;
    let (mut prod_f32, cons) = RingBuffer::<f32>::new(cap);

    let stream = match sample_format {
        SampleFormat::F32 => device
            .build_input_stream(
                stream_config,
                move |data: &[f32], _| push_slice_f32(&mut prod_f32, data, ch),
                err_fn,
                None,
            )
            .map_err(|e| format!("build_input_stream F32 failed: {e}"))?,
        SampleFormat::I16 => device
            .build_input_stream(
                stream_config,
                move |data: &[i16], _| push_slice_i16(&mut prod_f32, data, ch),
                err_fn,
                None,
            )
            .map_err(|e| format!("build_input_stream I16 failed: {e}"))?,
        SampleFormat::U16 => device
            .build_input_stream(
                stream_config,
                move |data: &[u16], _| push_slice_u16(&mut prod_f32, data, ch),
                err_fn,
                None,
            )
            .map_err(|e| format!("build_input_stream U16 failed: {e}"))?,
        other => return Err(format!("Unsupported sample format: {other:?}")),
    };

    let guard = mic_usage.map(MicHandleGuard::acquire);
    if let Err(e) = stream.play() {
        drop(stream);
        drop(guard);
        return Err(format!("Failed to start audio stream: {e}"));
    }

    Ok((
        LockFreeAudioStream {
            _stream: stream,
            _mic_guard: guard,
        },
        cons,
    ))
}

/// Drain complete multi-channel frames from an SPSC `rtrb` consumer into `scratch` without
/// reallocating once `scratch` reaches steady-state capacity. Returns `true` if any frames arrived.
pub fn drain_ring_frames(cons: &mut Consumer<f32>, scratch: &mut Vec<f32>, channels: u16) -> bool {
    scratch.clear();
    let ch = (channels as usize).max(1);
    let avail = (cons.slots() / ch) * ch;
    if avail == 0 {
        return false;
    }
    if let Ok(chunk) = cons.read_chunk(avail) {
        let (first, second) = chunk.as_slices();
        scratch.extend_from_slice(first);
        scratch.extend_from_slice(second);
        chunk.commit_all();
    }
    !scratch.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_capture_spsc_preserves_stereo_alignment_without_alloc() {
        let (mut prod, mut cons) = RingBuffer::<f32>::new(8);
        push_slice_f32(&mut prod, &[0.1, -0.1, 0.2, -0.2], 2);
        push_slice_i16(&mut prod, &[i16::MAX, 0], 2);
        // 3 samples left with cap 8 -> only 2 aligned samples fit in stereo mode
        push_slice_u16(&mut prod, &[u16::MAX, 0, 1234], 2);

        let mut out = Vec::with_capacity(8);
        assert!(drain_ring_frames(&mut cons, &mut out, 2));
        assert_eq!(out.len(), 8);
        assert!((out[0] - 0.1).abs() < 1e-6);
        assert!((out[1] + 0.1).abs() < 1e-6);
        assert!((out[4] - 1.0).abs() < 1e-4);
        assert!(out[5].abs() < 1e-6);
        assert!((out[6] - 1.0).abs() < 1e-4);
        assert!((out[7] + 1.0).abs() < 1e-4);

        assert!(!drain_ring_frames(&mut cons, &mut out, 2));
    }
}
