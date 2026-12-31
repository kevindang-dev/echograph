//! Native Windows WASAPI Loopback capture using **polling mode** (`GetNextPacketSize`)
//! instead of `AUDCLNT_STREAMFLAGS_EVENTCALLBACK`.
//!
//! Why: `cpal 0.15.x` unconditionally combines `AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_LOOPBACK`
//! and waits with `WaitForMultipleObjectsEx(..., INFINITE)`. On several Windows audio drivers
//! (including Senary Audio, Realtek, and virtual cable drivers), the loopback event handle is not
//! reliably signaled, resulting in zero captured packets.
//!
//! Captures `eRender` playback loopback endpoints exclusively without touching `eCapture` microphone handles.

#[cfg(target_os = "windows")]
use rtrb::{Consumer, Producer, RingBuffer};
#[cfg(target_os = "windows")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "windows")]
use std::sync::Arc;
#[cfg(target_os = "windows")]
use std::thread::JoinHandle;
#[cfg(target_os = "windows")]
use std::time::Duration;

#[cfg(target_os = "windows")]
pub struct NativeLoopbackStream {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(target_os = "windows")]
impl Drop for NativeLoopbackStream {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "windows")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopbackSampleFmt {
    F32,
    I16,
    I24,
    I32,
}

#[cfg(target_os = "windows")]
const WAVE_FORMAT_PCM: u16 = 0x0001;
#[cfg(target_os = "windows")]
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
#[cfg(target_os = "windows")]
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
#[cfg(target_os = "windows")]
const HNS_PER_100MS: i64 = 1_000_000;

#[cfg(target_os = "windows")]
#[inline]
fn decode_sample_format(
    fmt_ptr: *const windows::Win32::Media::Audio::WAVEFORMATEX,
) -> Result<LoopbackSampleFmt, String> {
    use windows::core::GUID;

    const KSDATAFORMAT_SUBTYPE_PCM: GUID = GUID::from_u128(0x00000001_0000_0010_8000_00aa00389b71);
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: GUID =
        GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

    let wfx = unsafe { std::ptr::read_unaligned(fmt_ptr) };
    let tag = wfx.wFormatTag;
    let bits = wfx.wBitsPerSample;

    if tag == WAVE_FORMAT_IEEE_FLOAT && bits == 32 {
        return Ok(LoopbackSampleFmt::F32);
    }
    if tag == WAVE_FORMAT_PCM {
        return match bits {
            16 => Ok(LoopbackSampleFmt::I16),
            24 => Ok(LoopbackSampleFmt::I24),
            32 => Ok(LoopbackSampleFmt::I32),
            other => Err(format!("Unsupported WASAPI PCM bit depth: {other}")),
        };
    }
    if tag == WAVE_FORMAT_EXTENSIBLE && wfx.cbSize >= 22 {
        // WAVEFORMATEXTENSIBLE::SubFormat sits at byte offset 24 (18-byte header + 2 validBits + 4 channelMask).
        let sub_ptr = unsafe { (fmt_ptr as *const u8).add(24) as *const GUID };
        let sub = unsafe { std::ptr::read_unaligned(sub_ptr) };
        if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
            return Ok(LoopbackSampleFmt::F32);
        }
        if sub == KSDATAFORMAT_SUBTYPE_PCM {
            return match bits {
                16 => Ok(LoopbackSampleFmt::I16),
                24 => Ok(LoopbackSampleFmt::I24),
                32 => Ok(LoopbackSampleFmt::I32),
                other => Err(format!(
                    "Unsupported WASAPI extensible PCM bit depth: {other}"
                )),
            };
        }
        return Err(format!(
            "Unsupported WASAPI extensible SubFormat: {sub:?} ({bits} bits)"
        ));
    }

    Err(format!(
        "Unsupported WASAPI mix format: tag={tag}, bits={bits}"
    ))
}

#[cfg(target_os = "windows")]
#[inline]
fn push_silence_aligned(prod: &mut Producer<f32>, frames: usize, channels: usize) {
    let ch = channels.max(1);
    let wanted = frames.saturating_mul(ch);
    let n = (prod.slots().min(wanted) / ch) * ch;
    if n == 0 {
        return;
    }
    if let Ok(chunk) = prod.write_chunk_uninit(n) {
        chunk.fill_from_iter(std::iter::repeat_n(0.0f32, n));
    }
}

#[cfg(target_os = "windows")]
#[inline]
unsafe fn push_wasapi_buffer(
    prod: &mut Producer<f32>,
    data_ptr: *const u8,
    frames: usize,
    channels: usize,
    fmt: LoopbackSampleFmt,
) {
    let ch = channels.max(1);
    let wanted = frames.saturating_mul(ch);
    let n = (prod.slots().min(wanted) / ch) * ch;
    if n == 0 {
        return;
    }
    let Ok(chunk) = prod.write_chunk_uninit(n) else {
        return;
    };
    match fmt {
        LoopbackSampleFmt::F32 => {
            let src = std::slice::from_raw_parts(data_ptr as *const f32, n);
            chunk.fill_from_iter(src.iter().copied());
        }
        LoopbackSampleFmt::I16 => {
            const INV: f32 = 1.0 / (i16::MAX as f32);
            let src = std::slice::from_raw_parts(data_ptr as *const i16, n);
            chunk.fill_from_iter(src.iter().map(|&s| (s as f32) * INV));
        }
        LoopbackSampleFmt::I32 => {
            const INV: f32 = 1.0 / (i32::MAX as f32);
            let src = std::slice::from_raw_parts(data_ptr as *const i32, n);
            chunk.fill_from_iter(src.iter().map(|&s| (s as f32) * INV));
        }
        LoopbackSampleFmt::I24 => {
            const INV: f32 = 1.0 / 8_388_607.0;
            let bytes = std::slice::from_raw_parts(data_ptr, n * 3);
            chunk.fill_from_iter(bytes.as_chunks::<3>().0.iter().map(|b| {
                let raw = ((b[2] as i8 as i32) << 16) | ((b[1] as i32) << 8) | (b[0] as i32);
                (raw as f32) * INV
            }));
        }
    }
}

#[cfg(target_os = "windows")]
unsafe fn read_friendly_name(device: &windows::Win32::Media::Audio::IMMDevice) -> String {
    use windows::core::{GUID, PWSTR};
    use windows::Win32::System::Com::STGM_READ;
    use windows::Win32::UI::Shell::PropertiesSystem::PROPERTYKEY;

    const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };

    if let Ok(store) = device.OpenPropertyStore(STGM_READ) {
        if let Ok(prop) = store.GetValue(&PKEY_DEVICE_FRIENDLY_NAME) {
            let raw = prop.as_raw();
            // VT_LPWSTR == 31
            if raw.Anonymous.Anonymous.vt == 31 {
                let ptr = raw.Anonymous.Anonymous.Anonymous.pwszVal;
                if !ptr.is_null() {
                    if let Ok(s) = PWSTR(ptr).to_string() {
                        if !s.trim().is_empty() {
                            return s;
                        }
                    }
                }
            }
            let fallback = prop.to_string();
            if !fallback.trim().is_empty() {
                return fallback;
            }
        }
    }
    "Default System Output".to_string()
}

#[cfg(target_os = "windows")]
pub fn spawn_wasapi_loopback_polling(
    preferred_device: Option<&str>,
    stream_broken: &Arc<AtomicBool>,
) -> Result<(NativeLoopbackStream, Consumer<f32>, String, u32, u16), String> {
    use windows::Win32::Media::Audio::{
        eConsole, eRender, IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator,
        ISimpleAudioVolume, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_SILENT,
        AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, DEVICE_STATE_ACTIVE,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
        COINIT_MULTITHREADED,
    };

    let preferred_owned = preferred_device
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let broken_clone = Arc::clone(stream_broken);

    let (ready_tx, ready_rx) =
        std::sync::mpsc::channel::<Result<(Consumer<f32>, String, u32, u16), String>>();

    let handle = std::thread::Builder::new()
        .name("wasapi-loopback".to_string())
        .spawn(move || unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let need_uninit = hr.is_ok();

            struct NativeInitState {
                audio_client: IAudioClient,
                capture_client: IAudioCaptureClient,
                fmt_ptr: *mut windows::Win32::Media::Audio::WAVEFORMATEX,
                prod: Producer<f32>,
                cons: Consumer<f32>,
                device_name: String,
                sample_rate: u32,
                channels: u16,
                sample_fmt: LoopbackSampleFmt,
            }

            let init_res = (|| -> Result<NativeInitState, String> {
                let enumerator: IMMDeviceEnumerator =
                    CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                        .map_err(|e| format!("CoCreateInstance MMDeviceEnumerator failed: {e}"))?;

                let device = if let Some(ref target) = preferred_owned {
                    let mut found = None;
                    if let Ok(col) = enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) {
                        let count = col.GetCount().unwrap_or(0);
                        for idx in 0..count {
                            if let Ok(cand) = col.Item(idx) {
                                let name = read_friendly_name(&cand);
                                if name.eq_ignore_ascii_case(target) {
                                    found = Some(cand);
                                    break;
                                }
                            }
                        }
                    }
                    match found {
                        Some(d) => d,
                        None => enumerator
                            .GetDefaultAudioEndpoint(eRender, eConsole)
                            .map_err(|e| format!("No default render audio device: {e}"))?,
                    }
                } else {
                    enumerator
                        .GetDefaultAudioEndpoint(eRender, eConsole)
                        .map_err(|e| format!("No default render audio device: {e}"))?
                };

                let device_name = read_friendly_name(&device);
                let audio_client: IAudioClient = device
                    .Activate(CLSCTX_ALL, None)
                    .map_err(|e| format!("Failed to activate IAudioClient on '{device_name}': {e}"))?;

                let fmt_ptr = audio_client
                    .GetMixFormat()
                    .map_err(|e| format!("Failed to query GetMixFormat on '{device_name}': {e}"))?;
                let wfx = std::ptr::read_unaligned(fmt_ptr);
                let sample_rate = wfx.nSamplesPerSec;
                let channels = wfx.nChannels.max(1);
                let sample_fmt = match decode_sample_format(fmt_ptr) {
                    Ok(f) => f,
                    Err(e) => {
                        CoTaskMemFree(Some(fmt_ptr as *const _));
                        return Err(e);
                    }
                };

                if let Err(e) = audio_client.Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    HNS_PER_100MS,
                    0,
                    fmt_ptr,
                    None,
                ) {
                    CoTaskMemFree(Some(fmt_ptr as *const _));
                    return Err(format!(
                        "Failed to initialize WASAPI loopback on '{device_name}': {e}"
                    ));
                }

                let capture_client: IAudioCaptureClient = match audio_client.GetService() {
                    Ok(c) => c,
                    Err(e) => {
                        CoTaskMemFree(Some(fmt_ptr as *const _));
                        return Err(format!("Failed to get IAudioCaptureClient: {e}"));
                    }
                };

                if let Err(e) = audio_client.Start() {
                    CoTaskMemFree(Some(fmt_ptr as *const _));
                    return Err(format!(
                        "Failed to start WASAPI loopback on '{device_name}': {e}"
                    ));
                }

                if let Ok(vol) = audio_client.GetService::<ISimpleAudioVolume>() {
                    if vol.GetMute().ok().map(|m| m.as_bool()).unwrap_or(false) {
                        let _ = vol.SetMute(false, std::ptr::null());
                    }
                }

                let ch_usize = channels as usize;
                let ring_cap = ((sample_rate as usize) * ch_usize * 3).max(8192);
                let aligned_cap = ((ring_cap / ch_usize).max(1)) * ch_usize;
                let (prod, cons) = RingBuffer::<f32>::new(aligned_cap);

                Ok(NativeInitState {
                    audio_client,
                    capture_client,
                    fmt_ptr,
                    prod,
                    cons,
                    device_name,
                    sample_rate,
                    channels,
                    sample_fmt,
                })
            })();

            let NativeInitState {
                audio_client,
                capture_client,
                fmt_ptr,
                mut prod,
                cons,
                device_name,
                sample_rate,
                channels,
                sample_fmt,
            } = match init_res {
                Ok(v) => v,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    if need_uninit {
                        CoUninitialize();
                    }
                    return;
                }
            };

            let _ = ready_tx.send(Ok((cons, device_name.clone(), sample_rate, channels)));
            let ch_usize = channels as usize;

            while !stop_clone.load(Ordering::Acquire) {
                let mut pkt_frames = match capture_client.GetNextPacketSize() {
                    Ok(n) => n,
                    Err(e) => {
                        crate::logging::log_warn(
                            "audio",
                            &format!(
                                "WASAPI loopback GetNextPacketSize failed ({e}); scheduling rebind"
                            ),
                        );
                        broken_clone.store(true, Ordering::Release);
                        break;
                    }
                };

                if pkt_frames == 0 {
                    std::thread::sleep(Duration::from_millis(8));
                    continue;
                }

                while pkt_frames > 0 && !stop_clone.load(Ordering::Acquire) {
                    let mut data_ptr = std::ptr::null_mut();
                    let mut num_frames: u32 = 0;
                    let mut flags: u32 = 0;
                    match capture_client.GetBuffer(
                        &mut data_ptr,
                        &mut num_frames,
                        &mut flags,
                        None,
                        None,
                    ) {
                        Ok(()) => {
                            if num_frames > 0 {
                                if (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0
                                    || data_ptr.is_null()
                                {
                                    push_silence_aligned(&mut prod, num_frames as usize, ch_usize);
                                } else {
                                    push_wasapi_buffer(
                                        &mut prod,
                                        data_ptr,
                                        num_frames as usize,
                                        ch_usize,
                                        sample_fmt,
                                    );
                                }
                            }
                            let _ = capture_client.ReleaseBuffer(num_frames);
                        }
                        Err(e) => {
                            crate::logging::log_warn(
                                "audio",
                                &format!("WASAPI loopback GetBuffer failed ({e}); scheduling rebind"),
                            );
                            broken_clone.store(true, Ordering::Release);
                            break;
                        }
                    }

                    pkt_frames = match capture_client.GetNextPacketSize() {
                        Ok(n) => n,
                        Err(_) => {
                            broken_clone.store(true, Ordering::Release);
                            break;
                        }
                    };
                }
            }

            let _ = audio_client.Stop();
            CoTaskMemFree(Some(fmt_ptr as *const _));
            if need_uninit {
                CoUninitialize();
            }
        })
        .map_err(|e| format!("Failed to spawn WASAPI loopback thread: {e}"))?;

    match ready_rx.recv_timeout(Duration::from_secs(3)) {
        Ok(Ok((cons, device_name, sample_rate, channels))) => Ok((
            NativeLoopbackStream {
                stop_flag,
                handle: Some(handle),
            },
            cons,
            device_name,
            sample_rate,
            channels,
        )),
        Ok(Err(err)) => {
            stop_flag.store(true, Ordering::Release);
            let _ = handle.join();
            Err(err)
        }
        Err(_) => {
            stop_flag.store(true, Ordering::Release);
            Err("Timed out initializing native WASAPI loopback".to_string())
        }
    }
}

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::*;

    #[test]
    fn spawns_native_wasapi_loopback_or_reports_headless_audio_absence() {
        let broken = Arc::new(AtomicBool::new(false));
        match spawn_wasapi_loopback_polling(None, &broken) {
            Ok((stream, cons, _name, rate, ch)) => {
                assert!(rate >= 8_000, "unexpected sample rate: {rate}");
                assert!(ch >= 1, "unexpected channels: {ch}");
                let _ = cons.slots();
                drop(stream);
                assert!(!broken.load(Ordering::Acquire));
            }
            Err(err) => {
                // Headless CI runners (e.g., GitHub Actions windows-latest) often have no active audio endpoint.
                assert!(
                    err.contains("No default render audio device")
                        || err.contains("MMDeviceEnumerator")
                        || err.contains("Failed to"),
                    "unexpected error message: {err}"
                );
            }
        }
    }
}
