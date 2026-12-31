//! COM `IMMNotificationClient` watcher + 250ms debounce state machine for Windows default render endpoints.
//! Monitors `eRender` playback devices (`eConsole` / `eMultimedia`) so capture sessions automatically
//! rebind when headphones, docks, or USB audio interfaces are hot-plugged without opening a microphone.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const DEVICE_REBIND_DEBOUNCE_MS: u64 = 250;

/// Coalesces rapid bursts of OS endpoint notifications (e.g., `eConsole` + `eMultimedia` firing
/// milliseconds apart when plugging Bluetooth/USB headsets) and triggers a single clean rebind.
#[derive(Debug, Clone)]
pub struct DeviceRebindDebouncer {
    last_seen_seq: u64,
    pending_since: Option<Instant>,
    debounce: Duration,
}

impl DeviceRebindDebouncer {
    pub fn new(debounce: Duration) -> Self {
        Self {
            last_seen_seq: 0,
            pending_since: None,
            debounce,
        }
    }

    pub fn sync_initial(&mut self, seq: u64) {
        self.last_seen_seq = seq;
        self.pending_since = None;
    }

    /// Observe latest endpoint change epoch; returns `true` once the debounce interval settles.
    pub fn poll_ready(&mut self, current_seq: u64, now: Instant) -> bool {
        if current_seq != self.last_seen_seq {
            self.last_seen_seq = current_seq;
            self.pending_since = Some(now);
            return false;
        }
        if let Some(started) = self.pending_since {
            if now.duration_since(started) >= self.debounce {
                self.pending_since = None;
                return true;
            }
        }
        false
    }
}

pub struct DefaultRenderWatcher {
    change_seq: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl DefaultRenderWatcher {
    pub fn start() -> Self {
        let change_seq = Arc::new(AtomicU64::new(0));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let handle = spawn_com_watcher(Arc::clone(&change_seq), Arc::clone(&stop_flag));
        Self {
            change_seq,
            stop_flag,
            handle,
        }
    }

    pub fn epoch(&self) -> u64 {
        self.change_seq.load(Ordering::Acquire)
    }
}

impl Drop for DefaultRenderWatcher {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "windows")]
fn spawn_com_watcher(
    change_seq: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<()>> {
    use core::ffi::c_void;
    use std::sync::atomic::AtomicU32;
    use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface, PCWSTR};
    use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
    use windows::Win32::Media::Audio::{
        eConsole, eMultimedia, eRender, EDataFlow, ERole, IMMDeviceEnumerator,
        IMMNotificationClient, IMMNotificationClient_Vtbl, MMDeviceEnumerator, DEVICE_STATE,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Shell::PropertiesSystem::PROPERTYKEY;

    #[repr(C)]
    struct RawRenderClient {
        #[allow(dead_code)]
        vtable: *const IMMNotificationClient_Vtbl,
        ref_count: AtomicU32,
        change_seq: Arc<AtomicU64>,
    }

    unsafe extern "system" fn qi(
        this: *mut c_void,
        iid: *const GUID,
        interface: *mut *mut c_void,
    ) -> HRESULT {
        if interface.is_null() || iid.is_null() {
            return E_POINTER;
        }
        let target = &*iid;
        if *target == <IMMNotificationClient as Interface>::IID
            || *target == <IUnknown as Interface>::IID
        {
            let obj = &*(this as *const RawRenderClient);
            obj.ref_count.fetch_add(1, Ordering::Relaxed);
            *interface = this;
            S_OK
        } else {
            *interface = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let obj = &*(this as *const RawRenderClient);
        obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let obj = &*(this as *const RawRenderClient);
        let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
        if prev == 1 {
            std::sync::atomic::fence(Ordering::Acquire);
            drop(Box::from_raw(this as *mut RawRenderClient));
            return 0;
        }
        prev - 1
    }

    unsafe extern "system" fn on_device_state_changed(
        this: *mut c_void,
        _pwstrdeviceid: PCWSTR,
        _dwnewstate: DEVICE_STATE,
    ) -> HRESULT {
        let obj = &*(this as *const RawRenderClient);
        obj.change_seq.fetch_add(1, Ordering::AcqRel);
        S_OK
    }

    unsafe extern "system" fn on_device_added(_this: *mut c_void, _pwstrdeviceid: PCWSTR) -> HRESULT {
        S_OK
    }

    unsafe extern "system" fn on_device_removed(
        this: *mut c_void,
        _pwstrdeviceid: PCWSTR,
    ) -> HRESULT {
        let obj = &*(this as *const RawRenderClient);
        obj.change_seq.fetch_add(1, Ordering::AcqRel);
        S_OK
    }

    unsafe extern "system" fn on_default_device_changed(
        this: *mut c_void,
        flow: EDataFlow,
        role: ERole,
        _pwstrdefaultdeviceid: PCWSTR,
    ) -> HRESULT {
        if flow == eRender && (role == eConsole || role == eMultimedia) {
            let obj = &*(this as *const RawRenderClient);
            obj.change_seq.fetch_add(1, Ordering::AcqRel);
        }
        S_OK
    }

    unsafe extern "system" fn on_property_value_changed(
        _this: *mut c_void,
        _pwstrdeviceid: PCWSTR,
        _key: PROPERTYKEY,
    ) -> HRESULT {
        S_OK
    }

    static VTABLE: IMMNotificationClient_Vtbl = IMMNotificationClient_Vtbl {
        base__: IUnknown_Vtbl {
            QueryInterface: qi,
            AddRef: add_ref,
            Release: release,
        },
        OnDeviceStateChanged: on_device_state_changed,
        OnDeviceAdded: on_device_added,
        OnDeviceRemoved: on_device_removed,
        OnDefaultDeviceChanged: on_default_device_changed,
        OnPropertyValueChanged: on_property_value_changed,
    };

    std::thread::Builder::new()
        .name("audio-render-watcher".to_string())
        .spawn(move || unsafe {
            let com_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let com_ok = com_hr.is_ok();

            let enumerator: Option<IMMDeviceEnumerator> =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok();
            let client: Option<IMMNotificationClient> = enumerator.as_ref().and_then(|enumr| {
                let raw = Box::into_raw(Box::new(RawRenderClient {
                    vtable: &VTABLE,
                    ref_count: AtomicU32::new(1),
                    change_seq: Arc::clone(&change_seq),
                }));
                let c = IMMNotificationClient::from_raw(raw as *mut c_void);
                if enumr.RegisterEndpointNotificationCallback(&c).is_ok() {
                    Some(c)
                } else {
                    drop(c);
                    None
                }
            });

            while !stop_flag.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(80));
            }

            if let (Some(enumr), Some(c)) = (enumerator.as_ref(), client.as_ref()) {
                let _ = enumr.UnregisterEndpointNotificationCallback(c);
            }
            drop(client);
            drop(enumerator);
            if com_ok {
                CoUninitialize();
            }
        })
        .ok()
}

#[cfg(not(target_os = "windows"))]
fn spawn_com_watcher(
    _change_seq: Arc<AtomicU64>,
    _stop_flag: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<()>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debounce_250ms_coalesces_burst_events_and_fires_once() {
        let mut debouncer = DeviceRebindDebouncer::new(Duration::from_millis(250));
        let t0 = Instant::now();
        debouncer.sync_initial(0);

        assert!(!debouncer.poll_ready(0, t0));
        assert!(!debouncer.poll_ready(1, t0 + Duration::from_millis(10)));
        assert!(!debouncer.poll_ready(2, t0 + Duration::from_millis(50)));
        assert!(!debouncer.poll_ready(2, t0 + Duration::from_millis(260)));

        // Settles >= 250ms after seq=2 -> fires once.
        assert!(debouncer.poll_ready(2, t0 + Duration::from_millis(305)));
        assert!(!debouncer.poll_ready(2, t0 + Duration::from_millis(500)));
    }
}
