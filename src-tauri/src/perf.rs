//! Self-process resource telemetry and background thread priority helpers.
//! Queries only the current process working set and power state without scanning external processes.

use serde::Serialize;

#[cfg(all(target_os = "windows", feature = "local-whisper"))]
pub const CREATE_NO_WINDOW_BELOW_NORMAL: u32 = 0x0800_0000 | 0x0000_4000;

/// Lower current worker thread priority (`THREAD_PRIORITY_BELOW_NORMAL`) so audio DSP
/// or local Whisper inference never competes with foreground conferencing apps or IDEs.
pub fn apply_background_thread_priority() {
    #[cfg(target_os = "windows")]
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// Detect whether the host is currently running on battery power (`ACLineStatus == 0`).
pub fn is_on_battery_power() -> bool {
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut status = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut status) }.is_ok() {
            return status.ACLineStatus == 0;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessMemorySnapshot {
    pub host_ram_mb: f64,
    pub on_battery: bool,
}

/// Inspect live Working Set RAM (MB) of the current Rust host process.
pub fn collect_process_memory_snapshot() -> ProcessMemorySnapshot {
    let on_battery = is_on_battery_power();
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows::Win32::System::Threading::GetCurrentProcess;

        let mut pmc = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        let host_ram_mb = if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) }.is_ok() {
            (pmc.WorkingSetSize as f64) / (1024.0 * 1024.0)
        } else {
            0.0
        };

        ProcessMemorySnapshot {
            host_ram_mb: (host_ram_mb * 10.0).round() / 10.0,
            on_battery,
        }
    }

    #[cfg(not(target_os = "windows"))]
    ProcessMemorySnapshot {
        host_ram_mb: 0.0,
        on_battery,
    }
}
