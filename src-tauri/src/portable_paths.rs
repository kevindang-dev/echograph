//! Portable data directory resolver supporting `--config-dir`, `portable.flag`,
//! and standard OS application data directories.

use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::{AppHandle, Manager};

static PORTABLE_MODE_ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableStatus {
    pub portable_active: bool,
    pub mode_label: String,
    pub data_dir: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataDirResolution {
    CliConfigDir(PathBuf),
    PortableFlag(PathBuf),
    StandardAppData(PathBuf),
}

impl DataDirResolution {
    pub fn path(&self) -> &Path {
        match self {
            Self::CliConfigDir(p) | Self::PortableFlag(p) | Self::StandardAppData(p) => p,
        }
    }

    pub fn is_portable(&self) -> bool {
        matches!(self, Self::CliConfigDir(_) | Self::PortableFlag(_))
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            Self::CliConfigDir(_) => "Portable CLI (--config-dir)",
            Self::PortableFlag(_) => "Portable Directory (portable.flag)",
            Self::StandardAppData(_) => "Standard AppData",
        }
    }
}

/// Pure, side-effect-free resolver evaluated in strict priority order:
/// 1) `--config-dir <path>` or `--config-dir=<path>` CLI flag
/// 2) `<exe_dir>/portable.flag` -> `<exe_dir>/portable_data`
/// 3) Standard Tauri `app_data_dir`
pub fn resolve_data_dir_from_inputs(
    cli_args: &[String],
    exe_dir: Option<&Path>,
    default_app_data_dir: Option<&Path>,
) -> Result<DataDirResolution, String> {
    let mut iter = cli_args.iter();
    while let Some(arg) = iter.next() {
        if let Some(rest) = arg.strip_prefix("--config-dir=") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Ok(DataDirResolution::CliConfigDir(PathBuf::from(trimmed)));
            }
        } else if arg == "--config-dir" {
            if let Some(next_val) = iter.next() {
                let trimmed = next_val.trim();
                if !trimmed.is_empty() {
                    return Ok(DataDirResolution::CliConfigDir(PathBuf::from(trimmed)));
                }
            }
        }
    }

    if let Some(dir) = exe_dir {
        if dir.join("portable.flag").is_file() || dir.join("portable.txt").is_file() {
            return Ok(DataDirResolution::PortableFlag(dir.join("portable_data")));
        }
    }

    default_app_data_dir
        .map(|p| DataDirResolution::StandardAppData(p.to_path_buf()))
        .ok_or_else(|| "Unable to determine application data directory.".to_string())
}

fn current_resolution(app: &AppHandle) -> Result<DataDirResolution, String> {
    let args: Vec<String> = std::env::args().collect();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let app_dir = app.path().app_data_dir().ok();
    resolve_data_dir_from_inputs(&args, exe_dir.as_deref(), app_dir.as_deref())
}

/// Resolve active persistent storage directory, creating it cleanly if needed.
pub fn resolve_data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let res = current_resolution(app)?;
    PORTABLE_MODE_ACTIVE.store(res.is_portable(), Ordering::SeqCst);

    let path = res.path().to_path_buf();
    fs::create_dir_all(&path)
        .map_err(|e| format!("Failed to create application data directory: {e}"))?;
    Ok(path)
}

pub fn is_portable_mode() -> bool {
    PORTABLE_MODE_ACTIVE.load(Ordering::Relaxed)
}

pub fn get_portable_status(app: &AppHandle) -> PortableStatus {
    match current_resolution(app) {
        Ok(res) => {
            PORTABLE_MODE_ACTIVE.store(res.is_portable(), Ordering::SeqCst);
            PortableStatus {
                portable_active: res.is_portable(),
                mode_label: res.mode_label().to_string(),
                data_dir: res.path().to_string_lossy().to_string(),
            }
        }
        Err(_) => PortableStatus {
            portable_active: is_portable_mode(),
            mode_label: "Standard AppData".to_string(),
            data_dir: String::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cli_config_dir_overrides_portable_flag_and_app_data() {
        let base = std::env::temp_dir().join(format!(
            "eg_portable_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let exe_dir = base.join("bin");
        let app_dir = base.join("appdata");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::write(exe_dir.join("portable.flag"), b"1").unwrap();

        let custom = base.join("custom_dir");
        let args = vec![
            "echograph.exe".to_string(),
            format!("--config-dir={}", custom.display()),
        ];
        let resolved =
            resolve_data_dir_from_inputs(&args, Some(&exe_dir), Some(&app_dir)).unwrap();
        assert_eq!(resolved, DataDirResolution::CliConfigDir(custom));

        let no_args = vec!["echograph.exe".to_string()];
        let portable =
            resolve_data_dir_from_inputs(&no_args, Some(&exe_dir), Some(&app_dir)).unwrap();
        assert_eq!(
            portable,
            DataDirResolution::PortableFlag(exe_dir.join("portable_data"))
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn falls_back_to_standard_app_data_when_no_portable_marker_exists() {
        let app_dir = PathBuf::from("standard_data_root");
        let args = vec!["echograph".to_string()];
        let resolved = resolve_data_dir_from_inputs(&args, None, Some(&app_dir)).unwrap();
        assert_eq!(resolved, DataDirResolution::StandardAppData(app_dir));
        assert!(!resolved.is_portable());
    }
}
