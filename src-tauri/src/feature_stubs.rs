//! Build-capability metadata exposed to the frontend so UI panels mirror the exact
//! Cargo feature profile (`lite` default vs `full`).

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BuildCapabilities {
    pub profile: &'static str,
    pub local_whisper: bool,
    pub streaming_stt: bool,
    pub raw_recorder: bool,
}

pub fn current_build_capabilities() -> BuildCapabilities {
    let local_whisper = cfg!(feature = "local-whisper");
    let streaming_stt = cfg!(feature = "streaming-stt");
    let raw_recorder = cfg!(feature = "raw-recorder");
    let profile = if local_whisper && streaming_stt && raw_recorder {
        "full"
    } else if !local_whisper && !streaming_stt && !raw_recorder {
        "lite"
    } else {
        "custom"
    };
    BuildCapabilities {
        profile,
        local_whisper,
        streaming_stt,
        raw_recorder,
    }
}

#[tauri::command]
pub fn get_build_capabilities() -> BuildCapabilities {
    current_build_capabilities()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_consistent_feature_profile() {
        let caps = current_build_capabilities();
        assert_eq!(caps.local_whisper, cfg!(feature = "local-whisper"));
        assert_eq!(caps.streaming_stt, cfg!(feature = "streaming-stt"));
        assert_eq!(caps.raw_recorder, cfg!(feature = "raw-recorder"));
        if cfg!(feature = "full") {
            assert_eq!(caps.profile, "full");
        }
    }
}
