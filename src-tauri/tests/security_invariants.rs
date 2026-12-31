use echograph_lib::config::{AppConfig, SecretString};
use echograph_lib::feature_stubs::current_build_capabilities;
use echograph_lib::logging::redact_secrets;
use echograph_lib::portable_paths::{resolve_data_dir_from_inputs, DataDirResolution};
use echograph_lib::ram_store::{RamAttachmentGuard, RamAttachmentStore};
use echograph_lib::vocab_fixer::{apply_local_corrections, VocabCorrection};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn secret_string_and_log_redactor_scrub_credentials_deterministically() {
    let runtime_key = ["sk-", "integration_fixture_", "778899"].concat();
    let wrapped = SecretString::new(runtime_key.clone());
    assert_eq!(format!("{wrapped:?}"), "\"[REDACTED]\"");

    let cfg = AppConfig {
        llm_api_key: wrapped,
        ..AppConfig::default()
    };
    let json = serde_json::to_string(&cfg).expect("AppConfig must serialize cleanly");
    assert!(!json.contains("integration_fixture_"));

    let log_line = format!("Upstream failed with Authorization: Bearer {runtime_key} and {runtime_key}");
    let clean = redact_secrets(&log_line);
    assert!(!clean.contains("integration_fixture_"));
    assert!(clean.contains("Bearer [REDACTED]"));
    assert!(clean.contains("sk-[REDACTED]"));
}

#[test]
fn ram_store_evicts_and_raii_guard_zeroizes_transient_buffers() {
    let store = RamAttachmentStore::new();
    let meta = store
        .insert_bytes("audio", "wav", "audio/wav", "clip", vec![42u8; 1024])
        .unwrap();
    assert_eq!(store.stats(), (1, 1024));
    {
        let _guard = RamAttachmentGuard::new(&store, meta.uri.clone());
        assert!(store.get(&meta.uri).is_some());
    }
    assert_eq!(store.stats(), (0, 0));
    assert!(store.get(&meta.uri).is_none());
}

#[test]
fn portable_path_resolution_honors_strict_priority_order() {
    let root = std::env::temp_dir().join(format!(
        "eg_sec_paths_{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let exe_dir = root.join("exe");
    let app_dir = root.join("appdata");
    fs::create_dir_all(&exe_dir).unwrap();
    fs::write(exe_dir.join("portable.flag"), b"1").unwrap();

    let cli_target = root.join("override");
    let args = vec![
        "echograph".to_string(),
        "--config-dir".to_string(),
        cli_target.display().to_string(),
    ];
    let r1 = resolve_data_dir_from_inputs(&args, Some(&exe_dir), Some(&app_dir)).unwrap();
    assert_eq!(r1, DataDirResolution::CliConfigDir(cli_target));

    let r2 = resolve_data_dir_from_inputs(&[], Some(&exe_dir), Some(&app_dir)).unwrap();
    assert_eq!(r2, DataDirResolution::PortableFlag(exe_dir.join("portable_data")));

    let r3 = resolve_data_dir_from_inputs(&[], None, Some(&PathBuf::from("default_dir"))).unwrap();
    assert_eq!(r3, DataDirResolution::StandardAppData(PathBuf::from("default_dir")));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn vocab_fixer_and_build_capabilities_remain_deterministic() {
    let fixed = apply_local_corrections(
        "Our bm 25 index queries post gres snapshots.",
        &[
            VocabCorrection {
                spoken_hint: "bm 25".to_string(),
                correct_term: "BM25".to_string(),
            },
            VocabCorrection {
                spoken_hint: "post gres".to_string(),
                correct_term: "PostgreSQL".to_string(),
            },
        ],
    );
    assert_eq!(fixed, "Our BM25 index queries PostgreSQL snapshots.");

    let caps = current_build_capabilities();
    assert_eq!(caps.local_whisper, cfg!(feature = "local-whisper"));
    assert_eq!(caps.streaming_stt, cfg!(feature = "streaming-stt"));
    assert_eq!(caps.raw_recorder, cfg!(feature = "raw-recorder"));
}
