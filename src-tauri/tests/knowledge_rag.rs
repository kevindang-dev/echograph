use echograph_lib::knowledge::{load_directory_documents, Bm25KnowledgeIndex};
use echograph_lib::ports::{KnowledgeDocKind, KnowledgeDocument, KnowledgeIndexPort};
use std::fs;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[test]
fn loads_markdown_and_text_notes_from_directory_and_ignores_unsupported_files() {
    let dir = std::env::temp_dir().join(format!(
        "eg_rag_dir_{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("audio_architecture.md"),
        "WASAPI loopback streams into an rtrb SPSC ring buffer before rubato resampling.",
    )
    .unwrap();
    fs::write(
        dir.join("meeting_notes.txt"),
        "Quarterly database scaling review: partition keys and idempotency tokens.",
    )
    .unwrap();
    fs::write(dir.join("ignored.bin"), [0u8, 1, 2, 3]).unwrap();

    let docs = load_directory_documents(&dir);
    assert_eq!(docs.len(), 2);

    let index = Bm25KnowledgeIndex::new();
    index.rebuild_from_directory_and_docs(
        Some(&dir),
        vec![KnowledgeDocument {
            source: "transcript#42".to_string(),
            text: "Follow up on the rtrb ring buffer allocation audit for WASAPI loopback."
                .to_string(),
            kind: KnowledgeDocKind::Transcript,
        }],
    );

    assert_eq!(index.chunk_count(), 3);
    let hits = index.search("WASAPI loopback rtrb ring buffer", 2);
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().any(|h| h.source == "audio_architecture.md"));
    assert!(hits.iter().any(|h| h.source == "transcript#42"));

    let prompt_block = index
        .format_prompt_context("PostgreSQL partition keys idempotency", 2)
        .expect("expected formatted prompt snippet");
    assert!(prompt_block.contains("[meeting_notes.txt]"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bm25_ranks_target_chunk_first_across_250_chunks_within_5ms_and_zeroizes() {
    let index = Bm25KnowledgeIndex::new();
    let mut docs = Vec::with_capacity(250);
    for i in 0..250 {
        let text = if i == 184 {
            "Zero-copy wait-free ring buffer drains WASAPI audio into rubato SincFixedIn resampler."
                .to_string()
        } else {
            format!(
                "Operational runbook section {i}: routine deployment verification and container health probes."
            )
        };
        docs.push(KnowledgeDocument {
            source: format!("runbook_{i}.md"),
            text,
            kind: KnowledgeDocKind::Note,
        });
    }
    index.rebuild(docs);
    assert_eq!(index.chunk_count(), 250);

    let started = Instant::now();
    let hits = index.search("wait-free ring buffer rubato SincFixedIn WASAPI", 3);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    assert!(!hits.is_empty());
    assert_eq!(hits[0].source, "runbook_184.md");
    assert!(
        elapsed_ms < 5.0,
        "BM25 query over 250 chunks took {elapsed_ms:.3}ms (>= 5ms limit)"
    );

    index.wipe_and_zeroize();
    assert_eq!(index.chunk_count(), 0);
    assert!(index.search("rubato SincFixedIn", 3).is_empty());
}
