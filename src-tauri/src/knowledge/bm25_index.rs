//! Pure-Rust in-RAM BM25 Local RAG inverted index (`k1 = 1.5, b = 0.75`).
//! Indexes local `.md`/`.txt` notes, attached session documents, and live meeting transcript
//! utterances with zero network dependencies and deterministic `zeroize` cleanup on wipe.

use crate::ports::{KnowledgeDocKind, KnowledgeDocument, KnowledgeHit, KnowledgeIndexPort};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use zeroize::Zeroize;

const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;
const MAX_RAG_CHUNKS: usize = 600;
const MAX_KNOWLEDGE_FILES: usize = 48;
const MAX_KNOWLEDGE_FILE_BYTES: u64 = 256 * 1024;
const TARGET_CHUNK_CHARS: usize = 360;

#[derive(Debug, Clone, Zeroize)]
struct IndexedChunk {
    source: String,
    text: String,
    #[zeroize(skip)]
    kind: KnowledgeDocKind,
    #[zeroize(skip)]
    terms: HashMap<String, u32>,
    len: usize,
}

#[derive(Default)]
struct InnerIndex {
    chunks: Vec<IndexedChunk>,
    doc_freq: HashMap<String, usize>,
    total_tokens: usize,
    avg_len: f64,
}

impl InnerIndex {
    fn wipe_and_zeroize(&mut self) {
        for chunk in self.chunks.iter_mut() {
            chunk.zeroize();
            for (mut term, _) in chunk.terms.drain() {
                term.zeroize();
            }
        }
        self.chunks.clear();
        for (mut key, _) in self.doc_freq.drain() {
            key.zeroize();
        }
        self.total_tokens = 0;
        self.avg_len = 0.0;
    }

    fn push_chunk(&mut self, source: String, text: String, kind: KnowledgeDocKind) {
        if self.chunks.len() >= MAX_RAG_CHUNKS {
            return;
        }
        let tokens = tokenize_terms(&text);
        if tokens.is_empty() {
            return;
        }
        let len = tokens.len();
        self.total_tokens += len;
        let mut terms: HashMap<String, u32> = HashMap::new();
        let mut seen = HashSet::new();
        for tok in tokens {
            *terms.entry(tok.clone()).or_insert(0) += 1;
            if seen.insert(tok.clone()) {
                *self.doc_freq.entry(tok).or_insert(0) += 1;
            }
        }
        self.chunks.push(IndexedChunk {
            source,
            text,
            kind,
            terms,
            len,
        });
        self.avg_len = self.total_tokens as f64 / self.chunks.len() as f64;
    }
}

/// Thread-safe, zero-network BM25 knowledge store implementing `KnowledgeIndexPort`.
pub struct Bm25KnowledgeIndex {
    inner: Mutex<InnerIndex>,
}

impl Default for Bm25KnowledgeIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl Bm25KnowledgeIndex {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(InnerIndex::default()),
        }
    }

    /// Rebuild index directly from a local knowledge folder plus optional in-memory documents.
    pub fn rebuild_from_directory_and_docs(
        &self,
        knowledge_dir: Option<&Path>,
        extra_docs: Vec<KnowledgeDocument>,
    ) {
        let mut docs = extra_docs;
        if let Some(dir) = knowledge_dir {
            docs.extend(load_directory_documents(dir));
        }
        self.rebuild(docs);
    }

    /// List distinct indexed document sources currently loaded in RAM.
    pub fn list_sources(&self) -> Vec<(String, KnowledgeDocKind, usize)> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        let mut counts: HashMap<(String, u8), (KnowledgeDocKind, usize)> = HashMap::new();
        for chunk in &guard.chunks {
            let kind_id = match chunk.kind {
                KnowledgeDocKind::Note => 0,
                KnowledgeDocKind::ReferenceDoc => 1,
                KnowledgeDocKind::Transcript => 2,
            };
            let entry = counts
                .entry((chunk.source.clone(), kind_id))
                .or_insert((chunk.kind, 0));
            entry.1 += 1;
        }
        let mut out: Vec<(String, KnowledgeDocKind, usize)> = counts
            .into_iter()
            .map(|((src, _), (kind, cnt))| (src, kind, cnt))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

impl KnowledgeIndexPort for Bm25KnowledgeIndex {
    fn chunk_count(&self) -> usize {
        self.inner.lock().map(|g| g.chunks.len()).unwrap_or(0)
    }

    fn rebuild(&self, documents: Vec<KnowledgeDocument>) {
        let mut fresh = InnerIndex::default();
        for doc in documents {
            if doc.text.trim().is_empty() {
                continue;
            }
            for piece in split_into_chunks(&doc.text, TARGET_CHUNK_CHARS) {
                fresh.push_chunk(doc.source.clone(), piece, doc.kind);
                if fresh.chunks.len() >= MAX_RAG_CHUNKS {
                    break;
                }
            }
            if fresh.chunks.len() >= MAX_RAG_CHUNKS {
                break;
            }
        }
        if let Ok(mut guard) = self.inner.lock() {
            guard.wipe_and_zeroize();
            *guard = fresh;
        }
    }

    fn append_document(&self, document: KnowledgeDocument) {
        if document.text.trim().is_empty() {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            for piece in split_into_chunks(&document.text, TARGET_CHUNK_CHARS) {
                if guard.chunks.len() >= MAX_RAG_CHUNKS {
                    break;
                }
                guard.push_chunk(document.source.clone(), piece, document.kind);
            }
        }
    }

    /// Rank top `top_k` relevant snippets in RAM using BM25 (`k1 = 1.5, b = 0.75`).
    fn search(&self, query: &str, top_k: usize) -> Vec<KnowledgeHit> {
        let q_terms = tokenize_terms(query);
        if q_terms.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        let n = guard.chunks.len();
        if n == 0 || guard.avg_len <= 0.0 {
            return Vec::new();
        }

        let mut unique_q: Vec<String> = Vec::with_capacity(q_terms.len());
        let mut seen = HashSet::new();
        for t in q_terms {
            if seen.insert(t.clone()) {
                unique_q.push(t);
            }
        }

        let n_f = n as f64;
        let mut scored: Vec<(usize, f64)> = Vec::new();

        for (idx, chunk) in guard.chunks.iter().enumerate() {
            let mut score = 0.0f64;
            for term in &unique_q {
                let Some(&tf_u32) = chunk.terms.get(term) else {
                    continue;
                };
                let tf = tf_u32 as f64;
                let df = *guard.doc_freq.get(term).unwrap_or(&0) as f64;
                let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln();
                let norm = 1.0 - BM25_B + BM25_B * (chunk.len as f64 / guard.avg_len);
                let tf_weight = (tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm);
                score += idf * tf_weight;
            }
            if score > 0.0 {
                scored.push((idx, score));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(top_k)
            .map(|(idx, score)| KnowledgeHit {
                source: guard.chunks[idx].source.clone(),
                text: guard.chunks[idx].text.clone(),
                score: (score * 1000.0).round() / 1000.0,
                kind: guard.chunks[idx].kind,
            })
            .collect()
    }

    fn format_prompt_context(&self, query: &str, top_k: usize) -> Option<String> {
        let hits = self.search(query, top_k);
        if hits.is_empty() {
            return None;
        }
        let mut lines = Vec::with_capacity(hits.len());
        for hit in hits {
            let compact: String = hit.text.split_whitespace().collect::<Vec<_>>().join(" ");
            let snippet: String = compact.chars().take(240).collect();
            lines.push(format!("- [{}] {}", hit.source, snippet));
        }
        Some(lines.join("\n"))
    }

    fn wipe_and_zeroize(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.wipe_and_zeroize();
        }
    }
}

/// Load UTF-8 `.md` and `.txt` notes from a local directory with bounded size & file count limits.
pub fn load_directory_documents(dir: &Path) -> Vec<KnowledgeDocument> {
    if !dir.is_dir() {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<std::path::PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| matches!(e.to_ascii_lowercase().as_str(), "md" | "txt"))
                    .unwrap_or(false)
        })
        .collect();
    paths.sort();

    let mut docs = Vec::new();
    for path in paths.into_iter().take(MAX_KNOWLEDGE_FILES) {
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() > MAX_KNOWLEDGE_FILE_BYTES {
                continue;
            }
        }
        if let Ok(content) = std::fs::read_to_string(&path) {
            if content.trim().is_empty() {
                continue;
            }
            let label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("note.md")
                .to_string();
            docs.push(KnowledgeDocument {
                source: label,
                text: content,
                kind: KnowledgeDocKind::Note,
            });
        }
    }
    docs
}

pub fn tokenize_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 {
        out.push(cur);
    }
    out
}

pub fn split_into_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let max_chars = max_chars.max(120);
    for para in text.split("\n\n") {
        let trimmed = para.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() <= max_chars {
            chunks.push(trimmed.to_string());
            continue;
        }
        let mut current = String::new();
        for word in trimmed.split_whitespace() {
            if !current.is_empty()
                && current.chars().count() + 1 + word.chars().count() > max_chars
            {
                chunks.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
        if !current.is_empty() {
            chunks.push(current);
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bm25_retrieves_matching_notes_and_live_transcript_entries() {
        let index = Bm25KnowledgeIndex::new();
        index.rebuild(vec![
            KnowledgeDocument {
                source: "architecture.md".to_string(),
                text: "AudioGraphHost captures WASAPI loopback audio into a wait-free rtrb ring buffer."
                    .to_string(),
                kind: KnowledgeDocKind::Note,
            },
            KnowledgeDocument {
                source: "database_rfc.md".to_string(),
                text: "Ledger postings use PostgreSQL partitioning with idempotency keys for 12ms p99 commits."
                    .to_string(),
                kind: KnowledgeDocKind::ReferenceDoc,
            },
        ]);
        index.append_document(KnowledgeDocument {
            source: "transcript#1".to_string(),
            text: "Action item: benchmark BM25 indexing latency over 200 chunks before release."
                .to_string(),
            kind: KnowledgeDocKind::Transcript,
        });

        let hits = index.search("PostgreSQL idempotency ledger p99", 2);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source, "database_rfc.md");

        let t_hits = index.search("benchmark BM25 latency release", 2);
        assert!(!t_hits.is_empty());
        assert_eq!(t_hits[0].source, "transcript#1");
        assert_eq!(t_hits[0].kind, KnowledgeDocKind::Transcript);
    }

    #[test]
    fn bm25_searches_200_chunks_under_5ms_and_zeroizes_cleanly() {
        let index = Bm25KnowledgeIndex::new();
        let mut docs = Vec::with_capacity(200);
        for i in 0..200 {
            let text = if i == 137 {
                "Implemented idempotent ledger postings on PostgreSQL partitioning achieving 12ms p99 commit latency at 15k QPS.".to_string()
            } else {
                format!(
                    "Service module {i} exposes standard REST health endpoints with worker pool {i} in staging."
                )
            };
            docs.push(KnowledgeDocument {
                source: format!("doc_{i}.md"),
                text,
                kind: KnowledgeDocKind::Note,
            });
        }
        index.rebuild(docs);
        assert_eq!(index.chunk_count(), 200);

        let started = Instant::now();
        let hits = index.search("PostgreSQL idempotent ledger p99 12ms QPS", 3);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source, "doc_137.md");
        assert!(
            elapsed_ms < 5.0,
            "BM25 search over 200 chunks took {elapsed_ms:.3}ms (>= 5ms budget)"
        );

        index.wipe_and_zeroize();
        assert_eq!(index.chunk_count(), 0);
        assert!(index.search("PostgreSQL ledger", 3).is_empty());
    }
}
