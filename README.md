# EchoGraph

[![CI](https://github.com/kevindang-dev/echograph/actions/workflows/ci.yml/badge.svg)](https://github.com/kevindang-dev/echograph/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-stable-000000.svg?logo=rust&logoColor=white)
![Tauri v2](https://img.shields.io/badge/Tauri-v2-24C8D8.svg?logo=tauri&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6.svg?logo=typescript&logoColor=white)

EchoGraph is a local-first desktop audio capture, real-time transcription, and personal knowledge BM25 RAG engine built with Rust, Tauri v2, and React/TypeScript. It separates real-time audio signal processing, in-RAM retrieval, and optional LLM synthesis behind Hexagonal Architecture ports so core indexing, retrieval, and test suites execute deterministically offline with zero API keys required.

## Architecture

```mermaid
flowchart LR
    OS["System Audio Output (WASAPI Loopback / cpal)"] --> Ring["Wait-Free SPSC RingBuffer (rtrb)"]
    Watcher["COM IMMNotificationClient + 250ms Debouncer"] -. "Hot-plug Rebind" .-> OS
    Ring --> DSP["rubato SincFixedIn 16kHz Resampler + Adaptive RMS VAD"]
    DSP --> STT["TranscriptionPort (Mock / Local Whisper / HTTP / Deepgram WS)"]
    STT --> Store["InMemorySessionStore (Zeroize)"]
    STT --> RAG["Bm25KnowledgeIndex (In-RAM BM25 + Local Notes)"]
    Notes["Local .md / .txt Notes"] --> RAG
    RAG --> LLM["LlmProvider Port (DeterministicMockProvider / Opt-in HTTP & Ollama SSE)"]
    Store --> LLM
    LLM --> IPC["Tauri v2 Typed IPC & EventSink"]
    RAG --> IPC
    DSP --> IPC
    IPC --> UI["React 19 + TypeScript Desktop UI"]
```

## Engineering Highlights

- **Real-Time Audio Pipeline (`AudioGraphHost`):**
  - Native Windows WASAPI polling-mode loopback (`GetNextPacketSize`) avoids driver event-callback stalls seen on certain codecs, with automatic `cpal` fallback.
  - Lock-free single-producer/single-consumer `rtrb::RingBuffer<f32>` transfers PCM frames off the OS audio thread with zero heap allocations and zero mutex contention.
  - COM `IMMNotificationClient` watcher coupled with a 250ms `DeviceRebindDebouncer` coalesces endpoint change bursts (e.g., plugging in USB/Bluetooth headsets) and rebinds cleanly.
  - Stateful anti-aliased `rubato::SincFixedIn` resampling to 16 kHz mono, adaptive RMS VAD with 500ms pre-roll and silence sanity gate, and atomic RAII `MicHandleGuard` accounting for optional dual-channel microphone capture.
- **Standalone Local RAG (`Bm25KnowledgeIndex`):**
  - Pure-Rust in-RAM BM25 (`k1 = 1.5, b = 0.75`) inverted index with zero external vector database or network dependency.
  - Indexes local `.md`/`.txt` notes, attached session documents, and live meeting transcripts automatically, and scrubs buffers via `zeroize` on session wipe.
  - Integration tests assert sub-5ms query latency across 250 indexed chunks.
- **Hexagonal Ports & Adapters:**
  - Core traits in `src-tauri/src/ports/mod.rs` (`AudioCapturePort`, `TranscriptionPort`, `KnowledgeIndexPort`, `SessionStorePort`, `LlmProvider`, `EventSink`) isolate domain logic from Tauri and network I/O.
  - Ships with `DeterministicMockTranscriber` and `DeterministicMockProvider` (grounded extractive synthesis with BM25 citations) as offline defaults, plus opt-in standard HTTP SSE adapters for OpenAI-compatible endpoints (including local Ollama) and Gemini REST API protected by `CircuitBreaker`, `PipelineFsm`, and `ModelCooldowns`.
- **Feature-Gated Cargo Profiles (`lite` vs `full`):**
  - **Default (`lite`):** Core `AudioGraphHost`, BM25 Local RAG, `DeterministicMockProvider`, and opt-in REST/SSE adapters with minimal crate surface.
  - **`full` (`--features full`):** Adds `local-whisper` (`whisper.cpp` loopback HTTP server manager), `streaming-stt` (Deepgram WebSocket streaming + ordered speculative chunk merger), and `raw-recorder` (16 kHz PCM16 WAV capture into the bounded `RamAttachmentStore`).
- **Privacy & Secret Hygiene:**
  - Credentials live inside `SecretString` (`ZeroizeOnDrop`, redacted `Debug`, `#[serde(skip_serializing)]`), are loaded via `ECHOGRAPH_*` environment variables, and are scrubbed from diagnostic logs by `logging::redact_secrets`.

## Verified Test Coverage (100% Offline)

All checks below run cleanly with zero API keys and zero external network calls:

| Suite | Command | Verified Result |
| :--- | :--- | :--- |
| TypeScript Typecheck | `npx tsc --noEmit` | 0 errors |
| Frontend Unit Tests | `npm test` (Vitest) | 4 passed, 0 failed |
| Frontend Production Build | `npm run build` | Passed (`vite build`) |
| Rust Lint (`lite` default) | `cargo clippy --all-targets -- -D warnings` | 0 warnings |
| Rust Tests (`lite` default) | `cargo test` | 52 passed (38 unit + 14 integration), 0 failed |
| Rust Lint (`full` features) | `cargo clippy --all-targets --features full -- -D warnings` | 0 warnings |
| Rust Tests (`full` features) | `cargo test --features full` | 56 passed (42 unit + 14 integration), 0 failed |

## Quickstart

### Prerequisites

- **Node.js** 20+ and **npm**
- **Rust** stable toolchain (`cargo`, `clippy`)
- On Windows: Tauri v2 desktop build prerequisites (WebView2 Runtime + MSVC Build Tools)

### Install & Run Verification Locally

```bash
# 1. Install frontend dependencies & run TypeScript / Vitest / Vite checks
npm install
npx tsc --noEmit
npm test
npm run build

# 2. Run Rust clippy & offline test suites (lite default + full feature profile)
cd src-tauri
cargo clippy --all-targets -- -D warnings
cargo test
cargo clippy --all-targets --features full -- -D warnings
cargo test --features full
```

### Launch the Desktop Application

```bash
# Lite profile (default)
npm run tauri dev

# Full profile (local-whisper + streaming-stt + raw-recorder)
npm run tauri dev -- --features full
```

## Configuration

Copy [`config.example.json`](config.example.json) if you want a custom baseline in your application data directory (or pass `--config-dir <path>` / place `portable.flag` beside the executable for portable storage).

External STT and LLM adapters remain disabled unless explicitly selected and configured through environment variables:

| Environment Variable | Purpose |
| :--- | :--- |
| `ECHOGRAPH_LLM_BASE_URL` | Optional OpenAI-compatible endpoint (e.g., `http://localhost:11434/v1/chat/completions` for local Ollama) |
| `ECHOGRAPH_LLM_API_KEY` | Optional Bearer/API key for cloud OpenAI-compatible or Gemini REST synthesis |
| `ECHOGRAPH_LLM_MODEL` | Optional model override (default: `gpt-4o-mini`) |
| `ECHOGRAPH_STT_BASE_URL` | Optional OpenAI-compatible `/v1/audio/transcriptions` endpoint |
| `ECHOGRAPH_STT_API_KEY` | Optional API key for cloud REST transcription |
| `ECHOGRAPH_DEEPGRAM_API_KEY` | Optional Deepgram key for WebSocket streaming (`--features full`) |

## Scope & Non-Goals

- **Primary OS Target:** Real-time system loopback capture (`wasapi_loopback.rs` + COM `IMMNotificationClient`) is implemented natively for Windows WASAPI, with a `cpal` fallback path on other platforms. Non-Windows loopback capture requires OS-level virtual loopback routing (e.g., BlackHole or PipeWire monitor).
- **Local Retrieval Scope:** `Bm25KnowledgeIndex` provides lexical BM25 ranking over bounded UTF-8 notes and transcripts in RAM (capped at 600 chunks / 48 files) rather than dense neural embeddings or persistent vector databases.
- **No Unofficial Scrapers or Proprietary Runtime Bundling:** EchoGraph integrates exclusively with documented standard APIs and user-installed local binaries (`whisper-server` / Ollama) and never embeds model weights or credentials in the repository.

## License

Licensed under the [MIT License](LICENSE).
