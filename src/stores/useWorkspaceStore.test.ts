import { beforeEach, describe, expect, it } from "vitest";
import {
  formatRmsDbfs,
  getWorkspaceSnapshot,
  workspaceActions,
} from "./useWorkspaceStore";

describe("useWorkspaceStore", () => {
  beforeEach(() => {
    workspaceActions.reset();
  });

  it("appends transcripts without duplicating identical IDs", () => {
    const entry = {
      id: 1,
      timestampMs: 1700000000000,
      channel: "system",
      text: "BM25 retrieval stays under 5ms on 250 chunks.",
      sttProvider: "deterministic_mock_stt",
      sttMs: 1,
    };
    workspaceActions.appendTranscript(entry);
    workspaceActions.appendTranscript(entry);
    expect(getWorkspaceSnapshot().transcripts).toHaveLength(1);
    expect(getWorkspaceSnapshot().transcripts[0].text).toContain("BM25");
  });

  it("enforces monotonic generation gating during streaming synthesis", () => {
    workspaceActions.appendSynthesisDelta(2, "Chunk A ");
    workspaceActions.appendSynthesisDelta(2, "Chunk B");
    // Stale generation 1 must be ignored.
    workspaceActions.appendSynthesisDelta(1, "STALE");
    expect(getWorkspaceSnapshot().synthesisText).toBe("Chunk A Chunk B");
    expect(getWorkspaceSnapshot().synthesisStreaming).toBe(true);

    // Newer generation 3 starts a fresh response buffer.
    workspaceActions.appendSynthesisDelta(3, "Fresh Summary");
    expect(getWorkspaceSnapshot().activeGenerationId).toBe(3);
    expect(getWorkspaceSnapshot().synthesisText).toBe("Fresh Summary");

    workspaceActions.completeSynthesis(3, "Fresh Summary Complete");
    expect(getWorkspaceSnapshot().synthesisStreaming).toBe(false);
    expect(getWorkspaceSnapshot().synthesisText).toBe("Fresh Summary Complete");
  });

  it("hydrates session snapshot and wipes cleanly on reset", () => {
    workspaceActions.hydrateFromSnapshot({
      context: {
        active: true,
        title: "Audio Engine Review",
        tags: ["Rust", "WASAPI"],
        referenceDocNames: ["spec.md"],
      },
      transcriptCount: 1,
      transcripts: [
        {
          id: 7,
          timestampMs: 1700000001000,
          channel: "system",
          text: "Verify ring buffer frame alignment.",
          sttProvider: "manual_input",
          sttMs: 0,
        },
      ],
      turnCount: 0,
      recentTurns: [],
    });

    expect(getWorkspaceSnapshot().sessionTitle).toBe("Audio Engine Review");
    expect(getWorkspaceSnapshot().transcripts).toHaveLength(1);

    workspaceActions.reset();
    expect(getWorkspaceSnapshot().transcripts).toHaveLength(0);
    expect(getWorkspaceSnapshot().sessionTitle).toBe("Untitled Session");
  });

  it("formats RMS values into dBFS safely", () => {
    expect(formatRmsDbfs(0)).toBe("-inf dBFS");
    expect(formatRmsDbfs(1.0)).toBe("0.0 dBFS");
    expect(formatRmsDbfs(0.1)).toBe("-20.0 dBFS");
  });
});
