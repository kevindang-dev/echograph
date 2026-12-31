import { useSyncExternalStore } from "react";
import type {
  AudioLevelPayload,
  KnowledgeHit,
  SessionSnapshot,
  SynthesisOutput,
  TranscriptEntry,
} from "../types";

export interface WorkspaceState {
  pipelineStatus: string;
  audioLevel: AudioLevelPayload;
  transcripts: TranscriptEntry[];
  ragHits: KnowledgeHit[];
  activeGenerationId: number;
  synthesisStreaming: boolean;
  synthesisText: string;
  lastSynthesis: SynthesisOutput | null;
  sessionTitle: string;
}

const INITIAL_AUDIO_LEVEL: AudioLevelPayload = {
  rms: 0,
  speechActive: false,
  deviceName: "",
  sampleRate: 16_000,
  channels: 1,
};

function createInitialState(): WorkspaceState {
  return {
    pipelineStatus: "idle",
    audioLevel: { ...INITIAL_AUDIO_LEVEL },
    transcripts: [],
    ragHits: [],
    activeGenerationId: 0,
    synthesisStreaming: false,
    synthesisText: "",
    lastSynthesis: null,
    sessionTitle: "Untitled Session",
  };
}

let state: WorkspaceState = createInitialState();
const listeners = new Set<() => void>();

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function getWorkspaceSnapshot(): WorkspaceState {
  return state;
}

export function subscribeWorkspace(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useWorkspaceStore(): WorkspaceState {
  return useSyncExternalStore(subscribeWorkspace, getWorkspaceSnapshot);
}

export const workspaceActions = {
  reset(): void {
    state = createInitialState();
    emitChange();
  },

  setPipelineStatus(status: string): void {
    if (state.pipelineStatus === status) return;
    state = { ...state, pipelineStatus: status };
    emitChange();
  },

  setAudioLevel(level: AudioLevelPayload): void {
    state = { ...state, audioLevel: level };
    emitChange();
  },

  appendTranscript(entry: TranscriptEntry): void {
    if (state.transcripts.some((item) => item.id === entry.id)) {
      return;
    }
    const next = [...state.transcripts, entry].slice(-250);
    state = { ...state, transcripts: next };
    emitChange();
  },

  hydrateFromSnapshot(snapshot: SessionSnapshot): void {
    state = {
      ...state,
      transcripts: snapshot.transcripts,
      sessionTitle: snapshot.context.title || "Untitled Session",
    };
    emitChange();
  },

  setRagHits(hits: KnowledgeHit[]): void {
    state = { ...state, ragHits: hits };
    emitChange();
  },

  appendSynthesisDelta(generationId: number, token: string): void {
    if (generationId < state.activeGenerationId) {
      return;
    }
    const isNewGen = generationId > state.activeGenerationId;
    state = {
      ...state,
      activeGenerationId: generationId,
      synthesisStreaming: true,
      synthesisText: isNewGen ? token : state.synthesisText + token,
    };
    emitChange();
  },

  completeSynthesis(
    generationId: number,
    fullText: string,
    output?: SynthesisOutput
  ): void {
    if (generationId < state.activeGenerationId) {
      return;
    }
    state = {
      ...state,
      activeGenerationId: generationId,
      synthesisStreaming: false,
      synthesisText: fullText,
      lastSynthesis: output ?? state.lastSynthesis,
    };
    emitChange();
  },

  setSynthesisResult(output: SynthesisOutput): void {
    state = {
      ...state,
      synthesisStreaming: false,
      synthesisText: output.text,
      lastSynthesis: output,
    };
    emitChange();
  },
};

export function formatRmsDbfs(rms: number): string {
  if (!Number.isFinite(rms) || rms <= 1e-6) {
    return "-inf dBFS";
  }
  const db = 20 * Math.log10(rms);
  return `${db.toFixed(1)} dBFS`;
}
