// A speech-to-text tab's transcript: the finished segments' text, saved per session (store/transcript-records.ts).

import { useSyncExternalStore } from 'react';
import { deleteTranscriptRecord, readTranscriptRecord, writeTranscriptRecord } from '../../../store/transcript-records';

export interface Transcript {
  segments: string[];
  /** The language setting it was last recorded with ('auto' or a code). */
  language: string;
  updatedAt: number;
}

const cache = new Map<string, Transcript | null>();
const listeners = new Set<() => void>();

function read(sessionId: string): Transcript | null {
  if (!cache.has(sessionId)) {
    const record = readTranscriptRecord(sessionId) as Transcript | null;
    cache.set(sessionId, record && Array.isArray(record.segments) ? record : null);
  }
  return cache.get(sessionId)!;
}

export const transcriptStore = {
  get: read,
  set(sessionId: string, transcript: Transcript): void {
    cache.set(sessionId, transcript);
    writeTranscriptRecord(sessionId, transcript);
    for (const l of listeners) l();
  },
  forget(sessionId: string): void {
    cache.delete(sessionId);
    deleteTranscriptRecord(sessionId);
    for (const l of listeners) l();
  },
  subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
};

export function useTranscript(sessionId: string): Transcript | null {
  return useSyncExternalStore(transcriptStore.subscribe, () => read(sessionId));
}
