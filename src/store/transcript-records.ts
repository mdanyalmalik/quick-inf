// Where a speech-to-text tab's transcript lives: localStorage, one key per session (text only, no audio). Used by the
// transcribe tab (src/ui/workspaces/transcribe/transcript-store.ts).

export const transcriptRecordKey = (sessionId: string) => `quick-inf:transcript-session:${sessionId}`;

/** The saved record, as stored (unchecked), or null. */
export function readTranscriptRecord(sessionId: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(transcriptRecordKey(sessionId)) ?? 'null');
  } catch {
    return null;
  }
}

export function writeTranscriptRecord(sessionId: string, record: unknown): void {
  try {
    localStorage.setItem(transcriptRecordKey(sessionId), JSON.stringify(record));
  } catch {
    // Storage full or blocked: kept for this visit.
  }
}

export function deleteTranscriptRecord(sessionId: string): void {
  try {
    localStorage.removeItem(transcriptRecordKey(sessionId));
  } catch {
    // Nothing to do.
  }
}
