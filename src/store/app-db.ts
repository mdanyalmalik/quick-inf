// The website's own IndexedDB stores, in the database it shares with its runtime ('quick-inf', see
// runtime-client.ts): chat sessions and their messages (src/conversations/), and each image or speech tab's output
// (src/ui/workspaces/). The runtime's stores (downloaded files, measurements) are the runtime's (qi-runtime/store/db).
//
// History: the stores were made by numbered upgrades when the runtime and the app were one codebase — 1 artifacts,
// 2 sessions + messages, 3 runs + deviceTests, 4 engineState (WebLLM, unused since 2026-10-11), 5 images,
// 6 speech. Databases are now opened by store (defineDatabase adds missing ones), so existing databases are used
// as they are.

import { committed, defineDatabase, done } from 'qi-runtime/store/db';

export type AppStore = 'sessions' | 'messages' | 'images' | 'speech' | 'adapters';

export const appDb = defineDatabase<AppStore>(
  () => 'quick-inf',
  [
    { name: 'sessions', keyPath: 'id' },
    { name: 'messages', keyPath: 'id', indexes: [{ name: 'bySession', keyPath: ['sessionId', 'seq'] }] },
    { name: 'images', keyPath: 'sessionId' },
    { name: 'speech', keyPath: 'sessionId' },
    // LoRA adapters the person added to image models (src/ui/models/advanced-options.ts).
    { name: 'adapters', keyPath: 'id', indexes: [{ name: 'byModel', keyPath: 'modelId' }] },
  ],
);

export const dbGet = appDb.get;
export const dbGetAll = appDb.getAll;
export const dbGetAllByIndex = appDb.getAllByIndex;
export const dbPut = appDb.put;
export const dbPutMany = appDb.putMany;
export const dbDeleteMany = appDb.deleteMany;
export const dbDelete = appDb.delete;

/** Index range covering every message of one session. */
export function sessionRange(sessionId: string): IDBKeyRange {
  return IDBKeyRange.bound([sessionId, -Infinity], [sessionId, Infinity]);
}

/**
 * Deletes a session record and all its messages (and its image or speech) in one transaction, so a
 * crash can't leave messages without their session (or the reverse).
 */
export async function dbDeleteSession(sessionId: string): Promise<void> {
  const db = await appDb.open();
  const tx = db.transaction(['sessions', 'messages', 'images', 'speech'], 'readwrite');
  tx.objectStore('sessions').delete(sessionId);
  tx.objectStore('images').delete(sessionId);
  tx.objectStore('speech').delete(sessionId);
  const index = tx.objectStore('messages').index('bySession');
  const request = index.openKeyCursor(sessionRange(sessionId));
  request.onsuccess = () => {
    const cursor = request.result;
    if (!cursor) return;
    tx.objectStore('messages').delete(cursor.primaryKey);
    cursor.continue();
  };
  await committed(tx);
}

/** Every session, message and saved image, read in one transaction (a consistent snapshot, for backups). */
export async function dbReadChats<S, M, I>(): Promise<{ sessions: S[]; messages: M[]; images: I[] }> {
  const db = await appDb.open();
  const tx = db.transaction(['sessions', 'messages', 'images']);
  const [sessions, messages, images] = await Promise.all([
    done(tx.objectStore('sessions').getAll()) as Promise<S[]>,
    done(tx.objectStore('messages').getAll()) as Promise<M[]>,
    done(tx.objectStore('images').getAll()) as Promise<I[]>,
  ]);
  return { sessions, messages, images };
}

/**
 * Adds chats in one transaction: `plan` gets the session ids already saved and
 * returns what to write, so nothing another tab saves in between is overwritten
 * and a failure leaves nothing half-restored.
 */
export async function dbImportChats<S, M, I, P extends { sessions: S[]; messages: M[]; images: I[] }>(
  plan: (existingIds: Set<string>) => P,
): Promise<P & { hadChats: boolean }> {
  const db = await appDb.open();
  const tx = db.transaction(['sessions', 'messages', 'images'], 'readwrite', { durability: 'strict' });
  const keys = await done(tx.objectStore('sessions').getAllKeys());
  const existing = new Set(keys.map(String));
  const result = plan(existing);
  for (const s of result.sessions) tx.objectStore('sessions').put(s);
  for (const m of result.messages) tx.objectStore('messages').put(m);
  for (const i of result.images) tx.objectStore('images').put(i);
  await committed(tx);
  return { ...result, hadChats: existing.size > 0 };
}
