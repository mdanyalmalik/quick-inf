// Per-model load options the person sets under Advanced on the load panel (ModelLoadPanel.tsx): which accelerator
// runs an image model (WebNN, the browser's route to OpenVINO on Intel, or WebGPU; qi-runtime onnx/webnn.ts) and
// LoRA adapters for models that take them (qi-runtime image/lora.ts). The accelerator choice is kept in
// localStorage, adapters (their files) in the app's IndexedDB. Loads pass them as RuntimeClient.load's `options`.

import { useEffect, useSyncExternalStore } from 'react';
import { ACCELERATOR_OPTION, type Accelerator } from 'qi-runtime/runtime/onnx/webnn';
import { LORA_OPTION, type LoraInput } from 'qi-runtime/runtime/image/lora';
import type { PipelineOptions } from 'qi-runtime/runtime/contract';
import { appDb, dbDelete, dbPut } from '../../store/app-db';

export interface SavedAdapter {
  id: string;
  modelId: string;
  name: string;
  file: Blob;
  strength: number;
  enabled: boolean;
  addedAt: number;
}

const ACCELERATOR_KEY = (modelId: string) => `qi.accelerator.${modelId}`;
const listeners = new Set<() => void>();
const adapters = new Map<string, SavedAdapter[]>();
const loading = new Map<string, Promise<void>>();
let version = 0;

function changed(): void {
  version++;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function acceleratorFor(modelId: string): Accelerator {
  try {
    const value = localStorage.getItem(ACCELERATOR_KEY(modelId));
    return value === 'webnn-gpu' || value === 'webnn-npu' ? value : 'auto';
  } catch {
    return 'auto';
  }
}

export function setAccelerator(modelId: string, value: Accelerator): void {
  try {
    if (value === 'auto') localStorage.removeItem(ACCELERATOR_KEY(modelId));
    else localStorage.setItem(ACCELERATOR_KEY(modelId), value);
  } catch {
    // Private windows may refuse storage: the choice lasts for this page only.
  }
  changed();
}

function loadAdapters(modelId: string): Promise<void> {
  let promise = loading.get(modelId);
  if (!promise) {
    promise = appDb
      .getAllByIndex<SavedAdapter>('adapters', 'byModel', IDBKeyRange.only(modelId))
      .catch(() => [])
      .then((found) => {
        adapters.set(modelId, found.sort((a, b) => a.addedAt - b.addedAt));
        changed();
      });
    loading.set(modelId, promise);
  }
  return promise;
}

export function adaptersFor(modelId: string): SavedAdapter[] {
  return adapters.get(modelId) ?? [];
}

export async function addAdapter(modelId: string, file: File): Promise<void> {
  await loadAdapters(modelId);
  const adapter: SavedAdapter = {
    id: crypto.randomUUID(),
    modelId,
    name: file.name.replace(/\.safetensors$/i, ''),
    file,
    strength: 1,
    enabled: true,
    addedAt: Date.now(),
  };
  await dbPut('adapters', adapter);
  adapters.set(modelId, [...adaptersFor(modelId), adapter]);
  changed();
}

export async function updateAdapter(adapter: SavedAdapter, change: Partial<Pick<SavedAdapter, 'strength' | 'enabled'>>): Promise<void> {
  const next = { ...adapter, ...change };
  adapters.set(
    adapter.modelId,
    adaptersFor(adapter.modelId).map((a) => (a.id === adapter.id ? next : a)),
  );
  changed();
  await dbPut('adapters', next);
}

export async function removeAdapter(adapter: SavedAdapter): Promise<void> {
  adapters.set(
    adapter.modelId,
    adaptersFor(adapter.modelId).filter((a) => a.id !== adapter.id),
  );
  changed();
  await dbDelete('adapters', adapter.id);
}

/** The model's advanced options, kept up to date (adapters read from the database on first use). */
export function useAdvancedOptions(modelId: string): { accelerator: Accelerator; adapters: SavedAdapter[] } {
  useSyncExternalStore(subscribe, () => version);
  useEffect(() => {
    void loadAdapters(modelId);
  }, [modelId]);
  return { accelerator: acceleratorFor(modelId), adapters: adaptersFor(modelId) };
}

/** The options a load of this model passes (none when everything is at its default). */
export async function loadOptionsFor(modelId: string): Promise<PipelineOptions | undefined> {
  await loadAdapters(modelId);
  const accelerator = acceleratorFor(modelId);
  const loras: (LoraInput & { id: string })[] = adaptersFor(modelId)
    .filter((a) => a.enabled)
    .map((a) => ({ id: a.id, name: a.name, data: a.file, strength: a.strength }));
  const options: PipelineOptions = {};
  if (accelerator !== 'auto') options[ACCELERATOR_OPTION] = accelerator;
  if (loras.length) options[LORA_OPTION] = loras;
  return Object.keys(options).length ? options : undefined;
}
