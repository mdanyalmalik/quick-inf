// Development: speech recognition bench. Loads ?model= and transcribes the clips of ?split= (written to the dev
// server's model cache by qi-runtime's tools/export/asr_eval.py clips), ?count= of them, in ?language= (default en;
// 'auto' detects). ?mode= passes pipelineOptions.transcriptMode (Cohere Transcribe: verbatim or clean); ?join=N
// transcribes every N clips as one recording (long audio: windowing and joining); ?sim=no-webgpu runs on the CPU.
// Results in window.__bench (bench.mjs --page asr-bench); asr_eval.py score turns them into a WER.

import { findAsrModel } from 'qi-runtime/catalogue/asr-models';
import { getRuntimeClient } from '../runtime-client';

const params = new URLSearchParams(location.search);
const modelId = params.get('model') ?? 'whisper-tiny';
const split = params.get('split') ?? 'librispeech_dummy';
const count = Number(params.get('count') ?? 1e9);
const language = params.get('language') ?? 'en';
const mode = params.get('mode');
const join = Number(params.get('join') ?? 1);

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => {
  state.log.push(line);
  out.textContent += line + '\n';
};

/** 16-bit mono PCM WAV → float32. */
function readWav(bytes: ArrayBuffer): Float32Array {
  const view = new DataView(bytes);
  let at = 12;
  while (at < view.byteLength) {
    const id = String.fromCharCode(...new Uint8Array(bytes, at, 4));
    const size = view.getUint32(at + 4, true);
    if (id === 'data') return Float32Array.from(new Int16Array(bytes.slice(at + 8, at + 8 + size)), (v) => v / 32768);
    at += 8 + size;
  }
  throw new Error('no data chunk');
}

async function run(): Promise<void> {
  if (!findAsrModel(modelId)) throw new Error(`Unknown speech recognition model ${modelId}`);
  const client = getRuntimeClient();
  const loadStart = performance.now();
  const loaded = await client.load(modelId);
  state.results.load = { ms: Math.round(performance.now() - loadStart), processor: loaded.processor, timings: loaded.timings };
  log(`loaded on the ${loaded.processor} in ${Math.round(performance.now() - loadStart)} ms`);
  const base = `/__models/asr-eval/${split}/`;
  const manifest = ((await (await fetch(base + 'manifest.json')).json()) as { file: string; text: string }[]).slice(0, count);
  const clips: unknown[] = [];
  for (let i = 0; i < manifest.length; i += join) {
    const group = manifest.slice(i, i + join);
    const parts = await Promise.all(group.map(async (clip) => readWav(await (await fetch(base + clip.file)).arrayBuffer())));
    const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    parts.reduce((at, p) => (audio.set(p, at), at + p.length), 0);
    const file = group.map((c) => c.file).join('+');
    const reference = group.map((c) => c.text).join(' ');
    const t = performance.now();
    const r = await client.transcribe({ audio, language, ...(mode ? { pipelineOptions: { transcriptMode: mode } } : {}) }).result;
    const ms = performance.now() - t;
    clips.push({ file, reference, text: r.text, language: r.language, seconds: r.seconds, ms, timings: r.timings });
    log(`${file} ${r.seconds.toFixed(1)} s in ${Math.round(ms)} ms: ${r.text}`);
  }
  state.results.clips = clips;
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
