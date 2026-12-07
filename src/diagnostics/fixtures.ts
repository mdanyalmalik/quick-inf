// Reference fixtures from qi-runtime's tools/reference/make_fixtures.py, by catalogue model, for the
// diagnostics pages (development only; not part of the app build).

import type { ChatTurn } from 'qi-runtime/runtime/contract';

// Their shapes, declared here: the fixtures live in qi-runtime's repository, not in its published package.
export interface TokenizerFixtures {
  source: { repo: string; revision: string; tokenizers: string };
  templateKwargs: Record<string, unknown>;
  text: { text: string; ids: number[] }[];
  chat: { messages: ChatTurn[]; rendered: string; ids: number[] }[];
  decode: { ids: number[]; text: string; textSkipSpecial: string }[];
}

export interface ReferenceFixtures {
  source: { repo: string; revision: string; artifact: string; onnxruntime: string; provider: string; topK: number; graph: Record<string, unknown> };
  cases: { messages: ChatTurn[]; promptIds: number[]; greedyIds: number[]; greedyText: string; topK: { ids: number[]; logits: number[] }[] }[];
}

const TOKENIZERS = import.meta.glob<TokenizerFixtures>('../tokenizer/__fixtures__/*-tokenizer.json', { eager: true, import: 'default' });
const REFERENCES = import.meta.glob<ReferenceFixtures>('../runtime/__fixtures__/*-reference.json', { eager: true, import: 'default' });

/** Fixture file prefixes, as in make_fixtures.py. */
const NAMES: Record<string, string> = {
  'smollm2-360m-instruct': 'smollm2',
  'qwen2.5-0.5b-instruct': 'qwen2.5-0.5b',
  'qwen3-0.6b': 'qwen3-0.6b',
  'smollm2-1.7b-instruct': 'smollm2-1.7b',
  'qwen2.5-1.5b-instruct': 'qwen2.5-1.5b',
  'qwen2.5-coder-1.5b-instruct': 'qwen2.5-coder-1.5b',
  'qwen3-1.7b': 'qwen3-1.7b',
  'qwen3-4b': 'qwen3-4b',
  'llama-3.2-1b-instruct': 'llama-3.2-1b',
  'llama-3.2-3b-instruct': 'llama-3.2-3b',
  'phi-4-mini-instruct': 'phi-4-mini',
  'phi-3.5-mini-instruct': 'phi-3.5-mini',
  'qwen3.5-0.8b': 'qwen3.5-0.8b',
  'qwen3.5-2b': 'qwen3.5-2b',
  'qwen3.5-4b': 'qwen3.5-4b',
  'ternary-bonsai-2-2b': 'ternary-bonsai-2-2b',
};

export function tokenizerFixturesFor(modelId: string): TokenizerFixtures | undefined {
  const name = NAMES[modelId];
  return name ? TOKENIZERS[`../tokenizer/__fixtures__/${name}-tokenizer.json`] : undefined;
}

/** The reference made from the file of `precision` where there is one, else the q4f16 one. */
export function referenceFor(modelId: string, precision: string): ReferenceFixtures | undefined {
  const name = NAMES[modelId];
  if (!name) return undefined;
  return REFERENCES[`../runtime/__fixtures__/${name}-${precision}-reference.json`] ?? REFERENCES[`../runtime/__fixtures__/${name}-q4f16-reference.json`];
}
