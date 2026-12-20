import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, expect, it, vi } from 'vitest';
import { api, type Registry } from './api';

// Optional local integration evidence; ordinary clones keep fixture unit tests.
const artifact = resolve(process.cwd(), '../artifacts/phase3_serving_contract_20261013.json');

afterEach(() => vi.unstubAllGlobals());

it.skipIf(!existsSync(artifact))('accepts the saved actual backend registry without changing its metrics', async () => {
  const saved = JSON.parse(readFileSync(artifact, 'utf8')) as { registry: Registry };
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(saved.registry), { status: 200 })));
  const result = await api.models();
  expect(result).toEqual(saved.registry);
  expect(result.models.length).toBeGreaterThan(0);
  expect(result.models.every((model) => (model.modality || 'text') === 'text')).toBe(true);
  expect(result.capabilities.image.available).toBe(false);
  expect(result.capabilities.multimodal.available).toBe(false);
});
