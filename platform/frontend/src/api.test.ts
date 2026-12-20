import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api, percentage, request, validatePrediction } from './api';
import type { Prediction } from './api';

afterEach(() => vi.unstubAllGlobals());
const validPrediction: Prediction = {
  model_id: 'test-model', model_name: 'Contract fixture', task: 'binary', label: 'True', label_id: 1,
  probabilities: [{ label: 'Fake', label_id: 0, probability: .25 }, { label: 'True', label_id: 1, probability: .75 }],
  model_score: .75, uncertainty: 'uncalibrated_model_score', warnings: [],
  input: { token_count: 3, unknown_token_ratio: 0, truncated: false }, latency_ms: 12,
};
describe('API client', () => {
  it('preserves the real response and sends the selected model ID', async () => {
    const payload = { model_id: 'real-model', model_score: .62 };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(payload), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    expect(await request('/predict/text', { text: 'A title', model_id: 'real-model' })).toEqual(payload);
    expect(fetchMock).toHaveBeenCalledWith('/api/predict/text', expect.objectContaining({ method: 'POST', body: '{"text":"A title","model_id":"real-model"}' }));
  });
  it('surfaces structured unavailable reasons', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: { code: 'model_unavailable', reason: 'Not trained yet.' } }), { status: 503 })));
    await expect(request('/predict/image', {})).rejects.toMatchObject({ message: 'Not trained yet.', status: 503, code: 'model_unavailable' });
  });
  it('surfaces FastAPI input validation errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: [{ msg: 'Text must not be blank' }] }), { status: 422 })));
    await expect(request('/predict/text', {})).rejects.toThrow('Text must not be blank');
  });
  it('turns network errors into actionable connection errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(request('/health')).rejects.toBeInstanceOf(ApiError);
  });
  it('leaves unknown metrics empty', () => {
    expect(percentage(undefined)).toBe('—');
    expect(percentage(Number.NaN)).toBe('—');
    expect(percentage(-.1)).toBe('—');
    expect(percentage(1.1)).toBe('—');
    expect(percentage(.61234)).toBe('61.2%');
  });
  it('accepts complete legacy predictions with omitted or null reliability', () => {
    expect(validatePrediction(validPrediction)).toEqual(validPrediction);
    expect(validatePrediction({ ...validPrediction, reliability: null }).reliability).toBeNull();
  });
  it('preserves supplied reliability evidence without fabricating or modifying it', () => {
    const reliability = { calibrated: true, temperature: 1.4, status: 'low_confidence' as const, abstain: true, reason: 'Below saved threshold.', threshold: .8, validation_evidence: { calibration_samples: 50 } };
    expect(validatePrediction({ ...validPrediction, reliability }).reliability).toEqual(reliability);
    expect(validatePrediction({ ...validPrediction, reliability: { ...reliability, calibrated: false, abstain: true, threshold: null, validation_evidence: null } }).reliability?.validation_evidence).toBeNull();
  });
  it('rejects incomplete predictions so the UI can display an error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ model_id: 'broken' }), { status: 200 })));
    await expect(api.predict('A title', 'broken')).rejects.toMatchObject({ code: 'invalid_response' });
  });
  it('rejects invalid or inconsistent probability vectors', () => {
    expect(() => validatePrediction({ ...validPrediction, probabilities: [{ label: 'Fake', label_id: 0, probability: .8 }, { label: 'True', label_id: 1, probability: .8 }] })).toThrow(ApiError);
    expect(() => validatePrediction({ ...validPrediction, model_score: .9 })).toThrow(ApiError);
  });
  it('rejects invalid reliability metadata without presenting certainty', () => {
    expect(() => validatePrediction({ ...validPrediction, reliability: { calibrated: true, temperature: 0, status: 'supported', abstain: false, reason: '', threshold: null } })).toThrow(ApiError);
  });
  it('rejects malformed model registries and health responses', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}', { status: 200 })));
    await expect(api.models()).rejects.toMatchObject({ code: 'invalid_response' });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}', { status: 200 })));
    await expect(api.health()).rejects.toMatchObject({ code: 'invalid_response' });
  });
  it.each([
    { metrics: { test: { confusion_matrix: { length: 2 } } } },
    { metrics: { test: { confusion_matrix: [[1, 2], null] } } },
    { metrics: { test: { per_class: { '0': null } } } },
    { metrics: { validation: { macro_f1: 1.2 } } },
    { metrics: { test: { sample_count: -1 } } },
    { history: { length: 2 } },
    { history: [{ epoch: 1, training_loss: '0.3', validation_loss: .4 }] },
    { labels: { '0': { name: 'Fake' } } },
    { task: ['binary'] },
    { modality: ['text'] },
  ])('rejects malformed chart data before rendering the model lab: %j', async (change) => {
    const model = { id: 'test-model', name: 'Contract fixture', architecture: 'cnn', task: 'binary', status: 'ready', metrics: {}, ...change };
    const registry = { models: [model], selected_model_id: 'test-model', capabilities: {
      text: { available: true }, image: { available: false }, multimodal: { available: false },
    } };
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(registry), { status: 200 })));
    await expect(api.models()).rejects.toMatchObject({ code: 'invalid_response' });
  });
  it('preserves valid saved chart metrics, label order and history without changing values', async () => {
    const registry = { models: [{ id: 'test-model', name: 'Contract fixture', architecture: 'cnn', task: 'binary', status: 'ready',
      labels: { '0': 'Fake', '1': 'True' }, metrics: { test: { accuracy: .8, macro_f1: .79, sample_count: 20,
        confusion_matrix: [[8, 2], [2, 8]], per_class: { '0': { precision: .8, recall: .8, 'f1-score': .8, support: 10 } } } },
      history: [{ epoch: 1, training_loss: .5, validation_loss: .6 }],
    }], selected_model_id: 'test-model', capabilities: {
      text: { available: true }, image: { available: false }, multimodal: { available: false },
    } };
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(registry), { status: 200 })));
    expect(await api.models()).toEqual(registry);
  });
  it.each(['text', 'image', 'multimodal'] as const)('rejects a %s result from a different model than selected', async (modality) => {
    const prediction = { ...validPrediction, modality, input: { ...validPrediction.input,
      image_width: 320, image_height: 240, image_bytes: 1200 } };
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(prediction), { status: 200 })));
    const result = modality === 'text' ? api.predict('A title', 'selected-model')
      : modality === 'image' ? api.predictImage('data:image/png;base64,fixture', 'selected-model')
        : api.predictMultimodal('A title', 'data:image/png;base64,fixture', 'selected-model');
    await expect(result).rejects.toMatchObject({ code: 'invalid_response' });
  });
  it('posts verified image diagnostics to the image endpoint with the selected model', async () => {
    const prediction = { ...validPrediction, model_id: 'image-model', modality: 'image', input: { image_width: 320, image_height: 240, image_bytes: 1200 } };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(prediction), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    expect(await api.predictImage('data:image/png;base64,fixture', 'image-model')).toEqual(prediction);
    expect(fetchMock).toHaveBeenCalledWith('/api/predict/image', expect.objectContaining({ method: 'POST', body: JSON.stringify({ image_base64: 'data:image/png;base64,fixture', model_id: 'image-model' }) }));
  });
  it('posts paired text and image without an external image URL', async () => {
    const prediction = { ...validPrediction, model_id: 'fusion-model', modality: 'multimodal', input: { ...validPrediction.input, image_width: 320, image_height: 240, image_bytes: 1200 } };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(prediction), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    expect(await api.predictMultimodal('A title', 'data:image/png;base64,fixture', 'fusion-model')).toEqual(prediction);
    expect(fetchMock).toHaveBeenCalledWith('/api/predict/multimodal', expect.objectContaining({ body: JSON.stringify({ text: 'A title', image_base64: 'data:image/png;base64,fixture', model_id: 'fusion-model' }) }));
  });
  it('rejects media predictions without real dimensions or with a mismatched modality', () => {
    expect(() => validatePrediction({ ...validPrediction, modality: 'image' }, 'image')).toThrow(ApiError);
    expect(() => validatePrediction({ ...validPrediction, modality: 'image', input: { image_width: 0, image_height: 240, image_bytes: 1200 } }, 'image')).toThrow(ApiError);
    expect(() => validatePrediction(validPrediction, 'multimodal')).toThrow(ApiError);
  });
  it('rejects multimodal predictions without text preprocessing diagnostics', () => {
    expect(() => validatePrediction({ ...validPrediction, modality: 'multimodal', input: { image_width: 320, image_height: 240, image_bytes: 1200 } }, 'multimodal')).toThrow(ApiError);
  });
});
