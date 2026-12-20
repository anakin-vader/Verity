export type Modality = 'text' | 'image' | 'multimodal';

export interface Metrics {
  accuracy?: number;
  macro_f1?: number;
  weighted_f1?: number;
  f1?: number;
  loss?: number;
  samples?: number;
  support?: number;
  confusion_matrix?: number[][];
  per_class?: Record<string, { precision?: number; recall?: number; 'f1-score'?: number; support?: number }>;
  [key: string]: unknown;
}

export interface Model {
  id: string;
  name: string;
  architecture: string;
  modality?: Modality;
  task: 'binary' | 'six_class';
  status: string;
  selected?: boolean;
  experimental?: boolean;
  quality?: { tier?: string; limitations?: string[] };
  labels?: Record<string, string>;
  paired_evaluation_cohort?: Record<string, unknown>;
  metrics: { validation?: Metrics; validation_evaluation?: Metrics; test?: Metrics };
  training?: Record<string, unknown>;
  history?: { epoch: number; training_loss: number; validation_loss: number; validation_macro_f1: number; validation_accuracy: number }[];
}

export interface PairedModel {
  id: string;
  name: string;
  modality: Modality;
  task: 'binary' | 'six_class';
  metrics: Metrics;
  quality: { tier: string; limitations: string[] };
  experimental: boolean;
}
export interface PairedEvaluations {
  available: boolean;
  environment?: 'private_staging' | 'production';
  reason?: string;
  scope?: string;
  source?: string;
  cohorts?: { evaluation: { sample_count: number; id_sha256: string }; test: { sample_count: number; id_sha256: string } };
  tasks?: Record<'binary' | 'six_class', { labels: Record<string, string>; models: PairedModel[] }>;
}

export interface Capability { available: boolean; reason?: string | null }
export interface Registry {
  models: Model[];
  selected_model_id: string | null;
  selected_six_class_model_id?: string | null;
  selected_image_model_id?: string | null;
  selected_image_six_class_model_id?: string | null;
  selected_multimodal_model_id?: string | null;
  selected_multimodal_six_class_model_id?: string | null;
  capabilities: { text: Capability; image: Capability; multimodal: Capability };
}
export interface Health {
  status: string;
  text_available: boolean;
  image_available: boolean;
  multimodal_available: boolean;
  reason?: string | null;
}
export interface Analytics {
  dataset: Record<string, unknown> | null;
  experiments: Model[];
  training_scope: Record<string, unknown> | null;
  available: boolean;
}
export interface Prediction {
  model_id: string;
  model_name: string;
  modality?: Modality;
  task: 'binary' | 'six_class';
  label: string;
  label_id: number;
  probabilities: { label: string; label_id: number; probability: number }[];
  model_score: number;
  uncertainty: string;
  warnings: string[];
  input: { token_count?: number; unknown_token_ratio?: number; truncated?: boolean; image_width?: number; image_height?: number; image_bytes?: number };
  latency_ms: number;
  reliability?: {
    calibrated: boolean;
    temperature: number;
    status: 'supported' | 'low_confidence' | 'unfamiliar_input' | 'outside_training_scope';
    abstain: boolean;
    reason: string;
    threshold: number | null;
    validation_evidence?: Record<string, unknown> | null;
  } | null;
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number, public readonly code?: string) {
    super(message);
    this.name = 'ApiError';
  }
}

const record = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value);
const finiteScore = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
const sampleCount = (value: unknown) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;

/** Validate fields consumed by the model charts before they reach React. */
function validMetrics(value: unknown, classes: number): boolean {
  if (!record(value)) return false;
  if (['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'f1', 'ece'].some((key) => value[key] != null && !finiteScore(value[key]))) return false;
  if (['sample_count', 'samples', 'support'].some((key) => value[key] != null && !sampleCount(value[key]))) return false;
  const matrix = value.confusion_matrix;
  if (matrix != null && (!Array.isArray(matrix) || matrix.length !== classes || matrix.some((row) => !Array.isArray(row)
    || row.length !== classes || row.some((count) => !sampleCount(count))))) return false;
  const perClass = value.per_class;
  return perClass == null || (record(perClass) && Object.values(perClass).every((metrics) => record(metrics)
    && ['precision', 'recall', 'f1-score'].every((key) => metrics[key] == null || finiteScore(metrics[key]))
    && (metrics.support == null || sampleCount(metrics.support))));
}

function validModel(model: unknown): model is Model {
  if (!record(model) || typeof model.id !== 'string' || !model.id || typeof model.name !== 'string' || !model.name
    || typeof model.architecture !== 'string' || typeof model.task !== 'string' || !['binary', 'six_class'].includes(model.task)
    || (model.modality !== undefined && (typeof model.modality !== 'string' || !['text', 'image', 'multimodal'].includes(model.modality)))
    || typeof model.status !== 'string' || !record(model.metrics)
    || (model.selected !== undefined && typeof model.selected !== 'boolean')
    || (model.labels != null && (!record(model.labels) || Object.values(model.labels).some((label) => typeof label !== 'string' || !label)))
    || (model.training != null && !record(model.training))
    || (model.experimental != null && typeof model.experimental !== 'boolean')
    || (model.quality != null && (!record(model.quality)
      || (model.quality.tier != null && typeof model.quality.tier !== 'string')
      || (model.quality.limitations != null && (!Array.isArray(model.quality.limitations) || !model.quality.limitations.every((item) => typeof item === 'string')))))) return false;
  const classes = model.task === 'binary' ? 2 : 6;
  const metrics = model.metrics;
  if (['validation', 'validation_evaluation', 'test'].some((split) => metrics[split] != null && !validMetrics(metrics[split], classes))) return false;
  return model.history == null || (Array.isArray(model.history) && model.history.every((epoch) => record(epoch)
    && sampleCount(epoch.epoch) && Number(epoch.epoch) > 0
    && ['training_loss', 'validation_loss'].every((key) => typeof epoch[key] === 'number' && Number.isFinite(epoch[key]) && Number(epoch[key]) >= 0)));
}

export async function request<T>(path: string, body?: unknown): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45_000);
  try {
    const response = await fetch(`/api${path}`, {
      signal: controller.signal,
      ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
    });
    const data = await response.json().catch(() => null) as { detail?: unknown } | null;
    if (!response.ok) {
      let message = 'The request could not be completed. Please try again.';
      let code: string | undefined;
      if (typeof data?.detail === 'string') message = data.detail;
      else if (data?.detail && typeof data.detail === 'object' && !Array.isArray(data.detail)) {
        const detail = data.detail as { message?: string; reason?: string; code?: string };
        message = detail.message || detail.reason || message;
        code = detail.code;
      } else if (Array.isArray(data?.detail)) {
        message = data.detail.map((item: { msg?: string }) => item.msg || 'Invalid input').join('; ');
      }
      throw new ApiError(message, response.status, code);
    }
    if (data === null) throw new ApiError('The server returned an invalid response.', response.status);
    return data as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof Error && error.name === 'AbortError') throw new ApiError('The request timed out. Please try again.', 0);
    throw new ApiError('Cannot connect to the API. Check the local server and frontend proxy configuration, then reconnect.', 0);
  } finally {
    clearTimeout(timeout);
  }
}

export const api = {
  health: async () => {
    const value = await request<Health>('/health');
    if (!value || typeof value.status !== 'string' || ['text_available', 'image_available', 'multimodal_available'].some((key) => typeof value[key as keyof Health] !== 'boolean')) {
      throw new ApiError('The API health response is invalid. Please reconnect.', 200, 'invalid_response');
    }
    return value;
  },
  models: async () => {
    const value = await request<Registry>('/models');
    if (!value || !Array.isArray(value.models) || !value.capabilities || ['text', 'image', 'multimodal'].some((key) => {
      const capability = value.capabilities[key as keyof Registry['capabilities']];
      return !capability || typeof capability.available !== 'boolean' || (capability.reason != null && typeof capability.reason !== 'string');
    }) || value.models.some((model) => !validModel(model)) || new Set(value.models.map((model) => model.id)).size !== value.models.length) {
      throw new ApiError('The model registry response is invalid. Please reconnect.', 200, 'invalid_response');
    }
    return value;
  },
  analytics: () => request<Analytics>('/analytics'),
  evaluations: async () => validatePairedEvaluations(await request<PairedEvaluations>('/evaluations/paired')),
  predict: async (text: string, modelId: string) => validatePrediction(await request<Prediction>('/predict/text', { text, model_id: modelId }), 'text', modelId),
  predictImage: async (imageBase64: string, modelId: string) => validatePrediction(await request<Prediction>('/predict/image', { image_base64: imageBase64, model_id: modelId }), 'image', modelId),
  predictMultimodal: async (text: string, imageBase64: string, modelId: string) => validatePrediction(await request<Prediction>('/predict/multimodal', { text, image_base64: imageBase64, model_id: modelId }), 'multimodal', modelId),
};

/** Fail closed on malformed cohort evidence; this optional view never changes model availability. */
export function validatePairedEvaluations(value: PairedEvaluations): PairedEvaluations {
  const invalid = () => { throw new ApiError('Matched-cohort evaluation evidence is unavailable or invalid. No comparison has been displayed.', 200, 'invalid_response'); };
  if (!record(value) || typeof value.available !== 'boolean') return invalid();
  if (value.environment != null && !['private_staging', 'production'].includes(value.environment)) return invalid();
  if (!value.available) {
    if (value.reason != null && typeof value.reason !== 'string') return invalid();
    return value;
  }
  if (typeof value.scope !== 'string' || !value.scope || typeof value.source !== 'string' || !value.source
    || !record(value.cohorts) || !record(value.tasks)) return invalid();
  for (const split of ['evaluation', 'test'] as const) {
    const cohort = value.cohorts[split];
    if (!record(cohort) || !sampleCount(cohort.sample_count) || cohort.sample_count === 0
      || typeof cohort.id_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(cohort.id_sha256)) return invalid();
  }
  if (value.cohorts.evaluation.id_sha256 === value.cohorts.test.id_sha256) return invalid();
  for (const task of ['binary', 'six_class'] as const) {
    const group = value.tasks[task];
    const classes = task === 'binary' ? 2 : 6;
    if (!record(group) || !record(group.labels) || Object.keys(group.labels).length !== classes
      || Array.from({ length: classes }, (_, id) => String(id)).some((id) => typeof group.labels[id] !== 'string' || !group.labels[id])
      || !Array.isArray(group.models) || !group.models.length) return invalid();
    const ids = new Set<string>();
    for (const model of group.models) {
      if (!record(model) || typeof model.id !== 'string' || !model.id || ids.has(model.id)
        || typeof model.name !== 'string' || !model.name || !['text', 'image', 'multimodal'].includes(String(model.modality))
        || model.task !== task || typeof model.experimental !== 'boolean' || !validMetrics(model.metrics, classes)
        || ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1'].some((key) => !finiteScore((model.metrics as Record<string, unknown>)[key]))
        || !record(model.quality) || typeof model.quality.tier !== 'string'
        || !Array.isArray(model.quality.limitations) || !model.quality.limitations.every((item) => typeof item === 'string')) return invalid();
      ids.add(model.id);
      const matrix = model.metrics.confusion_matrix;
      if (matrix && matrix.flat().reduce((sum: number, count: number) => sum + count, 0) !== value.cohorts.test.sample_count) return invalid();
    }
  }
  return value;
}

/** Reject incomplete predictions instead of displaying a misleading result. */
export function validatePrediction(value: Prediction, expectedModality?: Modality, expectedModelId?: string): Prediction {
  const score = (item: unknown): item is number => typeof item === 'number' && Number.isFinite(item) && item >= 0 && item <= 1;
  const nonnegative = (item: unknown): item is number => typeof item === 'number' && Number.isFinite(item) && item >= 0;
  const invalid = () => { throw new ApiError('The API returned an incomplete or invalid prediction. No result has been displayed. Please reconnect and try again.', 200, 'invalid_response'); };
  if (!value || typeof value !== 'object') return invalid();
  if (expectedModelId && value.model_id !== expectedModelId) return invalid();
  const modality = value.modality || 'text';
  if (!['text', 'image', 'multimodal'].includes(modality) || (expectedModality && expectedModality !== modality)) return invalid();
  if (!['binary', 'six_class'].includes(value.task) || typeof value.model_id !== 'string' || !value.model_id
    || typeof value.model_name !== 'string' || !value.model_name || typeof value.label !== 'string' || !value.label
    || !Number.isInteger(value.label_id) || !score(value.model_score) || !nonnegative(value.latency_ms)
    || typeof value.uncertainty !== 'string' || !Array.isArray(value.warnings) || !value.warnings.every((warning) => typeof warning === 'string')
    || !value.input) return invalid();
  if (modality !== 'image' && (!Number.isInteger(value.input.token_count) || !nonnegative(value.input.token_count)
    || !score(value.input.unknown_token_ratio) || typeof value.input.truncated !== 'boolean')) return invalid();
  if (modality !== 'text' && (!Number.isInteger(value.input.image_width) || !nonnegative(value.input.image_width) || value.input.image_width === 0
    || !Number.isInteger(value.input.image_height) || !nonnegative(value.input.image_height) || value.input.image_height === 0
    || !Number.isInteger(value.input.image_bytes) || !nonnegative(value.input.image_bytes) || value.input.image_bytes === 0)) return invalid();
  const count = value.task === 'binary' ? 2 : 6;
  if (!Array.isArray(value.probabilities) || value.probabilities.length !== count
    || value.probabilities.some((item) => !item || typeof item.label !== 'string' || !item.label || !Number.isInteger(item.label_id)
      || item.label_id < 0 || item.label_id >= count || !score(item.probability))
    || new Set(value.probabilities.map((item) => item.label_id)).size !== count
    || Math.abs(value.probabilities.reduce((sum, item) => sum + item.probability, 0) - 1) > .001) return invalid();
  const predicted = value.probabilities.find((item) => item.label_id === value.label_id);
  if (!predicted || predicted.label !== value.label || Math.abs(predicted.probability - value.model_score) > .001) return invalid();
  if (value.reliability != null) {
    const reliability = value.reliability;
    if (!reliability || typeof reliability.calibrated !== 'boolean' || !nonnegative(reliability.temperature) || reliability.temperature === 0
      || !['supported', 'low_confidence', 'unfamiliar_input', 'outside_training_scope'].includes(reliability.status)
      || typeof reliability.abstain !== 'boolean' || typeof reliability.reason !== 'string'
      || (reliability.threshold !== null && !score(reliability.threshold))
      || (reliability.validation_evidence != null && (typeof reliability.validation_evidence !== 'object' || Array.isArray(reliability.validation_evidence)))) return invalid();
  }
  return value;
}

export function percentage(value: unknown, digits = 1): string {
  return finiteScore(value) ? `${(Number(value) * 100).toFixed(digits)}%` : '—';
}
