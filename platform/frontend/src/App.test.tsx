import { fireEvent, render, screen, waitFor, cleanup, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App, { ClassMetrics, CohortProvenance, ModelLimitations, PredictionResult, UnavailableModality, normalizeDataset, taskDefaultModel } from './App';
import { api } from './api';
import type { Prediction } from './api';
import { readImageUpload } from './imageUpload';
import { evaluationFixture } from './evaluationFixture';

vi.mock('./api', async (importOriginal) => {
  const original = await importOriginal<typeof import('./api')>();
  return { ...original, api: { health: vi.fn(), models: vi.fn(), analytics: vi.fn(), evaluations: vi.fn(), predict: vi.fn(), predictImage: vi.fn(), predictMultimodal: vi.fn() } };
});

describe('final release safeguards and accessibility', () => {
  it('keeps text usable while the optional comparison report is still pending', async () => {
    vi.mocked(api.evaluations).mockReturnValue(new Promise(() => undefined));
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A title for the real request' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    await screen.findByText('CLASSIFICATION COMPLETE');
    expect(api.predict).toHaveBeenCalledWith('A title for the real request', 'test-cnn');
  });
  it('discloses private staging and preserves unavailable production media until activation', async () => {
    vi.mocked(api.evaluations).mockResolvedValue(evaluationFixture());
    render(<App />);
    await screen.findByText('PRIVATE STAGING');
    expect(screen.getByText(/production models and defaults are unchanged/)).toBeInTheDocument();
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.getByText('EVALUATED · AWAITING ACTIVATION APPROVAL')).toBeInTheDocument();
    expect(screen.getByText('Trained candidates evaluated')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeDisabled();
  });
  it('an optional report failure cannot break text inference or invent a comparison', async () => {
    vi.mocked(api.evaluations).mockRejectedValue(new Error('Malformed report'));
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Model lab' }));
    expect(await screen.findByText(/matched-cohort report could not be verified/)).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /matched public-test/ })).not.toBeInTheDocument();
    expect(screen.getByText('Fixture CNN', { selector: '.model-name strong' })).toBeInTheDocument();
  });
  it('provides roving focus, wraparound arrows and Home/End for modality tabs', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    const text = screen.getByRole('tab', { name: 'Text' });
    const image = screen.getByRole('tab', { name: 'Image' });
    const fusion = screen.getByRole('tab', { name: 'Multimodal' });
    expect(text).toHaveAttribute('tabindex', '0');
    expect(image).toHaveAttribute('tabindex', '-1');
    fireEvent.keyDown(text, { key: 'ArrowLeft' });
    expect(fusion).toHaveFocus(); expect(fusion).toHaveAttribute('aria-selected', 'true');
    fireEvent.keyDown(fusion, { key: 'Home' }); expect(text).toHaveFocus();
    fireEvent.keyDown(text, { key: 'ArrowRight' }); expect(image).toHaveFocus();
    fireEvent.keyDown(image, { key: 'End' }); expect(fusion).toHaveFocus();
    fireEvent.keyDown(fusion, { key: 'ArrowRight' }); expect(text).toHaveFocus();
  });
  it('contains mobile navigation focus and restores page scrolling and opener focus', async () => {
    document.body.style.overflow = 'auto';
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    const opener = screen.getByRole('button', { name: 'Open navigation' });
    fireEvent.click(opener);
    const dialog = screen.getByRole('dialog', { name: 'Workspace navigation' });
    const first = within(dialog).getByRole('button', { name: 'Verity home' });
    const last = within(dialog).getByRole('button', { name: 'Explore the approach' });
    expect(first).toHaveFocus(); expect(document.body.style.overflow).toBe('hidden');
    fireEvent.keyDown(first, { key: 'Tab', shiftKey: true }); expect(last).toHaveFocus();
    fireEvent.keyDown(last, { key: 'Tab' }); expect(first).toHaveFocus();
    fireEvent.keyDown(first, { key: 'Escape' });
    expect(opener).toHaveFocus(); expect(document.body.style.overflow).toBe('auto');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
  it('keeps an image-only True result explicitly tentative, even without reliability metadata', () => {
    render(<PredictionResult result={{ ...fixturePrediction, modality: 'image', input: { image_width: 320, image_height: 240, image_bytes: 1024 }, reliability: null }} />);
    expect(screen.getByText('Tentative image category')).toBeInTheDocument();
    expect(screen.getByText('TENTATIVE IMAGE CATEGORY')).toBeInTheDocument();
    expect(screen.getByText(/visual appearance cannot establish that a claim is true/)).toBeInTheDocument();
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
    expect(screen.queryByText('MODEL ABSTAINED')).not.toBeInTheDocument();
  });
  it('derives quality warnings from actual returned per-class recall and saved limitations', () => {
    render(<ModelLimitations model={{ id: 'image-fixture', name: 'Image fixture', architecture: 'resnet18', modality: 'image', task: 'binary', status: 'ready',
      metrics: { test: { per_class: { '0': { recall: .5057793345008756 } } } }, quality: { limitations: ['Saved category limitation.'] } }} />);
    expect(screen.getByText('50.58%')).toBeInTheDocument();
    expect(screen.getByText('Saved category limitation.')).toBeInTheDocument();
    expect(screen.getByText(/Image-only “True” results remain tentative/)).toBeInTheDocument();
  });
  it('keeps rare-class fusion caveats tied to returned recall and preserves abstention messaging', () => {
    render(<ModelLimitations model={{ id: 'fusion-fixture', name: 'Fusion fixture', architecture: 'fusion', modality: 'multimodal', task: 'six_class', status: 'ready',
      metrics: { test: { per_class: { '4': { recall: .33905579399141633 }, '3': { recall: .48066298342541436 } } } } }} />);
    expect(screen.getByText('33.91%')).toBeInTheDocument();
    expect(screen.getByText('48.07%')).toBeInTheDocument();
    expect(screen.getByText(/Validation-based abstention stays in effect/)).toBeInTheDocument();
  });
  it('never offers a ready-but-experimental model as a selectable default', () => {
    const registry = { selected_model_id: 'experiment', models: [
      { id: 'experiment', name: 'Experiment', architecture: 'cnn', task: 'binary' as const, status: 'ready', experimental: true, metrics: {} },
      { id: 'stable', name: 'Stable', architecture: 'cnn', task: 'binary' as const, status: 'ready', metrics: {} },
    ], capabilities: { text: { available: true }, image: { available: false }, multimodal: { available: false } } };
    expect(taskDefaultModel(registry, 'binary')).toBe('stable');
  });
});
vi.mock('./imageUpload', async (importOriginal) => ({ ...await importOriginal<typeof import('./imageUpload')>(), readImageUpload: vi.fn() }));

// Contract fixtures are deliberately limited to tests; the application has no mock data.
const fixturePrediction: Prediction = {
  model_id: 'test-cnn', model_name: 'Fixture CNN', task: 'binary', label: 'True', label_id: 1,
  probabilities: [{ label: 'Fake', label_id: 0, probability: .25 }, { label: 'True', label_id: 1, probability: .75 }],
  model_score: .75, uncertainty: 'This score is not calibrated.', warnings: [],
  input: { token_count: 4, unknown_token_ratio: 0, truncated: false }, latency_ms: 12,
};

beforeEach(() => {
  vi.mocked(api.health).mockResolvedValue({ status: 'ok', text_available: true, image_available: false, multimodal_available: false });
  vi.mocked(api.models).mockResolvedValue({
    models: [{ id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', metrics: { validation: { macro_f1: .6 } } }],
    selected_model_id: 'test-cnn',
    capabilities: { text: { available: true }, image: { available: false, reason: 'Image model has not been trained.' }, multimodal: { available: false, reason: 'Multimodal model has not been trained.' } },
  });
  vi.mocked(api.analytics).mockResolvedValue({ dataset: null, experiments: [], training_scope: null, available: false });
  vi.mocked(api.evaluations).mockResolvedValue({ available: false });
  vi.mocked(api.predict).mockResolvedValue(fixturePrediction);
  vi.mocked(readImageUpload).mockResolvedValue({ name: 'test.png', dataUrl: 'data:image/png;base64,dGVzdA==', type: 'image/png', bytes: 1024, width: 320, height: 240 });
});
afterEach(() => { cleanup(); vi.clearAllMocks(); });

describe('historical scope and vocabulary presentation corrections', () => {
  it('attributes the saved 300k cohort without assigning it to current defaults', async () => {
    const fingerprint = 'f0dfab1a83718902a31c379177ce9fcd7cc0df2dacd4ba6ec02130cc71a13b2a';
    const historical = { train_samples: 300000, validation_samples: 30000, test_samples: 20000,
      dataset_audit_sha256: fingerprint,
      validation_partitions: { tuning: { samples: 14906 }, calibration: { samples: 7538 }, evaluation: { samples: 7556 } } };
    const original = JSON.stringify(historical);
    vi.mocked(api.analytics).mockResolvedValue({ dataset: null, experiments: [], available: true, training_scope: historical });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Data observatory' }));
    const attribution = screen.getByRole('note', { name: 'Historical training-scope attribution' });
    expect(within(attribution).getByText('Historical text-cohort summary')).toBeInTheDocument();
    expect(within(attribution).getByText(/not the current five-default lineup or a combined total/)).toBeInTheDocument();
    expect(within(attribution).getByText(/Some retained defaults may share this historical cohort/)).toBeInTheDocument();
    expect(within(attribution).getByText(`Associated dataset audit SHA-256: ${fingerprint}`)).toBeInTheDocument();
    for (const text of ['Historical training scope', 'Historical validation scope', 'Historical public test scope', '300,000', '30,000', '20,000', '14,906', '7,538', '7,556']) {
      expect(screen.getByText(text)).toBeInTheDocument();
    }
    expect(screen.queryByText('Training scope', { exact: true })).not.toBeInTheDocument();
    expect(JSON.stringify(historical)).toBe(original);
  });

  it('does not infer historical counts from current experiments or invent a fingerprint', async () => {
    vi.mocked(api.analytics).mockResolvedValue({ dataset: null, experiments: [{
      id: 'current-cohort-fixture', name: 'Current cohort fixture', architecture: 'cnn', task: 'binary',
      status: 'ready', metrics: {}, training: { train_samples: 538181 },
    }], available: true, training_scope: { dataset_audit_sha256: 'not-a-hash' } });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Data observatory' }));
    expect(screen.getByText('Historical cohort details unavailable')).toBeInTheDocument();
    expect(screen.getByText(/No current-default counts have been inferred/)).toBeInTheDocument();
    expect(screen.queryByText('538,181')).not.toBeInTheDocument();
    expect(screen.queryByText(/Associated dataset audit SHA-256/)).not.toBeInTheDocument();
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(3);
  });

  it.each(['text', 'multimodal'] as const)('qualifies %s vocabulary coverage without changing scores or abstention', (modality) => {
    const value: Prediction = { ...fixturePrediction, modality, uncertainty: 'low_vocabulary_coverage',
      input: { token_count: 4, unknown_token_ratio: .5, truncated: false, image_width: 121, image_height: 83, image_bytes: 200 },
      warnings: ['API warning remains unchanged.'],
      reliability: { calibrated: true, temperature: 1.291, status: 'unfamiliar_input', abstain: true,
        reason: 'Fixture vocabulary-coverage heuristic.', threshold: .725 } };
    const original = JSON.stringify(value);
    render(<PredictionResult result={value} />);
    expect(screen.getByText(/hash fallback does not prove training absence/)).toBeInTheDocument();
    expect(screen.getByText('50.0% outside explicit vocabulary')).toBeInTheDocument();
    expect(screen.queryByText(/not seen during training|unseen tokens/)).not.toBeInTheDocument();
    expect(screen.getByText('MODEL ABSTAINED')).toBeInTheDocument();
    expect(screen.getByText('Fixture vocabulary-coverage heuristic.')).toBeInTheDocument();
    expect(screen.getByText(/Saved reliability threshold:/)).toHaveTextContent('72.5%');
    expect(screen.getAllByText('75.0%')).toHaveLength(2);
    expect(screen.getByText('API warning remains unchanged.')).toBeInTheDocument();
    expect(JSON.stringify(value)).toBe(original);
  });
});

describe('analysis workflow', () => {
  it('starts empty, runs a real API call, and renders returned probabilities', async () => {
    render(<App />);
    expect(screen.getByText('Your next insight starts here')).toBeInTheDocument();
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    await screen.findByText('CLASSIFICATION COMPLETE');
    expect(api.predict).toHaveBeenCalledWith('A short test title', 'test-cnn');
    expect(screen.getAllByText('75.0%')).toHaveLength(2);
    expect(screen.getByText('25.0%')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'Changed input' } });
    expect(screen.getByText('Ready for another perspective')).toBeInTheDocument();
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
  });

  it('shows inference errors without producing a prediction', async () => {
    vi.mocked(api.predict).mockRejectedValue(new Error('Model artifact is unavailable.'));
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Model artifact is unavailable.');
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
  });
  it('rejects a result for a different classification task without displaying probabilities', async () => {
    vi.mocked(api.predict).mockResolvedValue({ ...fixturePrediction, task: 'six_class' });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('different classification task');
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
    expect(screen.queryByText('75.0%')).not.toBeInTheDocument();
  });

  it('disables image and multimodal inference and explains unavailability', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.getByText('Image model has not been trained.')).toBeInTheDocument();
    expect(screen.getByText(/Fakeddit labels do not detect AI-generated versus human-created images/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeDisabled();
    fireEvent.click(screen.getByRole('tab', { name: 'Multimodal' }));
    expect(screen.getByText('Multimodal model has not been trained.')).toBeInTheDocument();
    expect(screen.getByText(/Fakeddit labels do not detect AI-generated versus human-created images/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze text \+ image/ })).toBeDisabled();
    expect(api.predict).not.toHaveBeenCalled();
  });
  it('clears a text prediction when switching to an unavailable modality', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    await screen.findByText('CLASSIFICATION COMPLETE');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeDisabled();
  });

  it('shows honest missing metrics and a disabled action when the API is offline', async () => {
    vi.mocked(api.health).mockRejectedValue(new Error('API disconnected'));
    vi.mocked(api.models).mockRejectedValue(new Error('API disconnected'));
    vi.mocked(api.analytics).mockRejectedValue(new Error('API disconnected'));
    render(<App />);
    await screen.findByText('API disconnected');
    expect(screen.getByRole('button', { name: 'Analyze text' })).toBeDisabled();
    expect(screen.getByText(/Metrics appear after a model is trained/)).toBeInTheDocument();
    expect(screen.queryByText('60.0%')).not.toBeInTheDocument();
  });

  it('shows loading while inference is pending', async () => {
    let resolve!: (value: Prediction) => void;
    vi.mocked(api.predict).mockReturnValue(new Promise<Prediction>((done) => { resolve = done; }));
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }));
    expect(screen.getByText('Finding the pattern')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Reading the signal/ })).toBeDisabled();
    resolve(fixturePrediction);
    await waitFor(() => expect(screen.getByText('CLASSIFICATION COMPLETE')).toBeInTheDocument());
  });
  it('keeps the saved default separate from an active inference selection', async () => {
    vi.mocked(api.models).mockResolvedValue({
      models: [
        { id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', selected: true, metrics: {} },
        { id: 'test-six', name: 'Fixture Six', architecture: 'cnn', task: 'six_class', status: 'ready', selected: false, metrics: {} },
      ], selected_model_id: 'test-cnn', capabilities: { text: { available: true }, image: { available: false }, multimodal: { available: false } },
    });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Use six-class taxonomy' }));
    fireEvent.click(screen.getByRole('button', { name: 'Model lab' }));
    const defaultRow = screen.getByRole('row', { name: /Fixture CNN/ });
    const activeRow = screen.getByRole('row', { name: /Fixture Six/ });
    expect(within(defaultRow).getByText('DEFAULT')).toBeInTheDocument();
    expect(within(defaultRow).queryByText('ACTIVE')).not.toBeInTheDocument();
    expect(within(activeRow).getByText('ACTIVE')).toBeInTheDocument();
    expect(within(activeRow).queryByText('DEFAULT')).not.toBeInTheDocument();
  });
  it('closes the mobile menu with Escape and restores opener focus', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    const opener = screen.getByRole('button', { name: 'Open navigation' });
    fireEvent.click(opener);
    expect(opener).toHaveAttribute('aria-expanded', 'true');
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(opener).toHaveAttribute('aria-expanded', 'false');
    expect(opener).toHaveFocus();
    expect(screen.queryByRole('button', { name: 'Close navigation' })).not.toBeInTheDocument();
  });
  it('disables inference if a refreshed registry fails instead of using stale models', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    vi.mocked(api.models).mockRejectedValueOnce(new Error('Registry failed'));
    fireEvent.click(screen.getByRole('button', { name: 'Refresh API connection' }));
    await screen.findByText('The model registry could not be loaded. Please reconnect.');
    expect(screen.getByRole('button', { name: 'Analyze text' })).toBeDisabled();
  });
  it('shows analytics failures without inventing charts or preventing text inference', async () => {
    vi.mocked(api.analytics).mockRejectedValueOnce(new Error('Audit unavailable'));
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Data observatory' }));
    expect(screen.getByRole('alert')).toHaveTextContent('Dataset analytics could not be loaded');
    expect(screen.queryByRole('img', { name: 'Official dataset split sizes' })).not.toBeInTheDocument();
  });
  it('supports the keyboard analysis shortcut using the same API', async () => {
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    const input = screen.getByLabelText('YOUR TEXT');
    fireEvent.change(input, { target: { value: 'A short test title' } });
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    await screen.findByText('CLASSIFICATION COMPLETE');
    expect(api.predict).toHaveBeenCalledWith('A short test title', 'test-cnn');
  });
  it('prefers the saved six-class default even when the historical model is listed first', async () => {
    vi.mocked(api.models).mockResolvedValue({
      models: [
        { id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', metrics: {} },
        { id: 'old-six', name: 'Historical Six', architecture: 'cnn', task: 'six_class', status: 'ready', metrics: {} },
        { id: 'improved-six', name: 'Improved Six', architecture: 'expanded_cnn', task: 'six_class', status: 'ready', metrics: {} },
      ], selected_model_id: 'test-cnn', selected_six_class_model_id: 'improved-six', capabilities: { text: { available: true }, image: { available: false }, multimodal: { available: false } },
    });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Use six-class taxonomy' }));
    expect(screen.getByLabelText('Prediction model')).toHaveValue('improved-six');
    fireEvent.click(screen.getByRole('button', { name: 'Model lab' }));
    expect(within(screen.getByRole('row', { name: /Improved Six/ })).getByText('DEFAULT')).toBeInTheDocument();
    expect(within(screen.getByRole('row', { name: /Historical Six/ })).queryByText('DEFAULT')).not.toBeInTheDocument();
  });
  it('keeps tuning, calibration and untouched validation evaluation scopes separate', async () => {
    vi.mocked(api.analytics).mockResolvedValue({ dataset: null, experiments: [], available: true, training_scope: {
      train_samples: 200000, validation_samples: 30000, test_samples: 20000,
      validation_partitions: { tuning: { samples: 14906 }, calibration: { samples: 7538 }, evaluation: { samples: 7556 } },
    } });
    render(<App />);
    await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Data observatory' }));
    expect(screen.getByText('Separate validation roles')).toBeInTheDocument();
    expect(screen.getByText('14,906')).toBeInTheDocument();
    expect(screen.getByText('7,538')).toBeInTheDocument();
    expect(screen.getByText('7,556')).toBeInTheDocument();
    expect(screen.getByText('Tuning partition')).toBeInTheDocument();
    expect(screen.getByText('Validation evaluation')).toBeInTheDocument();
  });
});

describe('verified media workflow', () => {
  const imagePrediction: Prediction = { ...fixturePrediction, model_id: 'test-image', model_name: 'Fixture Image', modality: 'image', input: { image_width: 320, image_height: 240, image_bytes: 1024 } };
  const enableMedia = () => {
    vi.mocked(api.health).mockResolvedValue({ status: 'ok', text_available: true, image_available: true, multimodal_available: true });
    vi.mocked(api.models).mockResolvedValue({ models: [
      { id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', metrics: {} },
      { id: 'test-image', name: 'Fixture Image', architecture: 'image_cnn', modality: 'image', task: 'binary', status: 'ready', metrics: {} },
      { id: 'test-fusion', name: 'Fixture Fusion', architecture: 'fusion', modality: 'multimodal', task: 'binary', status: 'ready', metrics: {} },
    ], selected_model_id: 'test-cnn', selected_image_model_id: 'test-image', selected_multimodal_model_id: 'test-fusion',
      capabilities: { text: { available: true }, image: { available: true }, multimodal: { available: true } } });
    vi.mocked(api.predictImage).mockResolvedValue(imagePrediction);
    vi.mocked(api.predictMultimodal).mockResolvedValue({ ...imagePrediction, model_id: 'test-fusion', model_name: 'Fixture Fusion', modality: 'multimodal', input: { ...imagePrediction.input, token_count: 4, unknown_token_ratio: 0, truncated: false } });
  };
  const chooseImage = async () => {
    fireEvent.change(screen.getByLabelText('YOUR IMAGE'), { target: { files: [new File(['fixture'], 'test.png', { type: 'image/png' })] } });
    await screen.findByRole('img', { name: 'Selected image preview' });
  };
  it('shows media training size from the saved index provenance separately from evaluation counts', async () => {
    enableMedia();
    const registry = await api.models();
    registry.models.find((model) => model.id === 'test-image')!.training = {
      index_records: { train: 50000, tuning: 5948, calibration: 3014, evaluation: 3038, test: 6000 },
      validation_partitions: { tuning: { samples: 5948 }, calibration: { samples: 3014 }, evaluation: { samples: 3038 } },
    };
    vi.mocked(api.models).mockResolvedValue(registry);
    render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Model lab' }));
    const counts = screen.getByLabelText('Fixture Image sample counts');
    expect(within(counts).getByText('50,000')).toBeInTheDocument();
    expect(within(counts).getByText('Train')).toBeInTheDocument();
    expect(within(counts).getByText('3,038')).toBeInTheDocument();
  });
  it('uploads a local image, filters models by modality, and renders real image diagnostics', async () => {
    enableMedia(); render(<App />);
    await screen.findByText('Text intelligence is ready');
    expect(screen.queryByRole('option', { name: 'Fixture Image' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.getByLabelText('Prediction model')).toHaveValue('test-image');
    expect(screen.queryByRole('option', { name: 'Fixture CNN' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Analyze image' })).toBeDisabled();
    await chooseImage();
    fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
    await screen.findByText('Tentative image category');
    expect(screen.getByText(/An image-only “True” category remains tentative/)).toBeInTheDocument();
    expect(api.predictImage).toHaveBeenCalledWith('data:image/png;base64,dGVzdA==', 'test-image');
    expect(api.predict).not.toHaveBeenCalled();
    expect(screen.getByText('320 × 240 px')).toBeInTheDocument();
    expect(screen.queryByText('4 tokens')).not.toBeInTheDocument();
    expect(screen.getByText(/A model prediction does not verify a claim/)).toBeInTheDocument();
  });
  it('requires both title and image for fusion and clears the result when the image is removed', async () => {
    enableMedia(); render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Multimodal' }));
    await chooseImage();
    expect(screen.getByRole('button', { name: 'Analyze text + image' })).toBeDisabled();
    fireEvent.change(screen.getByLabelText('YOUR TEXT'), { target: { value: 'A short test title' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text + image' }));
    await screen.findByText('Predicted multimodal category');
    expect(api.predictMultimodal).toHaveBeenCalledWith('A short test title', 'data:image/png;base64,dGVzdA==', 'test-fusion');
    fireEvent.click(screen.getByRole('button', { name: 'Remove image' }));
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Analyze text + image' })).toBeDisabled();
  });
  it('keeps media unavailable when the health flag is false despite a ready registry model', async () => {
    enableMedia(); vi.mocked(api.health).mockResolvedValue({ status: 'ok', text_available: true, image_available: false, multimodal_available: true });
    render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.queryByLabelText('YOUR IMAGE')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeDisabled();
    expect(api.predictImage).not.toHaveBeenCalled();
  });
  it('keeps media unavailable when the registry capability is false despite health availability', async () => {
    enableMedia(); vi.mocked(api.models).mockResolvedValue({ models: [], selected_model_id: null, capabilities: { text: { available: false }, image: { available: false, reason: 'Verification pending.' }, multimodal: { available: false } } });
    render(<App />); await screen.findByText('Text model awaiting connection');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    expect(screen.getByText('Verification pending.')).toBeInTheDocument();
    expect(screen.queryByLabelText('YOUR IMAGE')).not.toBeInTheDocument();
  });
  it('shows media validation failures without sending an inference request', async () => {
    enableMedia(); vi.mocked(readImageUpload).mockRejectedValueOnce(new Error('Choose a JPEG, PNG or WebP image.'));
    render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' }));
    fireEvent.change(screen.getByLabelText('YOUR IMAGE'), { target: { files: [new File(['<svg/>'], 'bad.svg', { type: 'image/svg+xml' })] } });
    await screen.findByText('Choose a JPEG, PNG or WebP image.');
    expect(screen.queryByRole('img', { name: 'Selected image preview' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Analyze image' })).toBeDisabled();
    expect(api.predictImage).not.toHaveBeenCalled();
  });
  it('surfaces real image API errors without displaying a fabricated result', async () => {
    enableMedia(); vi.mocked(api.predictImage).mockRejectedValueOnce(new Error('The image checkpoint is not verified.'));
    render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' })); await chooseImage();
    fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
    await screen.findByText('The image checkpoint is not verified.');
    expect(screen.queryByText('CLASSIFICATION COMPLETE')).not.toBeInTheDocument();
  });
  it('keeps inputs and modality selection disabled while image inference is pending', async () => {
    enableMedia(); let resolve!: (value: Prediction) => void;
    vi.mocked(api.predictImage).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
    render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('tab', { name: 'Image' })); await chooseImage();
    fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
    expect(screen.getByText('Finding the pattern')).toBeInTheDocument();
    expect(screen.getByLabelText('YOUR IMAGE')).toBeDisabled();
    expect(screen.getByRole('tab', { name: 'Text' })).toBeDisabled();
    resolve(imagePrediction); await screen.findByText('Tentative image category');
    expect(screen.getByText(/An image-only “True” category remains tentative/)).toBeInTheDocument();
  });
  it('opens the correct media mode when a verified model is selected in the model lab', async () => {
    enableMedia(); render(<App />); await screen.findByText('Text intelligence is ready');
    fireEvent.click(screen.getByRole('button', { name: 'Model lab' }));
    const row = screen.getByRole('row', { name: /Fixture Image/ });
    expect(within(row).getByText('Image')).toBeInTheDocument();
    expect(within(row).getByText('DEFAULT')).toBeInTheDocument();
    fireEvent.click(within(row).getByRole('button', { name: 'Analyze' }));
    expect(screen.getByRole('tab', { name: 'Image' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByLabelText('Prediction model')).toHaveValue('test-image');
  });
});

describe('contract rendering', () => {
  it('renders every six-class category from the API without reassigning labels', () => {
    render(<PredictionResult result={{ ...fixturePrediction, task: 'six_class', label_id: 0, label: 'True', probabilities: [
      { label: 'True', label_id: 0, probability: .5 }, { label: 'Satire/parody', label_id: 1, probability: .1 },
      { label: 'False connection', label_id: 2, probability: .1 }, { label: 'Imposter content', label_id: 3, probability: .1 },
      { label: 'Manipulated content', label_id: 4, probability: .1 }, { label: 'Misleading content', label_id: 5, probability: .1 },
    ] }} />);
    expect(screen.getByText('6-WAY')).toBeInTheDocument();
    expect(screen.getByText('Satire/Parody')).toBeInTheDocument();
    expect(screen.getByText('Misleading Content')).toBeInTheDocument();
  });
  it('marks unavailable components with a disabled action', () => {
    render(<UnavailableModality modality="image" />);
    expect(screen.getByText('MODEL NOT YET AVAILABLE')).toBeInTheDocument();
    expect(screen.getByRole('button')).toBeDisabled();
  });
  it('renders only returned per-class precision, recall, F1 and support', () => {
    render(<ClassMetrics model={{ id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', labels: { '0': 'Fake', '1': 'True' }, metrics: { test: { per_class: {
      '0': { precision: .81, recall: .73, 'f1-score': .77, support: 123 },
      '1': { precision: .79, recall: .83, 'f1-score': .8, support: 120 },
    } } } }} />);
    fireEvent.click(screen.getByText('Class precision, recall & F1'));
    const fakeRow = screen.getByRole('row', { name: /Fake/ });
    expect(within(fakeRow).getByText('81.0%')).toBeInTheDocument();
    expect(within(fakeRow).getByText('73.0%')).toBeInTheDocument();
    expect(within(fakeRow).getByText('77.0%')).toBeInTheDocument();
    expect(within(fakeRow).getByText('123')).toBeInTheDocument();
  });
  it('does not invent per-class metrics when the API omits them', () => {
    const { container } = render(<ClassMetrics model={{ id: 'test-cnn', name: 'Fixture CNN', architecture: 'cnn', task: 'binary', status: 'ready', metrics: {} }} />);
    expect(container).toBeEmptyDOMElement();
  });
  it('keeps legacy model scores explicitly uncalibrated', () => {
    render(<PredictionResult result={{ ...fixturePrediction, reliability: null }} />);
    expect(screen.getByText('Uncalibrated model score')).toBeInTheDocument();
    expect(screen.getByText('Predicted title category')).toBeInTheDocument();
    expect(screen.queryByText('Temperature-scaled model score')).not.toBeInTheDocument();
  });
  it('shows calibrated scores without claiming factual verification', () => {
    render(<PredictionResult result={{ ...fixturePrediction, uncertainty: 'uncalibrated_model_score', reliability: {
      calibrated: true, temperature: 1.2, status: 'supported', abstain: false, reason: 'Within the configured title limits.', threshold: .6,
    } }} />);
    expect(screen.getByText('Temperature-scaled model score')).toBeInTheDocument();
    expect(screen.getByText(/does not establish that a claim is factually true/)).toBeInTheDocument();
    expect(screen.getByText('Score threshold met')).toBeInTheDocument();
    expect(screen.getByText('CLASSIFICATION POLICY')).toBeInTheDocument();
    expect(screen.queryByText('Input checks passed')).not.toBeInTheDocument();
    expect(screen.queryByText('Model score is not calibrated.')).not.toBeInTheDocument();
  });
  it.each(['low_confidence', 'unfamiliar_input', 'outside_training_scope'] as const)('marks %s abstentions as tentative and preserves the API reason', (status) => {
    render(<PredictionResult result={{ ...fixturePrediction, reliability: {
      calibrated: true, temperature: 1.1, status, abstain: true, reason: 'The saved model policy does not support this input.', threshold: .7,
    } }} />);
    expect(screen.getByText('MODEL ABSTAINED')).toBeInTheDocument();
    expect(screen.getByText('Tentative title category')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('The saved model policy does not support this input.');
    expect(screen.getByRole('alert')).toHaveTextContent('declined to make a supported classification');
    expect(screen.queryByText('Predicted title category')).not.toBeInTheDocument();
  });
  it('distinguishes absent validation support from a low score despite a high category score', () => {
    render(<PredictionResult result={{ ...fixturePrediction, model_score: .984,
      probabilities: [{ label: 'Fake', label_id: 0, probability: .016 }, { label: 'True', label_id: 1, probability: .984 }],
      reliability: { calibrated: true, temperature: 1.1, status: 'low_confidence', abstain: true,
        reason: 'No threshold qualified for this category.', threshold: null },
    }} />);
    expect(screen.getByText('Insufficient validation support')).toBeInTheDocument();
    expect(screen.queryByText('Low confidence')).not.toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('A high score alone cannot support the classification.');
    expect(screen.getByRole('alert')).toHaveTextContent('No threshold qualified for this category.');
    expect(screen.getByText('Tentative title category')).toBeInTheDocument();
    expect(screen.getAllByText('98.4%')).toHaveLength(2);
    expect(screen.queryByText(/Saved reliability threshold:/)).not.toBeInTheDocument();
  });
  it('uses the API high-score explanation once instead of repeating the fallback', () => {
    const reason = 'No score threshold for this category met the saved validation support/accuracy criterion. A HIGH SCORE alone does not support a classification.';
    render(<PredictionResult result={{ ...fixturePrediction, reliability: {
      calibrated: true, temperature: 1.1, status: 'low_confidence', abstain: true, reason, threshold: null,
    } }} />);
    expect(screen.getByText('Insufficient validation support')).toBeInTheDocument();
    expect(screen.getAllByText(reason)).toHaveLength(1);
    expect(screen.queryByText(/No score threshold qualified for this category in validation/)).not.toBeInTheDocument();
    expect(screen.getByText('Tentative title category')).toBeInTheDocument();
  });
  it('normalizes real split counts without summing different dataset collections', () => {
    expect(normalizeDataset({ datasets: { all_samples: { splits: { train: { rows: 20 }, validate: { rows: 5 }, test: { rows: 4 } } }, multimodal_only_samples: { splits: { train: { rows: 10 }, validate: { rows: 2 }, test: { rows: 2 } } } } })).toEqual([
      { name: 'all_samples', train: 20, validate: 5, test: 4, total: 29 }, { name: 'multimodal_only_samples', train: 10, validate: 2, test: 2, total: 14 },
    ]);
    expect(normalizeDataset(null)).toEqual([]);
  });
  it('reads the verified TSV audit file contract', () => {
    expect(normalizeDataset({ files: {
      'all/train': { family: 'all', split: 'train', counts: { rows: 30 } },
      'all/validation': { family: 'all', split: 'validation', counts: { rows: 8 } },
      'all/test': { family: 'all', split: 'test', counts: { rows: 7 } },
    } })).toEqual([{ name: 'All samples', train: 30, validate: 8, test: 7, total: 45 }]);
  });
  it('does not prefer a six-class model which is not ready', () => {
    expect(taskDefaultModel({ selected_model_id: null, selected_six_class_model_id: 'unavailable', models: [
      { id: 'unavailable', name: 'Unavailable', architecture: 'cnn', task: 'six_class', status: 'failed', metrics: {} },
      { id: 'ready', name: 'Ready', architecture: 'cnn', task: 'six_class', status: 'ready', metrics: {} },
    ], capabilities: { text: { available: true }, image: { available: false }, multimodal: { available: false } } }, 'six_class')).toBe('ready');
  });
  it('refuses saved six-class image defaults even if a registry accidentally reports them ready', () => {
    expect(taskDefaultModel({ selected_model_id: null, selected_image_six_class_model_id: 'image-six', models: [
      { id: 'text-six', name: 'Text', architecture: 'cnn', task: 'six_class', status: 'ready', metrics: {} },
      { id: 'image-six', name: 'Image', architecture: 'cnn', modality: 'image', task: 'six_class', status: 'ready', metrics: {} },
    ], capabilities: { text: { available: true }, image: { available: true }, multimodal: { available: false } } }, 'six_class', 'image')).toBe('');
  });
  it('shows supplied cohort provenance without inventing unreported sample counts', () => {
    render(<CohortProvenance model={{ id: 'cohort', name: 'Fixture', architecture: 'cnn', task: 'binary', status: 'ready', metrics: {}, paired_evaluation_cohort: { id_sha256: 'abcdef1234567890abcdef', samples: 123 } }} />);
    expect(screen.getByText('abcdef1234567890')).toBeInTheDocument();
    expect(screen.getByText('123 observations')).toBeInTheDocument();
  });
});
