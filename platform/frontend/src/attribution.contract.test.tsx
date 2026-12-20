import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { EvaluationSummary } from './EvaluationSummary';
import { historicalCheckpoint } from './historicalBenchmark';
import { evaluationFixture } from './evaluationFixture';
import type { Model, PairedEvaluations } from './api';

afterEach(cleanup);
function artifact<T>(name: string): T {
  return JSON.parse(readFileSync(resolve(process.cwd(), '../artifacts', name), 'utf8')) as T;
}
const available = existsSync(resolve(process.cwd(), '../artifacts/paired_evaluation_summary.json'))
  && existsSync(resolve(process.cwd(), '../artifacts/media_registry.json'));

it('does not invent a checkpoint or current-default lineup for fixture-only evidence', () => {
  const value = evaluationFixture();
  render(<EvaluationSummary evidence={value} />);
  expect(screen.getByRole('heading', { name: 'Historical matched benchmark' })).toBeInTheDocument();
  expect(screen.getAllByText(/Checkpoint fingerprint not verified/)).toHaveLength(2);
  expect(screen.getByText(/Current default identities have not been supplied/)).toBeInTheDocument();
  expect(historicalCheckpoint(value, 'image_binary_resnet18')).toBeUndefined();
  expect(screen.queryByText('Untouched validation evaluation')).not.toBeInTheDocument();
});

// Saved evidence is read only; ordinary clones retain fixture tests without
// requiring desktop artifacts. No model loading or dataset scoring occurs.
describe.skipIf(!available)('saved historical report and current defaults', () => {
  const benchmark = available ? artifact<PairedEvaluations>('paired_evaluation_summary.json') : evaluationFixture();
  const text = available ? artifact<{ models: Model[]; selected_model_id: string; selected_six_class_model_id: string }>('registry.json') : null;
  const media = available ? artifact<{ models: Model[]; selected_image_model_id: string; selected_multimodal_model_id: string; selected_multimodal_six_class_model_id: string }>('media_registry.json') : null;
  const ids = text && media ? [text.selected_model_id, text.selected_six_class_model_id, media.selected_image_model_id, media.selected_multimodal_model_id, media.selected_multimodal_six_class_model_id] : [];
  const defaults = text && media ? [...text.models, ...media.models].filter((model) => ids.includes(model.id)) : [];

  it('labels the historical cohort and preserves both real fingerprints/counts', () => {
    render(<EvaluationSummary evidence={benchmark} currentDefaults={defaults} />);
    expect(screen.getByText('6,000 paired samples')).toBeInTheDocument();
    expect(screen.getByText('3,038 paired samples')).toBeInTheDocument();
    for (const cohort of Object.values(benchmark.cohorts!)) expect(screen.getByText(cohort.id_sha256.slice(0, 16))).toHaveAttribute('title', cohort.id_sha256);
    expect(screen.getByText(/does not evaluate the current five-default lineup/)).toBeInTheDocument();
    expect(screen.getByText(/not an untouched external benchmark/)).toBeInTheDocument();
    expect(screen.queryByText('Untouched validation evaluation')).not.toBeInTheDocument();
  });

  it('lists exactly five current registry identities without inheriting historical scores', () => {
    render(<EvaluationSummary evidence={benchmark} currentDefaults={defaults} />);
    const list = screen.getByRole('list', { name: 'Current default model identities' });
    expect(within(list).getAllByRole('listitem')).toHaveLength(5);
    for (const id of ids) expect(within(list).getByText(id)).toBeInTheDocument();
    expect(within(list).queryByText(/\d+\.\d+%/)).not.toBeInTheDocument();
    const historical = screen.getByRole('region', { name: /Binary matched public-test/ });
    for (const id of [text!.selected_model_id, media!.selected_image_model_id, media!.selected_multimodal_model_id]) expect(within(historical).queryByText(id, { exact: false })).not.toBeInTheDocument();
    expect(within(historical).getByText('65.32%')).toBeInTheDocument();
    expect(within(historical).queryByText('69.86%')).not.toBeInTheDocument();
  });

  it('identifies preserved same-ID models without calling the whole lineup current', () => {
    render(<EvaluationSummary evidence={benchmark} currentDefaults={defaults} />);
    expect(screen.getAllByText('Same model ID as a current default · historical cohort')).toHaveLength(1);
    expect(screen.getByText(/Some model IDs may remain in both lineups/)).toBeInTheDocument();
    expect(screen.getByText('Experimental · unavailable')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Analyze/ })).not.toBeInTheDocument();
  });

  const mediaRun = 'image_runs/20261013_validated_media_9a2ff36f';
  const historicalMediaIds = ['image_binary_resnet18', 'fusion_binary', 'image_six_resnet18', 'fusion_six'];
  // Historical source selections are private research evidence and deliberately
  // absent from the serving catalog. Run this original check where all exist.
  it.skipIf(!historicalMediaIds.every((id) => existsSync(resolve(process.cwd(), '../artifacts', mediaRun, id, 'selection.json'))))('pins historical media checkpoint versions to the existing source selections', () => {
    for (const id of historicalMediaIds) {
      const selection = artifact<{ best_epoch: number; weights_sha256: string }>(`${mediaRun}/${id}/selection.json`);
      expect(historicalCheckpoint(benchmark, id)).toMatchObject({ epoch: selection.best_epoch, weightsSha256: selection.weights_sha256 });
    }
  });

  it('pins historical text checkpoint versions to the retained catalog', () => {
    const registry = artifact<{ models: (Model & { files: Record<string, string> })[] }>('registry.json');
    for (const id of ['20261011T180046Z_phase2a_expanded_cnn_binary_adamw', '20261011T180046Z_phase2a_expanded_mlp_six_adamw']) {
      const entry = registry.models.find((model) => model.id === id)!;
      expect(historicalCheckpoint(benchmark, id)).toMatchObject({ epoch: entry.training!.best_epoch, weightsSha256: entry.files['weights.pt'] });
    }
    render(<EvaluationSummary evidence={benchmark} currentDefaults={defaults} />);
    expect(screen.getByText(/Checkpoint SHA-256: 091661700e601955/)).toBeInTheDocument();
    expect(screen.getByText(/selected epoch 9/)).toBeInTheDocument();
  });

  it('withholds pinned provenance for altered cohorts, unknown model IDs and mismatched report identity', () => {
    const changed = JSON.parse(JSON.stringify(benchmark)) as PairedEvaluations & { integrity_sha256: string };
    changed.cohorts!.test.id_sha256 = '0'.repeat(64);
    expect(historicalCheckpoint(changed, 'image_binary_resnet18')).toBeUndefined();
    changed.cohorts = benchmark.cohorts;
    changed.integrity_sha256 = '0'.repeat(64);
    expect(historicalCheckpoint(changed, 'image_binary_resnet18')).toBeUndefined();
    expect(historicalCheckpoint(benchmark, media!.selected_image_model_id)).toBeUndefined();
    expect(historicalCheckpoint(benchmark, '__proto__')).toBeUndefined();
  });

  it('does not mutate any saved metrics, labels, sample counts or confusion matrices', () => {
    const original = JSON.stringify(benchmark);
    render(<EvaluationSummary evidence={benchmark} currentDefaults={defaults} />);
    const summary = screen.getByText('Image · ResNet18 · binary', { selector: 'summary > span' });
    fireEvent.click(summary);
    const details = summary.closest('details')!;
    fireEvent.click(within(details).getByText('Confusion matrix'));
    const table = within(details).getByRole('table', { name: 'Image · ResNet18 · binary public test confusion matrix' });
    expect(within(table).getByRole('cell', { name: '1,444' })).toBeInTheDocument();
    expect(within(table).getByRole('cell', { name: '1,411' })).toBeInTheDocument();
    expect(JSON.stringify(benchmark)).toBe(original);
  });
});
