import { fireEvent, render, screen, cleanup, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { EvaluationSummary } from './EvaluationSummary';
import { evaluationFixture } from './evaluationFixture';
import { ApiError, validatePairedEvaluations } from './api';
import type { PairedEvaluations } from './api';

afterEach(cleanup);

describe('controlled paired evaluation', () => {
  it('preserves verified source metrics and both distinct cohort fingerprints', () => {
    const evidence = evaluationFixture();
    expect(validatePairedEvaluations(evidence)).toBe(evidence);
    render(<EvaluationSummary evidence={evidence} />);
    expect(screen.getByText('20 paired samples')).toBeInTheDocument();
    expect(screen.getByText('10 paired samples')).toBeInTheDocument();
    expect(screen.getByText('a'.repeat(16))).toHaveAttribute('title', 'a'.repeat(64));
    expect(screen.getByText('b'.repeat(16))).toHaveAttribute('title', 'b'.repeat(64));
    const binaryRegion = screen.getByRole('region', { name: /Binary matched public-test/ });
    expect(within(binaryRegion).getByText('77.00%')).toBeInTheDocument();
    expect(within(binaryRegion).getByText('2.00%')).toBeInTheDocument();
    expect(within(binaryRegion).getByText('Historical report entry')).toBeInTheDocument();
    const sixRegion = screen.getByRole('region', { name: /Six-class matched public-test/ });
    expect(within(sixRegion).getByText('Experimental · unavailable')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Analyze/ })).not.toBeInTheDocument();
    expect(screen.getByText(/do not establish universal superiority/)).toBeInTheDocument();
    expect(screen.getByText(/Calibration does not prove a claim true/)).toBeInTheDocument();
  });
  it('renders real supplied per-class failures and confusion counts', () => {
    render(<EvaluationSummary evidence={evaluationFixture()} />);
    fireEvent.click(screen.getByText('Fixture experimental image', { selector: 'summary > span' }));
    const matrix = screen.getByRole('table', { name: 'Fixture experimental image matched-cohort per-class metrics' });
    const row = within(matrix).getByRole('row', { name: /Manipulated Content/ });
    expect(within(row).getAllByText('0.00%')).toHaveLength(3);
    expect(within(row).getByText('5')).toBeInTheDocument();
    expect(screen.getByText('Manipulated-content recall is 0%.')).toBeInTheDocument();
  });
  it('distinguishes preserved text models from unpublished media candidates', () => {
    const evidence = evaluationFixture();
    evidence.tasks!.binary.models.push({ ...evidence.tasks!.binary.models[0], id: 'fixture_preserved_text', name: 'Preserved fixture text', modality: 'text' });
    render(<EvaluationSummary evidence={evidence} />);
    const region = screen.getByRole('region', { name: /Binary matched public-test/ });
    expect(within(region).getAllByText('Historical report entry')).toHaveLength(2);
  });
  it('does not invent calibration or comparison metrics when they are absent', () => {
    const evidence = evaluationFixture();
    delete evidence.tasks!.binary.models[0].metrics.ece;
    render(<EvaluationSummary evidence={evidence} />);
    const region = screen.getByRole('region', { name: /Binary matched public-test/ });
    expect(within(region).getByText('—')).toBeInTheDocument();
    cleanup();
    render(<EvaluationSummary evidence={null} error="Verified report unavailable." />);
    expect(screen.getByText('Verified report unavailable.')).toBeInTheDocument();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
  });
  it.each([
    (value: PairedEvaluations) => { value.cohorts!.test.id_sha256 = value.cohorts!.evaluation.id_sha256; },
    (value: PairedEvaluations) => { value.cohorts!.test.id_sha256 = 'unverified'; },
    (value: PairedEvaluations) => { value.cohorts!.test.sample_count = 21; },
    (value: PairedEvaluations) => { value.tasks!.binary.models[0].metrics.macro_f1 = 1.01; },
    (value: PairedEvaluations) => { value.tasks!.binary.models[0].metrics.ece = -.2; },
    (value: PairedEvaluations) => { value.tasks!.binary.models[0].task = 'six_class'; },
    (value: PairedEvaluations) => { value.tasks!.binary.models.push(value.tasks!.binary.models[0]); },
    (value: PairedEvaluations) => { delete value.tasks!.six_class.labels['4']; },
  ])('fails closed on malformed or inconsistent cohort evidence', (mutate: (value: PairedEvaluations) => void) => {
    const value = evaluationFixture(); mutate(value);
    expect(() => validatePairedEvaluations(value)).toThrow(ApiError);
  });
});
