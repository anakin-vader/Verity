import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { ConfusionMatrix } from './ConfusionMatrix';
import type { Model } from './api';

afterEach(cleanup);
const fixture: Model = { id: 'matrix-test', name: 'Fixture Matrix', architecture: 'cnn', task: 'binary', status: 'ready', labels: { '0': 'Fake', '1': 'True' }, metrics: {} };
describe('saved confusion matrices', () => {
  it('renders actual numeric API counts with verified row/column label order', () => {
    render(<ConfusionMatrix model={{ ...fixture, metrics: { test: { confusion_matrix: [[12, 3], [4, 11]] } } }} />);
    fireEvent.click(screen.getByText('Confusion matrix'));
    const table = screen.getByRole('table');
    expect(within(table).getByRole('cell', { name: '12' })).toHaveAttribute('title', 'Actual Fake, predicted Fake: 12 samples');
    expect(within(table).getByRole('cell', { name: '3' })).toHaveAttribute('title', 'Actual Fake, predicted True: 3 samples');
    expect(screen.getByText(/30 saved observations/)).toBeInTheDocument();
  });
  it('preserves six-class label IDs and displays the untouched evaluation scope', () => {
    const labels = { '0': 'True', '1': 'Satire/parody', '2': 'False connection', '3': 'Imposter content', '4': 'Manipulated content', '5': 'Misleading content' };
    const matrix = Array.from({ length: 6 }, (_, row) => Array.from({ length: 6 }, (_, column) => row === column ? row + 1 : 0));
    render(<ConfusionMatrix model={{ ...fixture, task: 'six_class', labels, metrics: { validation_evaluation: { confusion_matrix: matrix } } }} />);
    fireEvent.click(screen.getByText('Confusion matrix'));
    expect(screen.getByText('VALIDATION EVALUATION')).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: '2' })).toHaveAttribute('title', 'Actual Satire/parody, predicted Satire/parody: 2 samples');
    expect(screen.getByText(/21 saved observations/)).toBeInTheDocument();
  });
  it.each([undefined, [[1]], [[1, -1], [0, 1]], [[1, Number.NaN], [0, 1]], [[1, .5], [0, 1]]])('does not invent a matrix for invalid or absent data: %j', (matrix) => {
    const { container } = render(<ConfusionMatrix model={{ ...fixture, metrics: { test: { confusion_matrix: matrix } } }} />);
    expect(container).toBeEmptyDOMElement();
  });
  it.each([null, '12', { length: 2 }, { '0': [1, 0], '1': [0, 1], length: 2 }] as unknown[])('ignores non-array runtime matrices without crashing: %j', (matrix) => {
    const { container } = render(<ConfusionMatrix model={{ ...fixture, metrics: { test: { confusion_matrix: matrix as number[][] } } }} />);
    expect(container).toBeEmptyDOMElement();
  });
  it('keeps zero-support rows finite and displays only saved zero counts', () => {
    render(<ConfusionMatrix model={{ ...fixture, metrics: { test: { confusion_matrix: [[0, 0], [0, 0]] } } }} />);
    fireEvent.click(screen.getByText('Confusion matrix'));
    expect(screen.getAllByRole('cell', { name: '0' })).toHaveLength(4);
    expect(screen.getByText(/0 saved observations/)).toBeInTheDocument();
  });
});
