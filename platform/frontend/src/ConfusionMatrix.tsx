import { ChevronDown } from 'lucide-react';
import type { Model } from './api';

/** Matrix cells are saved API counts; invalid or absent data never becomes a mock chart. */
export function ConfusionMatrix({ model }: { model: Model }) {
  const evaluation = model.metrics.test?.confusion_matrix ? { metrics: model.metrics.test, name: 'PUBLIC TEST' }
    : model.metrics.validation_evaluation?.confusion_matrix ? { metrics: model.metrics.validation_evaluation, name: 'VALIDATION EVALUATION' }
      : model.metrics.validation?.confusion_matrix ? { metrics: model.metrics.validation, name: model.training?.validation_partitions ? 'TUNING' : 'VALIDATION' } : null;
  const matrix = evaluation?.metrics.confusion_matrix;
  const size = model.task === 'binary' ? 2 : 6;
  if (!Array.isArray(matrix) || matrix.length !== size || matrix.some((row) => !Array.isArray(row) || row.length !== size
    || row.some((value) => !Number.isSafeInteger(value) || value < 0))) return null;
  const labels = matrix.map((_, index) => {
    const label = model.labels?.[String(index)];
    return typeof label === 'string' && label ? label : `Class ${index}`;
  });
  const total = matrix.reduce((sum, row) => sum + row.reduce((count, value) => count + value, 0), 0);
  return <details className="confusion-matrix">
    <summary><span>Confusion matrix</span><span>{evaluation!.name} <ChevronDown size={13} /></span></summary>
    <p>Actual categories form the rows; predicted categories form the columns.</p>
    <div className="confusion-table-wrap" tabIndex={0} role="region" aria-label={`${model.name} confusion matrix, scroll horizontally when needed`}>
      <table aria-label={`${model.name} ${evaluation!.name.toLowerCase()} confusion matrix`}>
        <thead><tr><th scope="col">Actual ↓ / Predicted →</th>{labels.map((label, index) => <th scope="col" key={index}>{label}</th>)}</tr></thead>
        <tbody>{matrix.map((row, actual) => { const rowTotal = row.reduce((sum, value) => sum + value, 0); return <tr key={actual}>
          <th scope="row">{labels[actual]}</th>{row.map((count, predicted) => <td key={predicted} className={actual === predicted ? 'matrix-diagonal' : ''}
            style={{ backgroundColor: `rgba(${actual === predicted ? '180, 213, 149' : '202, 165, 109'}, ${.035 + (rowTotal ? count / rowTotal : 0) * .27})` }}
            title={`Actual ${labels[actual]}, predicted ${labels[predicted]}: ${count.toLocaleString('en-US')} samples`}>{count.toLocaleString('en-US')}</td>)}
        </tr>; })}</tbody>
      </table>
    </div>
    <p>{total.toLocaleString('en-US')} saved observations. Color intensity reflects each row’s proportion. Compare only matching tasks and evaluation cohorts.</p>
  </details>;
}
