import { Activity, Layers3, ShieldCheck, TriangleAlert } from 'lucide-react';
import { percentage } from './api';
import type { Model, PairedEvaluations } from './api';
import { ConfusionMatrix } from './ConfusionMatrix';
import { historicalCheckpoint } from './historicalBenchmark';

const modalityName = { text: 'Text', image: 'Image', multimodal: 'Text + image' };

/** Read-only report of frozen comparisons; evaluation evidence never enables inference. */
export function EvaluationSummary({ evidence, error = '', currentDefaults = [] }: { evidence: PairedEvaluations | null; error?: string; currentDefaults?: Pick<Model, 'id' | 'name' | 'modality' | 'task'>[] }) {
  if (!evidence?.available || !evidence.cohorts || !evidence.tasks) return <div className="comparison-empty" role="note"><Layers3 size={17} /><p>{error || evidence?.reason || 'A verified matched-cohort report is not available from this API. Historical runs below may use different evaluation subsets.'}</p></div>;
  const cohorts = evidence.cohorts;
  return <section className="paired-comparison" aria-label="Historical matched-cohort evaluation">
    <div className="section-header"><div><h2>Historical matched benchmark</h2><p>Frozen results for the historical model versions identified below, on {cohorts.test.sample_count.toLocaleString()} public-test records.</p></div><span className="outlined-label">HISTORICAL · MATCHED COHORT</span></div>
    <div className="benchmark-attribution" role="note"><strong>Historical versions, not a current-lineup evaluation</strong><p>This report does not evaluate the current five-default lineup as a group. Historical scores must not be assigned to newly promoted checkpoints. A shared model name is not proof of an identical checkpoint or evaluation cohort.</p><p>Some model IDs may remain in both lineups. That identifies a preserved version, not a new matched comparison. Current models have their own saved metrics in Registered experiments.</p></div>
    <div className="benchmark-current-defaults"><h3>Current default selections · live registry</h3>{currentDefaults.length ? <ul aria-label="Current default model identities">{currentDefaults.map((model) => <li key={model.id}><strong>{model.name}</strong><span>{modalityName[model.modality || 'text']} · {model.task === 'binary' ? '2-way' : '6-way'}</span><code className="benchmark-model-id">{model.id}</code></li>)}</ul> : <p>Current default identities have not been supplied to this view. No current-lineup comparison is claimed.</p>}<p>This identity list does not copy scores from the historical benchmark.</p></div>
    <div className="comparison-provenance">
      <div><ShieldCheck size={18} /><strong>Historical public test</strong><span>{cohorts.test.sample_count.toLocaleString()} paired samples</span><code title={cohorts.test.id_sha256}>{cohorts.test.id_sha256.slice(0, 16)}</code></div>
      <div><Activity size={18} /><strong>Historical validation-evaluation partition</strong><span>{cohorts.evaluation.sample_count.toLocaleString()} paired samples</span><code title={cohorts.evaluation.id_sha256}>{cohorts.evaluation.id_sha256.slice(0, 16)}</code></div>
      <p>These are separate recorded cohorts. Binary and six-class views reuse the same records; their counts must not be added. Selection, calibration and evaluation roles do not by themselves establish component-independent generalization. Prior public-test exposure and documented legacy text-encoder overlap limit independent confirmation; these results are not an untouched external benchmark.</p>
    </div>
    {(['binary', 'six_class'] as const).map((task) => {
      const group = evidence.tasks![task];
      return <div className="paired-task" key={task}>
        <h3>{task === 'binary' ? 'Binary categories' : 'Six-class taxonomy'}</h3>
        <div className="table-container" role="region" tabIndex={0} aria-label={`${task === 'binary' ? 'Binary' : 'Six-class'} matched public-test comparison, scroll horizontally when needed`}>
          <table className="model-table paired-table"><thead><tr><th>Historical model / input</th><th>Accuracy</th><th>Macro precision</th><th>Macro recall</th><th>Macro F1</th><th>Calibration ECE</th><th>Attribution / availability</th></tr></thead>
            <tbody>{group.models.map((model) => { const checkpoint = historicalCheckpoint(evidence, model.id); return <tr key={model.id} className={model.experimental ? 'experimental-row' : ''}>
              <td><div className="paired-model-name"><strong>{model.name}</strong><span>{modalityName[model.modality]}</span><code className="benchmark-model-id">Historical report ID: {model.id}</code>{checkpoint ? <><span>Run: {checkpoint.runId} · selected epoch {checkpoint.epoch}</span><code className="benchmark-model-id">Checkpoint SHA-256: {checkpoint.weightsSha256}</code></> : <span>Checkpoint fingerprint not verified for this report. Do not infer it from the name.</span>}</div></td>
              <td>{percentage(model.metrics.accuracy, 2)}</td><td>{percentage(model.metrics.macro_precision, 2)}</td><td>{percentage(model.metrics.macro_recall, 2)}</td><td className="f1-value">{percentage(model.metrics.macro_f1, 2)}</td><td>{percentage(model.metrics.ece, 2)}</td>
              <td><span className={`evaluation-status ${model.experimental ? 'is-experimental' : ''}`}>{model.experimental ? 'Experimental · unavailable' : currentDefaults.some((current) => current.id === model.id) ? 'Same model ID as a current default · historical cohort' : 'Historical report entry'}</span></td>
            </tr>; })}</tbody></table>
        </div>
        <div className="comparison-details">{group.models.map((model) => {
          const chartModel: Model = { ...model, architecture: 'Historical report checkpoint', status: 'evaluation_only', labels: group.labels, metrics: { test: model.metrics } };
          return <details key={model.id} className="candidate-details"><summary><span>{model.name}</span><span>Class results & limitations</span></summary>
            <code className="benchmark-model-id">Historical report ID: {model.id} · {cohorts.test.sample_count.toLocaleString()} public-test records</code>
            {model.quality.limitations.length > 0 && <div className="candidate-limitations"><TriangleAlert size={16} /><div>{model.quality.limitations.map((limitation) => <p key={limitation}>{limitation}</p>)}</div></div>}
            {model.metrics.per_class && <div className="class-metrics-table"><table aria-label={`${model.name} matched-cohort per-class metrics`}><thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>{Object.entries(model.metrics.per_class).map(([id, values]) => <tr key={id}><td>{group.labels[id] || `Class ${id}`}</td><td>{percentage(values.precision, 2)}</td><td>{percentage(values.recall, 2)}</td><td>{percentage(values['f1-score'], 2)}</td><td>{values.support == null ? '—' : values.support.toLocaleString()}</td></tr>)}</tbody></table></div>}
            <ConfusionMatrix model={chartModel} />
          </details>;
        })}</div>
      </div>;
    })}
    <div className="calibration-context" role="note"><Activity size={18} /><div><strong>Calibration needs context</strong><p>ECE measures how category scores align with observed category outcomes; lower is better. Media scores use temperatures fitted on a separate validation partition. A dash means the report does not supply ECE for that model. Calibration does not prove a claim true, detect AI image origin, or eliminate rare-class failures.</p></div></div>
    <p className="comparison-source">{evidence.scope} · {evidence.source}. Matched-cohort gains describe this dataset; they do not establish universal superiority.</p>
  </section>;
}
