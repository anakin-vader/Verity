import type { PairedEvaluations } from './api';

/** Synthetic unit-test evidence only. Never imported by the application bundle. */
export function evaluationFixture(): PairedEvaluations {
  return {
    available: true, environment: 'private_staging', scope: 'Unit-test paired cohort', source: 'Synthetic test fixture',
    cohorts: { test: { sample_count: 20, id_sha256: 'a'.repeat(64) }, evaluation: { sample_count: 10, id_sha256: 'b'.repeat(64) } },
    tasks: {
      binary: { labels: { '0': 'Fake', '1': 'True' }, models: [{
        id: 'fixture-binary', name: 'Fixture binary fusion', modality: 'multimodal', task: 'binary', experimental: false,
        metrics: { accuracy: .8, macro_precision: .79, macro_recall: .78, macro_f1: .77, ece: .02, confusion_matrix: [[8, 2], [2, 8]],
          per_class: { '0': { precision: .8, recall: .8, 'f1-score': .8, support: 10 }, '1': { precision: .8, recall: .8, 'f1-score': .8, support: 10 } } },
        quality: { tier: 'candidate', limitations: ['Fixture category limitation.'] },
      }] },
      six_class: { labels: { '0': 'True', '1': 'Satire/Parody', '2': 'False Connection', '3': 'Imposter Content', '4': 'Manipulated Content', '5': 'Misleading Content' }, models: [{
        id: 'fixture-six', name: 'Fixture experimental image', modality: 'image', task: 'six_class', experimental: true,
        metrics: { accuracy: .5, macro_precision: .4, macro_recall: .3, macro_f1: .2, ece: .05, per_class: { '4': { precision: 0, recall: 0, 'f1-score': 0, support: 5 } } },
        quality: { tier: 'experimental', limitations: ['Manipulated-content recall is 0%.'] },
      }] },
    },
  };
}
