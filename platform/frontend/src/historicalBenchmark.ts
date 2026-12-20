import type { PairedEvaluations } from './api';

// Presentation provenance for the existing frozen report only. The backend
// verifies its integrity; this guard avoids attaching these checkpoints to a
// different report or inferring checkpoint identity from a display name.
const reportIntegrity = 'ff75433d6e80ac103f27d10a827b3bc98b997421412aed120ad2df2b1f230267';
const testCohort = '9928c5d106f3937d3f0dc10dd0580d5ec66243d92310a0b32912863f7e2401de';
const evaluationCohort = '79cf89a13629cd0f3d53d6925609def826dd90336207d597821781704e7759c0';

interface Checkpoint { runId: string; epoch: number; weightsSha256: string }
const mediaRun = '20261013_validated_media_9a2ff36f';
const textRun = '20261011T180046Z_phase2a_expanded';
const checkpoints: Record<string, Checkpoint> = {
  image_binary_resnet18: { runId: mediaRun, epoch: 6, weightsSha256: '091661700e601955ca60d52612f8aba3e400334e4c61f480682a3fe7fc3d4871' },
  fusion_binary: { runId: mediaRun, epoch: 4, weightsSha256: 'afbb5b5d7b15e0044085f6301ae17041469e58fd9efcc9ea20313b93b339219e' },
  image_six_resnet18: { runId: mediaRun, epoch: 6, weightsSha256: '34a8f54f1627cfcabae67e6e5653d6ad9596c9e9eaf9e9676f3ba054f59d5ad6' },
  fusion_six: { runId: mediaRun, epoch: 1, weightsSha256: '0574bb525d06167f00b6e290d746066185db299b71355bdaa9c98d09200c56a0' },
  '20261011T180046Z_phase2a_expanded_cnn_binary_adamw': { runId: textRun, epoch: 9, weightsSha256: 'b1dac388244fcf15085b07d9787953c7bb5e6c9528e42409b3a8bc2c8c5756cc' },
  '20261011T180046Z_phase2a_expanded_mlp_six_adamw': { runId: textRun, epoch: 10, weightsSha256: 'eb65769e4d132c35a33410f65c848af5fcd8bf9b1c7ebeb563be7f1eff93b130' },
};

export function historicalCheckpoint(evidence: PairedEvaluations, id: string): Checkpoint | undefined {
  const integrity = (evidence as PairedEvaluations & { integrity_sha256?: unknown }).integrity_sha256;
  if (integrity !== reportIntegrity || evidence.cohorts?.test.sample_count !== 6000
    || evidence.cohorts.test.id_sha256 !== testCohort || evidence.cohorts.evaluation.sample_count !== 3038
    || evidence.cohorts.evaluation.id_sha256 !== evaluationCohort) return undefined;
  return Object.hasOwn(checkpoints, id) ? checkpoints[id] : undefined;
}
