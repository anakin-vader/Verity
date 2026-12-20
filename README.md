# Verity · Multimodal category classification

Verity is a Windows CPU research application for comparing text, image and paired predictions on Fakeddit categories. It shows which model produced a score, where its evaluation came from and when the model abstains. **A predicted category does not verify the factual truth of a claim.**

> **Source-only distribution.** The source includes the React interface, FastAPI service, compiled UI, synthetic checks and pinned dependency specifications. Real predictions require a separately authorized local catalog of 113 files. No public model download is approved. See [provisioning](docs/INSTALLATION.md#trusted-local-assets).

## Explore the application

- **Analysis Studio** runs predictions on text, images or text–image pairs.
- **Model Lab** exposes model selection and saved metrics with their evaluation provenance.
- **Data Observatory** presents aggregate dataset and study information.

| Input | Binary | Six-class |
|---|---|---|
| Text | CNN | TF-IDF MLP |
| Image | ResNet18 | Unavailable |
| Text and image | Fusion | Legacy fusion demo |

The local model catalog contains 17 entries. Reliability warnings and abstention come from each model's saved validation evidence. Legacy six-class fusion has documented shared-encoder fitting-component exposure involving 1,927 validation and 2,546 test records. The separate component-safe research series ended without a qualifying replacement.

The strongest component-safe six-class fusion checkpoint reached **0.621903 tuning macro-F1**. It was never promoted. None of the 30 evaluated checkpoints passed all eight protected floors.

## Run and verify

1. Read the [security and privacy guidance](docs/SECURITY.md). Use a trusted, single-user Windows x64 machine. The tested Python version is pinned for reproducibility and predates later security fixes.
2. Follow [installation](docs/INSTALLATION.md) to provision the approved assets and hash-locked wheels. The compiled frontend needs no Node installation.
3. Check the five workflows, start the foreground server and open `http://127.0.0.1:8104/`. Press Ctrl+C to stop.
4. Review [acceptance evidence and local checks](docs/ACCEPTANCE.md). The provisioned Windows edition passed model selection, probability parity and disconnected browser checks. This evidence covers local inference, not independent scientific validation or a fresh remote clone.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Dataset access and citation](docs/DATASETS.md)
- [Models and reported metrics](docs/MODELS.md)
- [Scientific methodology and limitations](docs/SCIENCE.md)
- [Dependencies and distribution review](THIRD_PARTY_NOTICES.md)

The code publication license, personal attribution and redistribution rights are pending owner review. Local learned assets live under `platform/artifacts/` and are excluded from prospective Git tracking.
