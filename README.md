# Verity — Multimodal Fake News Classification Using Deep Learning

Verity predicts **Fakeddit dataset categories** from text, images or text–image pairs. It does not independently establish the factual truth of a claim. Model scores describe learned dataset patterns and are presented with their evaluation provenance, reliability warnings and abstention decisions.

![Python, PyTorch CPU, FastAPI, React, TypeScript and offline CPU inference](docs/assets/technology.svg)

## Project overview

Verity is an academic group research project and a local AI/ML application built for exploring multimodal classification, comparing trained models and understanding prediction reliability. A React interface and a FastAPI service run together on a Windows x64 CPU installation.

> **Source-only repository.** The 113 private model and supporting artifact files are excluded. Actual prediction requires separately authorized local provisioning. Original datasets are excluded, no public model download is approved, and there is no cloud deployment. See the [installation guide](docs/INSTALLATION.md#trusted-local-assets).

## Key achievements

| Verified capability | Result |
|---|---:|
| Registered model selections | 17/17 exercised |
| Supported prediction workflows | 5/5 verified |
| Model-file bindings | 108/108 verified |
| Automated localhost HTTP checks | 35/35 passed |
| Disconnected HTTP and browser checks | 35/35 and 17/17 passed |
| Frontend tests | 122 passed, 2 skipped |
| Independent private GitHub fresh-clone qualification | Passed |
| Maximum observed fixture probability difference from accepted R3 | 6.62 × 10⁻⁸ (tolerance 10⁻⁶) |

These are functional and integrity results on the reviewed Windows CPU configuration. Scientific qualification is model- and cohort-specific.

## Key features

- **Analysis Studio** — text, image and combined predictions with model and taxonomy selection, score distributions, reliability warnings and abstention.
- **Model Lab** — compare saved evaluations with explicit model identities, cohort attribution and historical scope.
- **Data Observatory** — inspect aggregate dataset coverage and separated validation roles.
- **How It Works** — explains inputs, model selection, reliability and the limits of category classification.
- Offline CPU inference, local image upload validation, recovery after rejected inputs and verified model artifacts.

| Input | Binary | Six-class |
|---|---|---|
| Text | Text CNN | TF-IDF MLP |
| Image | ResNet18 | Unavailable |
| Text + image | Binary fusion | Legacy six-class fusion demo |

## Application screenshots

Captured from the qualified localhost application with the approved synthetic title and gradient image. These illustrative predictions are synthetic fixture results and do not measure accuracy or factual truth.

**Analysis Studio — binary text**

[![Binary text prediction and reliability decision](docs/assets/analysis-text.webp)](docs/assets/analysis-text.webp)

| Image prediction and abstention | Text + image prediction |
|---|---|
| [![Binary image prediction](docs/assets/analysis-image.webp)](docs/assets/analysis-image.webp) | [![Binary multimodal prediction](docs/assets/analysis-fusion.webp)](docs/assets/analysis-fusion.webp) |
| **Model Lab** | **Data Observatory** |
| [![Saved model and evaluation provenance](docs/assets/model-lab.webp)](docs/assets/model-lab.webp) | [![Aggregate dataset and cohort information](docs/assets/data-observatory.webp)](docs/assets/data-observatory.webp) |

**How It Works**

[![Explanation of classification and reliability](docs/assets/how-it-works.webp)](docs/assets/how-it-works.webp)

## System architecture

![Verity architecture: React frontend, FastAPI, verified model selection, modality preprocessing, inference and reliability decisions](docs/assets/architecture.svg)

FastAPI serves the bundled frontend and the local prediction API. The verified registries resolve model selections and file identities. Text inputs use the saved token or TF-IDF representation, images are validated and transformed locally, and fusion models combine their respective text and image representations. The response carries ordered category scores, saved calibration and threshold context, warnings and model identity. See [architecture](docs/ARCHITECTURE.md).

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Lucide |
| Backend | Python 3.12.10, FastAPI, Uvicorn |
| ML and preprocessing | PyTorch CPU, Torchvision, scikit-learn, NumPy, Pillow, Joblib |
| Verification | Hash-pinned manifests and wheels, Python functional fixtures, Vitest frontend tests, localhost HTTP and manual offline browser checks |

The compiled frontend is included. Node is needed only for frontend development. Exact dependencies and compatible toolchains are listed in [installation](docs/INSTALLATION.md) and the [dependency inventory](DEPENDENCY_INVENTORY.json).

## Dataset and methodology

Fakeddit is a multimodal dataset with categories assigned through distant supervision. Verity used overlapping text archives and the eligible paired image subset. Component-safe studies grouped related records, removed documented exact-input label conflicts and separated training, tuning, calibration, matched validation and reserved test roles.

The strict six-class fusion study used 321,558 training, 19,551 tuning, 8,507 calibration and 8,314 matched-validation records, with 38,283 reserved test records. Reserved test examples were not scored during this research series. [Dataset citation and access](docs/DATASETS.md) and [scientific methodology](docs/SCIENCE.md) explain provenance and restrictions.

## Model architecture and performance

Each row describes the active default on its **own saved validation-evaluation cohort**. Different tasks and cohorts have different difficulty, size and exposure. The table is descriptive and cannot support a matched performance ranking.

| Default workflow and architecture | Evaluation records | Accuracy | Macro-F1 | Study disposition |
|---|---:|---:|---:|---|
| Binary text · Text CNN | 13,612 | 0.817808 | 0.810574 | Component-safe default accepted |
| Six-class text · TF-IDF MLP | 7,556 | 0.690180 | 0.556258 | Historical default retained |
| Binary image · ResNet18 | 8,993 | 0.702991 | 0.701892 | Default retained after corrected study rejection |
| Binary text + image · Fusion | 8,993 | 0.826198 | 0.825550 | Default retained after replacement rejection |
| Six-class text + image · Legacy fusion | 3,038 | 0.728440 | 0.604342 | Legacy demo; strict qualification unmet |

Exact model IDs are recorded in the [model catalog](docs/MODELS.md). Historical 300k text and 6,000-example paired benchmark results retain their original model and cohort attribution.

**Component-safe six-class fusion research — tuning macro-F1**

| Research intervention | Best tuning macro-F1 |
|---|---:|
| Original frozen-feature head | 0.583937 |
| Modality-specific residual head | 0.614689 |
| Adapted Text CNN (epoch 3) | **0.621903** |
| Hard-negative ranking, coefficient 0.10 | 0.550363 |
| Hard-negative ranking, coefficient 0.005 | 0.613946 |

All five experiments completed. None of the 30 checkpoints passed all eight protected precision and recall floors. The strongest candidate remained unpromoted and downstream evaluation was ineligible. The legacy default has shared-encoder fitting-component exposure involving 1,927 validation and 2,546 test records in the broader paired splits. The corrected 329,480-image study also completed and was quality-rejected. See [scientific results and limitations](docs/SCIENCE.md).

## Testing and reproducibility

The provisioned remediated edition passed the original 35 automated HTTP checks, 35 disconnected HTTP checks and 17 operator-confirmed disconnected browser checks. An independent clone of the private source repository then passed source integrity validation, missing-artifact safeguards, authorized local provisioning, fresh hash-locked CPU installation, 17 model selections, five default workflows, network-guard checks and 35 automated HTTP checks. The clone reused prior manual offline evidence for its byte-identical application and fixtures.

The original absolute probability tolerance of 10⁻⁶ remained in force. Model identities, class order, reliability and abstention decisions were preserved. These are reproducibility checks with synthetic fixtures; new held-out scientific evaluation was outside their scope. See [functional acceptance](docs/ACCEPTANCE.md).

## Installation and authorized model provisioning

1. Use a trusted Windows x64 machine with at least 8 GiB available RAM, the independently verified CPython 3.12.10 x64 installer and Microsoft Visual C++ x64 runtime. Read the [interpreter security limitation](docs/SECURITY.md#platform-limits).
2. Obtain an independently approved source manifest digest and all **113 authorized private artifacts** from the authorized custodian. Provision the exact paths under `platform/artifacts/` and verify their digests. No public download is available.
3. Obtain the 33 exact trusted wheels using the [dependency inventory](DEPENDENCY_INVENTORY.json). Follow [installation and provisioning](docs/INSTALLATION.md) to verify the files, create a fresh environment and run the synthetic checks.
4. Start the foreground CPU server using the reviewed launcher and approved manifest digest. Open `http://127.0.0.1:8104/` in a browser. Stop with Ctrl+C.

No original project directory, original datasets, training environment, GPU, or Node installation is needed for provisioned inference. A source-only clone without the catalog fails safely before prediction.

## Scientific and security limitations

- Fakeddit labels are dataset categories derived from weak supervision. Verity cannot independently verify factual claims, detect AI-generated images or establish an image's authenticity.
- Six-class image-only inference is intentionally unavailable. Strict component-safe six-class fusion qualification remains unmet. Historical model scores retain their documented exposure and cohort limitations.
- Calibration and abstention are based on saved validation evidence. Their reported scores are not probabilities that a real-world claim is true.
- The qualified Python 3.12.10 interpreter predates later security fixes. The reviewed configuration is for trusted, single-user localhost use with verified artifacts. No security scan guarantees absolute security. Joblib may execute code when loading artifacts.
- Three exact upstream notice gaps remain for non-distributed optional or development packages. See [third-party notices](THIRD_PARTY_NOTICES.md) and [security guidance](docs/SECURITY.md).

## Documentation

| Guide | Purpose |
|---|---|
| [Installation and provisioning](docs/INSTALLATION.md) | Offline CPU setup, model and wheel verification |
| [Architecture](docs/ARCHITECTURE.md) | Source flow and application boundaries |
| [Dataset](docs/DATASETS.md) | Citation, eligible access and redistribution limits |
| [Model catalog](docs/MODELS.md) | Exact model IDs and validation provenance |
| [Scientific methodology](docs/SCIENCE.md) | Studies, protected gates, rejected candidates and limitations |
| [Acceptance](docs/ACCEPTANCE.md) | Functional and independent clone verification |
| [Security and troubleshooting](docs/SECURITY.md) | Runtime trust, limitations and safe recovery |
| [Third-party notices](THIRD_PARTY_NOTICES.md) | Dependency licensing and remaining gaps |

## Contributors and licensing

Verity originated as an academic group project. **Pratyush Darji** is the Git author for this portfolio edition. Additional teammate attribution, source ownership and publication permission remain pending. No individual ownership or contribution claims are made beyond the approved attribution.

No project-wide license has been assigned. Applicable third-party copyright and license notices are retained in [third-party notices](THIRD_PARTY_NOTICES.md). Model weights, learned vocabularies, original datasets and private research evidence remain excluded from source distribution; their redistribution requires separate clearance. See [citation metadata](CITATION.cff).
