# Architecture

React and TypeScript render the Analysis Studio, Model Lab, Data Observatory and model selectors. The bundled Vite output is served by the same FastAPI and Uvicorn localhost process as the JSON API.

The backend routes text, image and paired requests to the selected model family. Its text path applies the saved preprocessing and vocabulary or TF-IDF vectorizer. The upload path validates and decodes images before the saved image transformations run. Neural models use CPU Torch. Fusion uses text and ResNet18 features. Calibration, configured class thresholds and unfamiliar-input checks determine reliability and abstention. Saved aggregate endpoints carry their original cohort and model attribution.

The app launcher resolves paths relative to the project directory and sets a dataset-free inference environment. Backend settings `VERITY_ARTIFACT_DIR`, `FAKEDDIT_DATA_ROOT` and `VERITY_CORS_ORIGINS` are available to developers. Use the reviewed launcher for regular operation. The app does not need the original dataset tree, Spark, Hadoop, MongoDB, private run receipts or a GPU to serve predictions.


## Request and storage boundaries

1. The static bundle in `platform/frontend/dist` submits text or encoded images to the local API. Optional interactive API documentation is disabled.
2. The backend in `platform/backend/app` validates the request and resolves the requested workflow and model from the verified local catalog. Image-only requests support binary classification.
3. The response includes ordered scores, the selected model and its reliability context. Historical reports use saved identifiers and cohort digests. The interface keeps those reports separate from current predictions.

The source includes the public file inventory and verification code. The private catalog supplies the actual model files and aggregate reports. See [installation](INSTALLATION.md) for the directory contract and [security](SECURITY.md) for its trust assumptions.
