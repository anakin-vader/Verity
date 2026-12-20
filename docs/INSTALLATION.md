# Windows x64 CPU installation

Use a trusted personal Windows x64 environment with **8 GiB available RAM** at startup. Read [security and troubleshooting](SECURITY.md) before proceeding. The qualified setup uses the signed [CPython 3.12.10 x64 installer](https://www.python.org/downloads/release/python-31210/) and the Microsoft Visual C++ x64 runtime. The interpreter is superseded. Do not use this configuration for public or multi-user serving.

## Trusted local assets

1. Obtain a trusted, reviewed source revision and its expected `PACKAGE_MANIFEST.json` SHA-256 through an independent channel. Inspect the source before running scripts. A sidecar from the same download cannot establish authenticity.
2. Obtain permission and a complete, independently authenticated catalog from its authorized custodian. No public artifact source is approved. A source-only checkout cannot run predictions. The catalog consists of 108 registered model-file bindings plus `registry.json`, `media_registry.json`, `dataset_audit.json`, `paired_evaluation_summary.json` and `training_scope.json`.
3. In a clean checkout, place only the 113 files listed under `platform/artifacts/` in the manifest at those exact relative paths. Never use symbolic links, junctions or arbitrary downloaded Joblib files. Do not overwrite an existing catalog. Keep the directory private and protected against concurrent changes.
4. Stage the 33 exact wheel filenames from [the inventory](../DEPENDENCY_INVENTORY.json) in a separate local directory. Use the [official PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/) for torch and torchvision and [PyPI](https://pypi.org/) for the remainder. The bootstrap lock pins pip and the runtime lock pins the other 32 distributions. Compare all SHA-256 digests before installation. Never substitute a similarly named wheel. The wheel files, Python runtime and trained artifacts are supplied separately.
5. From the checkout root in normal PowerShell, verify the expected manifest and all files before setup. Enter the approved digest without quotes. Use a fully qualified local path for the wheel directory.

```powershell
$ErrorActionPreference = 'Stop'
$manifestSha = Read-Host 'Independently approved manifest SHA-256'
if ($manifestSha -notmatch '^[0-9a-fA-F]{64}$' -or (Get-FileHash -LiteralPath .\PACKAGE_MANIFEST.json -Algorithm SHA256).Hash -ne $manifestSha) { throw 'Manifest mismatch' }
$catalog = @( (Get-Content -LiteralPath .\PACKAGE_MANIFEST.json -Raw | ConvertFrom-Json).files | Where-Object { $_.path -like 'platform/artifacts/*' } )
if ($catalog.Count -ne 113 -or @(Get-ChildItem -LiteralPath .\platform\artifacts -Force -File -Recurse).Count -ne 113) { throw 'Catalog count mismatch' }
$wheelDir = Read-Host 'Trusted local wheel directory'
foreach ($wheel in (Get-Content -LiteralPath .\DEPENDENCY_INVENTORY.json -Raw | ConvertFrom-Json).python_wheels) {
    if ((Get-FileHash -LiteralPath (Join-Path $wheelDir $wheel.wheel) -Algorithm SHA256).Hash -ne $wheel.sha256) { throw 'Wheel mismatch' }
}
.\Setup-Laptop.ps1 -ManifestSha256 $manifestSha -Wheelhouse $wheelDir
```

Setup checks the signed interpreter, verifies the whole package and both registries, creates a new `.venv`, installs only local hash-pinned wheels and runs `pip check`. If the Python launcher cannot locate the verified installation, provide its full executable path with `-PythonExe`. Stop on any error. Keep the checkout and offline wheel directory under your exclusive control.

## Run locally

After setup succeeds, run the synthetic checks in the same terminal. Start only after they pass.

```powershell
.\Check-Laptop.ps1 -ManifestSha256 $manifestSha
```

```powershell
.\Start-Verity.ps1 -ManifestSha256 $manifestSha -ApproveLocalStart
```

Open `http://127.0.0.1:8104/` and keep the foreground window open. Stop with Ctrl+C. The launcher uses `.runtime` for local output. Swagger and ReDoc are disabled. The local JSON OpenAPI schema remains available. No dataset, GPU, Node installation or training step is required for inference.

## Frontend development

The shipped build is under `platform/frontend/dist`. In a separate development copy, use the reviewed Node.js 24.24.0 and pnpm 11.25.0 toolchain from `platform/frontend`. Run `pnpm install --frozen-lockfile`, `pnpm test` and `pnpm run build`. Some contract tests require private historical fixtures and skip when absent. A changed build needs a new review, manifest and qualification before serving. Never bypass a hash failure.
