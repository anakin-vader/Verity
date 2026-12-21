# Functional acceptance

These results cover provisioned, relocated Windows x64 CPU installations. Each used synthetic inputs. No held-out examples were scored.

| Check | Accepted reference | Remediated application |
|---|---:|---:|
| Automated localhost HTTP checks | 35/35 | 35/35 |
| HTTP checks during operator-reported disconnection | 35/35 | 35/35 |
| Operator-confirmed browser observations | 17/17 | 17/17 |
| Model selections | 17/17 | 17/17 |
| Default workflows | 5/5 | 5/5 |
| Largest default probability difference from R3 | 0 | 6.623 × 10⁻⁸ or less |

The original absolute tolerance was 1 × 10⁻⁶. Model identities, ordered categories, reliability and abstention decisions were preserved. The remediated frontend suite recorded 122 passes and two skips. Optional checks need additional historical fixtures. The skips do not count as passes.

The operator confirmed external disconnection, observed each check in a browser and confirmed shutdown. The harness required the port to close, recorded graceful return or interruption and found zero unexpected original-project reads at the Python audit boundary. The socket guard was tested separately. These controls do not measure every system network interface or every native file operation.

## Evidence scope

- Accepted reference manifest SHA-256 `78e1410172d1fff6087dd4e8183f9148b28ddab225ca345c920de5819cb96921`.
- Remediated application tested under manifest SHA-256 `80737fe50eb90598837d59dfae3c8ac9428e80e12e3f87eb1d3df97bd5f84d42`.
- Subsequent documentation, attribution and package inventory updates have a different digest. The application, dependency locks, synthetic fixtures and local catalog remain byte-identical to the tested version. Use the independently approved digest of the actual checkout during setup. The private GitHub fresh-clone qualification subsequently passed on baseline commit `dc30f3cf0bf208cc28508da3b93d42d6bdd40b02` (manifest SHA-256 `2ea7d08e5e189995a1427e499703196c729c9f86ca32513ddebba49cdaa25bf7`). The portfolio documentation revision preserves all application, lock, fixture and private artifact bytes.

## Independent private GitHub fresh-clone qualification

An independent clone in a separate directory containing spaces contained exactly the 498 approved source files. Its source-only run rejected the missing catalog safely. Local provisioning supplied all 113 authorized private files and verified all 108 model-file bindings. The fresh Windows CPU install verified 33 wheels and passed dependency consistency checks.

| Clone-specific check | Result |
|---|---:|
| Registered model selections | 17/17 |
| Default workflows | 5/5 |
| Automated HTTP checks | 35/35 |
| Reference HTTP response fixtures | 18/18 identical |
| Maximum probability difference | 6.62222299219195 × 10⁻⁸ |
| Network guard and original-project isolation | Pass at tested boundaries |
| Graceful shutdown and port closure | Pass |

The original 10⁻⁶ tolerance was preserved. The clone qualification was automated. The 17 manual browser observations and 35 disconnected HTTP checks were performed earlier on the byte-identical remediated runtime and fixtures, and their evidence was reused. Qualification receipts and local paths remain private. No new held-out evaluation was performed.

## Repeat locally when needed

Use a fresh directory containing spaces. Complete [installation](INSTALLATION.md) and the five-workflow check. Start the server in one foreground terminal. From a second terminal at the project root run the following in a trusted checkout.

```powershell
.\.venv\Scripts\python.exe -E -s -B .\verify_running_app.py
```

The checker saves local receipts in `.runtime`. For a disconnected test, disconnect external networking before server startup and keep loopback available. In a fresh browser session verify navigation and reload, both text tasks, PNG/JPEG/WebP image input, both paired tasks, historical and legacy disclosures, unfamiliar-word abstention, visible corrupt and oversized upload errors, recovery, missing inputs and disabled six-class image-only inference. Stop the foreground server with Ctrl+C and verify shutdown before reconnecting. Keep run receipts private. Local checks cannot establish physical testing on a different computer.
