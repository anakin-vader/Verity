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
- Subsequent documentation, attribution and package inventory updates have a different digest. The application, dependency locks, synthetic fixtures and local catalog remain byte-identical to the tested version. Use the independently approved digest of the actual checkout during setup. A remote fresh-clone check is still pending.

## Repeat locally when needed

Use a fresh directory containing spaces. Complete [installation](INSTALLATION.md) and the five-workflow check. Start the server in one foreground terminal. From a second terminal at the project root run the following in a trusted checkout.

```powershell
.\.venv\Scripts\python.exe -E -s -B .\verify_running_app.py
```

The checker saves local receipts in `.runtime`. For a disconnected test, disconnect external networking before server startup and keep loopback available. In a fresh browser session verify navigation and reload, both text tasks, PNG/JPEG/WebP image input, both paired tasks, historical and legacy disclosures, unfamiliar-word abstention, visible corrupt and oversized upload errors, recovery, missing inputs and disabled six-class image-only inference. Stop the foreground server with Ctrl+C and verify shutdown before reconnecting. Keep run receipts private. Local checks cannot establish physical testing on a different computer.
