# Security, privacy and troubleshooting

## Trust boundary

Use a private, single-user machine and a trusted local checkout. Keep the server on loopback. There is no public deployment, account system or multi-user isolation. Close unrelated browser sessions and avoid sensitive inputs. Use the reviewed launcher with its default configuration, no custom CORS origins and no untrusted local services. Keep dependencies, runtime output and the complete artifact tree outside version control.

An authentic reviewed manifest establishes which bytes to expect. The verifier checks the file digests and the two pinned registries before loading the catalog. It cannot make arbitrary model files safe. [Joblib deserialization can execute code](https://joblib.readthedocs.io/en/stable/generated/joblib.load.html). Reject untrusted files even if their supplier provides a matching digest. Never edit an expected digest to clear a failure.

## Platform limits

The locked application packages and the interpreter have separate security lifecycles. The qualified Python 3.12.10 Windows build predates [later security fixes](https://www.python.org/downloads/release/python-31216/), including changes to Windows MIME file lookup. Static file responses use MIME detection. Use only a trusted local filesystem with no untrusted MIME overrides. The application accepts image and text requests and has no archive upload workflow. Never unpack untrusted archives with this environment.

The network policy checks the approved socket module bytes. Do not bypass the check to use a different interpreter. A maintained runtime migration requires separate verification of the interpreter, native wheels, socket policy, localhost isolation and prediction parity. A clean package advisory scan cannot certify the interpreter, OS, bundled native libraries or future releases.

## Troubleshooting

| Symptom | Safe action |
|---|---|
| Missing or unconfined file | Check authorization, the catalog layout and completeness. Stop on unexpected links, modified files or unknown provenance. |
| Invalid signature, wheel or manifest mismatch | Stop. Compare against independent trusted records. Never disable signature or package verification. |
| Setup sees an existing environment | Preserve it. Use a new clean copy for a new installation. |
| Low memory or occupied port | Free memory by closing your own applications or stop your previous foreground server. Leave other processes alone. |
| Invalid upload | Use a supported PNG, JPEG or WebP within the displayed limits. A rejection must leave no new prediction. |
| Low confidence or abstention | Inspect model history and reliability. Never treat an abstention as a factual decision. |
| Unexpected network request or failed parity | Stop the server. Keep logs private and compare the environment and package to the approved version. |

Share only redacted reproduction steps and synthetic examples. Do not attach user inputs, machine paths, local receipts, credentials or trained artifacts to issue reports.
