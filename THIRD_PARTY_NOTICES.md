# Third-party licenses and distribution

The exact compiled frontend includes React, React DOM, Scheduler, Lucide React (including Feather-derived icons), Tailwind CSS and a Vite runtime helper. Applicable upstream license and copyright texts are preserved in [third_party_licenses](third_party_licenses/INDEX.json). The index records the exact pinned versions and origin of each notice. The runtime wheel and frontend dependency inventories are recorded separately in [DEPENDENCY_INVENTORY.json](DEPENDENCY_INVENTORY.json).

Python wheels and frontend development packages are installed separately from verified official sources. They are not part of the prospective Git tracking set. The index records remaining upstream notice gaps for non-distributed development or optional packages. Full binary redistribution would require a separate review of those packages and their bundled components.

Project source ownership, contributor consent, copyright attribution, and project licensing are pending owner decisions. Model weights, learned vocabularies, original datasets, proprietary training environment files and university branding are outside the source distribution. Data and initialization provenance must be reviewed before artifact redistribution. See [dataset information](docs/DATASETS.md) and [trusted installation](docs/INSTALLATION.md).


## What travels with the source

The compiled JavaScript includes React and React DOM 19.0.0, Scheduler 0.25.0, Lucide React 0.468.0 with Feather portions, and a Vite 6.4.6 runtime helper. Generated styles use Tailwind CSS 3.4.17, including its [separate Preflight notice](third_party_licenses/npm/tailwindcss_3.4.17/Preflight-LICENSE). The CSS refers to system fonts. No font binaries or remote font imports are required. The [index](third_party_licenses/INDEX.json) maps the 294 frontend resolutions, 33 Python distributions including bootstrap pip, and the separate Feather attribution to the available notices.

## Exact notice gaps outside the distributed runtime

The following publish MIT metadata, but the exact releases lack a complete standalone MIT notice. The packages themselves are outside this source distribution and its compiled application. Do not redistribute their packages or bundle their code without resolving the applicable terms first.

- [@napi-rs/lzma-linux-x64-gnu 1.5.1](https://github.com/Brooooooklyn/lzma/tree/f164df92d83e095f195d628b1a68a141ae2eb638) is an optional Linux binary.
- [dlv 1.1.3](https://github.com/developit/dlv/tree/e636db817a96e4ca4710b407163fb992748b3b80) is a build dependency. Its README license reference is preserved.
- [stackback 0.0.2](https://github.com/shtylman/node-stackback/tree/v0.0.2) is development tooling. The embedded V8 notice is retained separately.

Upstream copyright notices and attribution addresses belong to their respective authors. Their inclusion does not imply endorsement or a license for Verity.
