# Security & Enterprise Compliance — ADC Trafficking Studio

**Designation:** Research Use Only

## Local-First Privacy & Data Handling

1. **Zero Experimental Data Uploads:** All microscopy image decoding, preprocessing, segmentation, trainable pixel classification, quantification, plotting, and export execute 100% locally in the user's browser (Mode A) or on the user's local workstation (Mode B). No microscopy images, metadata, compound identifiers, or results are transmitted to external servers.
2. **No Third-Party CDNs:** All JavaScript, CSS, visualization libraries (Plotly.js), icons, and WebAssembly binaries are bundled into the static build. The application operates completely offline once served or opened from an internal static host.
3. **No Telemetry or External Accounts:** Zero analytics, zero tracking beacons, zero mandatory external API keys or AI accounts.
4. **No Automatic Model Downloads:** Neither the browser ONNX provider nor the optional Python local engine downloads model weights without explicit user action. Local `.onnx`, Cellpose, or `.ilp` paths are explicitly selected by the user and hashed (SHA-256) in provenance metadata.
5. **Local Engine Security Boundaries (`local-engine/`):**
   - Strictly binds to `127.0.0.1` by default (never `0.0.0.0` unless explicitly configured by workstation administrator).
   - Restricts CORS `allow_origins` strictly to `localhost` / `127.0.0.1` origins.
   - Validates filesystem paths against traversal before reading local ilastik `.ilp` files or writing temporary outputs.
   - Serves the compiled static frontend on the same local origin (`http://127.0.0.1:8765`) so users never need to disable browser security policies or mixed-content protections.
6. **Repository Hygiene:**
   - `.gitignore` blocks proprietary microscopy formats (`.nd2`, `.czi`, `.lif`, `.ims`), trained binary weights (`.onnx`, `.pt`, `.pth`, `.ilp`, `.h5`), and environment files (`.env`).
   - All bundled examples are 100% synthetic mathematically generated fluorescence phantoms containing no proprietary compounds, patient data, or experimental images.
7. **Browser Storage Transparency:**
   - Project metadata and analysis snapshots are stored in the browser's IndexedDB (subject to browser storage eviction quotas; typically several hundred MB to GB depending on disk space).
   - Original imported files are never modified or overwritten. Users are encouraged to export portable `.json` project packages and `.xlsx`/`.csv` outputs to controlled network/ELN storage.

## Dependency & Vulnerability Governance

- Dependencies are version-pinned in `package.json` / `package-lock.json` and `local-engine/requirements.txt`.
- Third-party license inventory and SBOM can be generated via `npm ls --all --json` and `npm audit --omit=dev`.
- Model weight licenses (e.g., Cellpose BSD-3-Clause, custom user ONNX weights) must be reviewed independently of application source code before redistribution.
