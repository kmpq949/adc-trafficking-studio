# Architecture — ADC Trafficking Studio

**Version:** 0.1.0 (Colocalization Foundation)
**Status:** Research Use Only

## 1. Execution Modes

ADC Trafficking Studio implements a dual-mode, browser-first scientific architecture so every experimental microscopy file remains strictly local on the scientist's workstation.

### Mode A — Standalone Browser Workstation (GitHub Pages / Offline Static Hosting)

All image parsing, visualization, classical segmentation, browser-native trainable pixel classification, puncta detection, compartment masking, pixel/object colocalization, spatial randomization, plate analytics, kinetics, pharmacology, and reporting run entirely in the browser using:

- **React 18.3 + TypeScript 5 + Vite 6 + Tailwind CSS 3**: Responsive three-panel microscopy workstation with dark/light theme support.
- **Native TypedArray Image Pipeline (`Uint8Array | Uint16Array | Float32Array`)**: Preserves original 8-bit, 12-bit, 16-bit, and 32-bit floating-point intensity values completely separated from 8-bit RGBA display rendering buffers.
- **Web Workers (`src/workers/`)**: Offloads segmentation, multiscale feature extraction, Random Forest training/inference, puncta detection, and spatial randomization off the main UI thread with Transferable ArrayBuffers.
- **ONNX Runtime Web (`onnxruntime-web`)**: Optional client-side AI inference interface with WebGPU execution provider when available and WASM/CPU fallback. Only executes user-supplied local `.onnx` models; never auto-downloads remote weights and never mislabels generic ONNX models as Cellpose.
- **Plotly.js (`plotly.js-dist-min`)**: Bundled locally (zero third-party CDN dependencies) for publication-grade cytofluorograms, histograms, dose-response curves, kinetic curves, plate heatmaps, and colocalization matrices.
- **Storage (`src/storage/`)**: IndexedDB for local project state and analysis snapshots, Origin Private File System (OPFS) support where available, plus portable JSON project export/import with SHA-256 checksums.

### Mode B — Optional Local Python Computational Engine (`local-engine/`)

An optional workstation-local FastAPI service bound strictly to `127.0.0.1` (`localhost`) providing:

- **Native Cellpose (`local-engine/cellpose/runner.py`)**: Direct integration with the installed Python `cellpose` package (pinned compatibility checks, GPU/CPU selection, nuclear and whole-cell models, flow/cellprob/diameter/min_size controls, batch processing). Explicitly reports unavailable when `cellpose` is not installed.
- **Native ilastik (`local-engine/ilastik/runner.py`)**: Headless execution of user-trained `.ilp` pixel classification projects via the installed `ilastik` CLI, capturing software version and `.ilp` SHA-256 checksum, parsing probability maps, thresholding, and separating objects. Explicitly reports unavailable when `ilastik` is not installed.
- **Reference Python / Volumetric Analysis (`local-engine/segmentation/`, `local-engine/volumetric-analysis/`)**: SciPy / scikit-image 2D & 3D segmentation, 3D Euclidean distance transform, and volumetric colocalization for large Z-stacks.
- **Same-Origin Local Serving**: Serves the compiled `dist/` frontend from `http://127.0.0.1:8765` so users never need to disable browser mixed-content security or expose localhost to remote HTTPS origins.

## 2. Core Data Flow

```text
Raw Image Files (TIFF / Multi-page TIFF / OME-TIFF / PNG / JPEG / Folders / Harmony TXT)
        │
        ▼
[Importers & Metadata Parser] ──► Native TypedArray Stack (T, C, Z, Y, X) + SHA-256 + Calibration (µm/px, µm/z)
        │
        ├──► Display Renderer (Independent LUT, Min/Max, Gamma, Scale Bar, Overlays)
        │
        └──► Dual-Track Preprocessing
               ├─► Segmentation Track (Optional smoothing / DoG / LoG / background removal)
               └─► Quantitative Track (Unmodified raw OR explicit flat-field/dark-current/background corrected)
                       │
                       ▼
        [Segmentation Provider Interface]
          • Classical Browser (Otsu / Adaptive / EDT / Seeded & Membrane-Guided Watershed)
          • Browser-Native Random Forest Pixel Classifier (ilastik-inspired, anti-circularity guardrails)
          • Local ONNX Model (User-supplied .onnx via onnxruntime-web)
          • Native Cellpose (Optional Local Python Engine)
          • Native ilastik (Optional Local Python Engine)
          • Imported Labeled Masks + Manual Brush/Polygon/Split/Merge Editor
                       │
                       ▼
        [Independent Subcellular Puncta Detection]
          • ADC Puncta (LoG / DoG / Top-Hat / Adaptive / AI Probability + Watershed + Cluster Flagging)
          • Organelle Structures (Independent per marker; no cross-channel leakage)
                       │
                       ▼
        [Per-Cell Compartment Mask Generator]
          • Whole Cell, Nucleus, Calibrated Plasma Membrane Band, Intracellular, Cytoplasm
          • Organelle+ / Organelle− Cytoplasm, ADC Puncta / Diffuse Intracellular, Overlap
                       │
                       ▼
        [Quantitative Engines]
          • Intensity & Distribution Ratios (Numerator/Denominator preserved; null + warning on zero denom)
          • Pixel Colocalization (Pearson, Spearman, MOC, Thresholded M1/M2, Costes, Li ICQ, Jaccard, Dice)
          • Object Colocalization (Centroid, Overlap/IoU/Dice, Calibrated Surface/Boundary Distance + Explanations)
          • Organelle Abundance, Intensity Enrichment & Occupancy-Adjusted Enrichment
          • Spatial Analysis (Membrane/Nucleus Radial Distribution + Cell-Constrained Object & PSF-Block Randomization)
          • Multi-Organelle Matrices, 96/384-Well Plate Aggregation, Kinetics & 3PL/4PL Pharmacology
          • Automated QC Warnings & Exclusion Audit Trail
                       │
                       ▼
        [Export & Reproducibility]
          • CSV / 15-Sheet Excel (.xlsx) / Self-Contained HTML Report / JSON Project / 16-bit TIFF Masks / SVG-PNG Plots
```

## 3. Directory Map

- `src/types/` — Core TypeScript interfaces for 5D image stacks, masks, objects, metrics, plate maps, QC records, and projects.
- `src/importers/` — Zero-dependency TIFF/Multi-page TIFF/OME-TIFF reader & writer, filename regex & Operetta XML parser, external Harmony/CSV table importer, and synthetic ground-truth generator.
- `src/viewer/` — Interactive multichannel canvas viewer with LUTs, gamma, zoom/pan, pixel inspector, overlays, split/grid views, manual mask editor, and AI scribble painter.
- `src/segmentation/` — Dual-track preprocessing, exact 2D Felzenszwalb-Huttenlocher EDT, priority-queue watershed, classical nuclear/membrane-guided cell segmentation, ONNX provider, and local-engine client.
- `src/pixel-classifier/` — Multiscale feature bank (Gaussian, Gradient, DoG, LoG, Hessian eigenvalues, Local Variance) and browser-native balanced Random Forest pixel classifier with JSON model persistence.
- `src/spot-detection/` — Dedicated multiscale LoG/DoG/Top-Hat/AI-probability puncta detector with watershed splitting and unresolved-cluster flagging.
- `src/quantification/` — Per-cell compartment mask generation, raw/background-corrected intensity metrics, ratio integrity checks, and automated scientific QC engine.
- `src/colocalization/` — Pixel-level colocalization (Pearson, Spearman, MOC, M1/M2, Costes, Li ICQ, Jaccard, Dice), object-level colocalization (centroid/overlap/distance), enrichment, and multi-organelle matrix engine.
- `src/spatial-analysis/` — Radial/perinuclear/peripheral distributions and seeded spatial randomization (cell-constrained object permutation and Costes PSF-block shuffling).
- `src/plate-analysis/` — 96-well and 384-well plate map management, CSV import, and cell-weighted well aggregation.
- `src/kinetics/` — Continuous-exposure vs pulse-chase kinetic modeling (exponential internalization/accumulation/decay, $t_{1/2}$, $T_{\max}$, AUC, fit diagnostics).
- `src/pharmacology/` — Levenberg-Marquardt 3PL and 4PL logistic dose-response fitting with EC50/IC50, absolute potency extrapolation flags, 95% CIs, and residual diagnostics.
- `src/workers/` — Web Worker entrypoints and typed RPC bridge with cancellation and progress telemetry.
- `src/reporting/` — CSV, 15-worksheet OOXML `.xlsx` workbook, self-contained HTML report, and 16-bit TIFF mask exporters.
- `src/storage/` — IndexedDB and portable JSON project persistence with SHA-256 provenance tracking.
- `local-engine/` — Optional FastAPI local computational engine (native Cellpose, native ilastik, scikit-image/SciPy classical & 3D volumetric analysis).
