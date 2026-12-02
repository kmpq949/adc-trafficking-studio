# ADC Trafficking Studio v0.1.0 — Colocalization Foundation

**AI-Powered Colocalization, Internalization & Subcellular Quantification**

> **RESEARCH USE ONLY:** ADC Trafficking Studio is scientific research software intended for pharmaceutical, biotechnology, and academic research on antibody-drug conjugates (ADCs), therapeutic antibodies, intracellular trafficking, and organelle colocalization. It is **not** validated for clinical or diagnostic use. Fluorescence colocalization alone does **not** prove direct molecular interaction, luminal organelle entry, intact ADC delivery, or payload release.

---

## Highlights

- **100% Local-First Browser Workstation (Mode A):** Runs directly from static hosting (GitHub Pages or offline local server) with zero experimental file uploads, zero third-party CDNs, and zero telemetry.
- **Native Bit-Depth Quantitative Integrity:** Reads uncompressed, PackBits, Deflate, and LZW 8-bit, 12-bit, 16-bit, and 32-bit floating-point TIFF, Multi-page TIFF, and OME-TIFF files (plus separate monochrome channel stacks and qualified PNG/JPEG review images). Display contrast, LUT colors, and gamma never mutate quantitative intensity arrays.
- **Flexible Channel & Compartment Mapping:** Supports Hoechst/DAPI, CellBrite/membrane markers, labeled ADC, LysoTracker (*Acidic Compartments* by default rather than assuming every LysoTracker+ structure is a mature lysosome), and arbitrary multi-organelle panels (EEA1, Rab5, Rab7, Rab11, LAMP1, LAMP2, TOM20, MitoTracker, LC3B, Calnexin, GM130, TGN46, or user-defined markers).
- **Napari / Fiji-Inspired Interactive Microscopy Viewer:** Multichannel overlays, side-by-side channel grid, split-screen wipe, zoom/pan, live raw pixel intensity inspection, calibrated µm scale bar, Z/T sliders, click-to-inspect per-punctum classification rationale, and manual mask editing (brush, eraser, polygon, split, merge, delete, relabel, undo/redo).
- **Browser-Native Trainable AI Pixel Classifier (ilastik-inspired):** Interactive scribble labeling, multiscale feature bank (Gaussian, Gradient, DoG, LoG, Hessian eigenvalues, local variance), balanced Random Forest with OOB accuracy, live probability maps, JSON model save/reload, and **anti-circularity guardrails** (excludes organelle channels when training ADC puncta classifiers and vice versa).
- **Comprehensive Subcellular & Colocalization Quantification:**
  - Dual-track preprocessing (quantitative track decoupled from segmentation enhancement).
  - Classical nuclear + membrane-guided whole-cell watershed segmentation, dedicated multiscale LoG/DoG/Top-Hat/AI puncta detection with watershed splitting & unresolved cluster flagging.
  - Calibrated plasma membrane band, intracellular, cytoplasmic, organelle+/−, and punctate/diffuse compartments with preserved numerators/denominators (`Undefined` + warning on zero/below-LOD denominators).
  - Pixel colocalization: Pearson $r$, Spearman $\rho$, Manders Overlap Coefficient (MOC), thresholded Manders $M_1$/$M_2$, Costes automatic regression thresholding, Li's ICQ, Jaccard, Dice, cytofluorograms, and true 3D volumetric colocalization.
  - Object colocalization: centroid, overlap/IoU/Dice, and exact calibrated EDT boundary/surface distances with one-to-many deduplication.
  - Organelle abundance, intensity enrichment, occupancy-adjusted enrichment, radial distribution, and seeded spatial randomization (**cell-constrained object permutation** and **Costes PSF-block shuffling**).
- **High-Content Plate Analysis, Kinetics, Pharmacology & Reporting:**
  - 96-well and 384-well interactive plate map editor, CSV plate-map import, cell-weighted well aggregation, clickable plate heatmaps, and Harmony TXT / CSV / TSV external data-only workflow.
  - Continuous-exposure vs. pulse-chase exponential kinetics ($k$, apparent $t_{1/2}$, $T_{\max}$, AUC) and 3PL/4PL dose-response pharmacology (relative $\text{EC}_{50}$/$\text{IC}_{50}$ with 95% CIs, Hill slope, absolute threshold extrapolation flagging).
  - Local exports: **15-worksheet Excel (`.xlsx`) report**, CSV, self-contained HTML scientific report, 16-bit labeled TIFF masks, SVG/PNG Plotly figures, and IndexedDB / portable JSON project packages.
- **Optional Local Python Computational Engine (Mode B):** FastAPI workstation service strictly bound to `127.0.0.1:8765` providing real **native Cellpose**, real **headless native ilastik**, independent SciPy/scikit-image reference verification, true 3D anisotropic volumetric analysis, and same-origin static frontend serving.

---

## Quick Start

### Mode A — Browser Workstation (No Python Required)

```bash
npm ci
npm run dev      # Development server on http://127.0.0.1:5173
```

To build and verify the static offline / GitHub Pages production bundle:

```bash
npm run build
npm run preview  # Serves verified production dist/ at http://127.0.0.1:4173
```

### Mode B — Optional Local Python Engine (Native Cellpose & Native ilastik)

**Windows (PowerShell):**
```powershell
.\scripts\setup-local-engine.ps1 -WithCellpose           # Add -WithGpu for NVIDIA CUDA
.\scripts\start-local-engine.ps1
```

**Linux / macOS:**
```bash
python3 -m venv local-engine/.venv
local-engine/.venv/bin/pip install -r local-engine/requirements.txt
# Optional native Cellpose (pinned):
# local-engine/.venv/bin/pip install torch==2.5.1 cellpose==3.1.0
./scripts/start-local-engine.sh
```

Once running, open `http://127.0.0.1:8765` directly (serves the compiled static frontend on the same local origin without browser mixed-content workarounds). Native Cellpose and native ilastik are only enabled when the actual packages/executables are installed locally; they are never simulated.

---

## Verification & Benchmarks

```bash
npm run typecheck                                        # Strict TypeScript check
npm run test                                             # Vitest unit & scientific validation suite
npm run benchmark                                        # Measured pipeline & Random Forest timings
python3 tests/e2e/test_production_browser.py             # Headless Chromium E2E on static dist/
pytest -v tests/python/test_local_engine.py              # Python reference & 3D volumetric tests
```

See [ARCHITECTURE.md](./ARCHITECTURE.md), [SCIENTIFIC_METHODS.md](./SCIENTIFIC_METHODS.md), [VALIDATION.md](./VALIDATION.md), [SECURITY.md](./SECURITY.md), and [ROADMAP.md](./ROADMAP.md) for full technical documentation.
