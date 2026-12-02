# Changelog — ADC Trafficking Studio

## [0.1.0] — Colocalization Foundation (2026-12-01)

### Added
- **Mode A Standalone Browser Application (React 18 + TypeScript + Vite + Tailwind + Plotly.js + ONNX Runtime Web):**
  - Native 8/12/16/32-bit TIFF, Multi-page TIFF, OME-TIFF, separate monochrome channel stack, PNG/JPEG (qualified), and Harmony TXT / CSV / TSV importers with configurable filename parser & Operetta `Index.idx.xml` support.
  - Napari/Fiji-inspired interactive multichannel microscopy viewer with independent display-only LUT/contrast/gamma, zoom/pan, live native pixel inspector, calibrated µm scale bar, Z/T sliders, composite / side-by-side / split-wipe views, synchronized overlays, click-to-inspect object rationale, and manual mask editing (brush, eraser, polygon, split, merge, delete, relabel, undo/redo).
  - Dual-track preprocessing (quantitative track separated from segmentation enhancement track).
  - Classical nuclear segmentation (Otsu/Adaptive/Manual + exact EDT + seeded watershed) and membrane-guided whole-cell segmentation.
  - Browser-native ilastik-inspired **Trainable Random Forest Pixel Classifier** with multiscale features (Gaussian, Gradient, DoG, LoG, Hessian eigenvalues, local variance), anti-circularity channel exclusion guardrails, interactive scribble labeling, live probability maps, OOB accuracy, and portable JSON save/reload.
  - Dedicated puncta detection engine (multiscale LoG, DoG, White Top-Hat, Adaptive, AI probability map) with watershed separation and unresolved cluster flagging.
  - Per-cell calibrated compartment masks (whole cell, nucleus, plasma membrane band, intracellular, cytoplasm, organelle+/−, punctate/diffuse) and comprehensive intensity/ratio quantification preserving numerators/denominators and returning `Undefined` with explicit warnings on zero/below-LOD denominators.
  - Full 2D & 3D pixel colocalization (Pearson r, Spearman ρ, MOC, thresholded Manders M1/M2, Costes automatic regression, Li's ICQ, Jaccard, Dice) and object-based colocalization (centroid, overlap/IoU/Dice, exact EDT boundary/surface distance) with per-punctum explanations.
  - Organelle abundance, intensity enrichment, occupancy-adjusted enrichment, multi-organelle matrix, spatial radial distribution, and dual seeded spatial randomization tests (cell-constrained object permutation & Costes PSF-block shuffling).
  - 96-well & 384-well interactive plate map editor, cell-weighted well aggregation, clickable plate heatmaps, continuous-exposure vs pulse-chase trafficking kinetics, 3PL/4PL pharmacology with 95% CIs & extrapolation labeling, Plotly scientific figure studio, 15-worksheet Excel (`.xlsx`), CSV, self-contained HTML report, 16-bit TIFF mask export, and IndexedDB + portable JSON project persistence.
- **Mode B Optional Local Python Computational Engine (`local-engine/`):**
  - Strictly localhost-bound (`127.0.0.1:8765`) FastAPI companion service with real native Cellpose wrapper, real headless native ilastik CLI wrapper (with `.ilp` SHA-256 checksum & version capture), independent Python reference colocalization, true 3D anisotropic volumetric analysis, same-origin static frontend serving, and Windows/Linux setup & launch scripts.
- **Validation & Examples:**
  - Deterministic 16-bit synthetic OME-TIFF phantoms, 96-well plate CSV, Harmony TXT sample, Vitest scientific validation suite, Python reference pytest suite, measured benchmark runner, and headless Chromium E2E test against the static production build.
