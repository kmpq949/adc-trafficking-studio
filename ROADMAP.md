# Development Roadmap — ADC Trafficking Studio

- **Phase 1 — Working Browser Foundation** *(Target: v0.1.0)*
  - Interactive 3-panel microscopy workspace, native 8/12/16/32-bit TIFF/OME-TIFF/PNG/JPEG importer, multichannel WebGL/Canvas viewer, classical nuclear & membrane-guided cell segmentation, classical LoG/DoG/Top-Hat puncta detection, manual mask editing (brush, eraser, polygon, split, merge, delete, relabel, undo/redo), per-cell compartment masks, core ADC intensities/ratios, Pearson, Spearman, MOC, thresholded Manders M1/M2, Costes, Li ICQ, object overlap/distance, CSV/Excel/HTML export, synthetic ground-truth datasets.
- **Phase 2 — AI-Assisted Segmentation** *(Target: v0.1.0)*
  - Browser-native ilastik-inspired Random Forest pixel classifier with multiscale features, anti-circularity channel guardrails, interactive scribble labeling, live probability maps, model save/reload, AI-assisted puncta segmentation, ONNX Runtime Web provider interface (WebGPU/WASM), real FastAPI companion integration for native Cellpose and native ilastik.
- **Phase 3 — Comprehensive Quantitative Analysis** *(Target: v0.1.0)*
  - Complete compartment quantification, organelle abundance/occupancy/intensity enrichment, calibrated spatial radial & nearest-neighbor analysis, seeded cell-constrained object permutation & Costes PSF-block randomization, multi-organelle colocalization matrix & trafficking fingerprint.
- **Phase 4 — High-Content Screening** *(Target: v0.1.0)*
  - 96-well & 384-well interactive plate map editor, CSV plate-map import, cell-weighted well-level summaries, clickable plate heatmaps, biological replicate-aware group comparisons, Harmony TXT / external tabular data-only import workflow.
- **Phase 5 — Pharmacology, Kinetics & Reporting** *(Target: v0.1.0)*
  - Continuous-exposure vs pulse-chase kinetics (exponential fit, $t_{1/2}$, $T_{\max}$, AUC), 3PL/4PL dose-response modeling with EC50/IC50, extrapolation warnings & 95% CIs, Plotly scientific figure studio, 15-sheet Excel report, self-contained HTML report, IndexedDB + JSON project persistence.
- **Phase 6 — Advanced Volumetric Analysis** *(In v0.1.0 foundation + expanded in v0.2.0)*
  - Browser 3D stack viewer (Z-slider, MIP/MeanIP/Single-Slice/Full-3D mode selection, 3D connected components & 3D colocalization in TypeScript + Python `local-engine/volumetric-analysis/volume3d.py` with 3D EDT surface distances); GPU-accelerated large-volume chunked Dask/Zarr streaming planned for v0.2.0.
- **Phase 7 — Validation & Enterprise Release** *(v0.1.0 initial validation complete; wet-lab experimental validation ongoing)*
  - Synthetic ground-truth & analytical reference test suite, independent Python SciPy/scikit-image cross-validation, automated browser E2E verification against static production build, measured benchmark suite, GitHub Actions CI, and Windows/Linux local-engine launch scripts.
