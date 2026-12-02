# Validation & Benchmark Report — ADC Trafficking Studio v0.1.0

**Designation:** Research Use Only
**Scope Note:** All quantitative verification below was executed against exact analytical reference expressions, synthetic multichannel ground-truth phantoms, independent Python SciPy/scikit-image implementations, and the compiled static production build. **Synthetic validation alone does not constitute biological or clinical validation**; experimental validation against manually reviewed wet-lab microscopy controls (unstained, single-channel, 4°C surface-bound, 37°C internalized, nonbinding isotype controls) is required prior to biological decision-making.

---

## 1. Automated Verification Summary

| Suite | Command | Result |
|---|---|---|
| TypeScript Strict Typecheck | `npm run typecheck` | **PASS** (0 errors) |
| Production Dependency Security Audit | `npm audit --omit=dev` | **PASS** (0 vulnerabilities) |
| TypeScript Scientific Validation Suite | `npm run test` (`validation/scientificValidation.test.ts`) | **PASS** (11 / 11 tests passed in 3.44 s) |
| Python Local Engine & Reference Cross-Check | `pytest -v tests/python/test_local_engine.py` | **PASS** (4 / 4 tests passed) |
| Static Production Build | `npm run build` | **PASS** (`dist/` compiled cleanly in 35.33 s) |
| Headless Chromium E2E (Production `dist/`) | `python3 tests/e2e/test_production_browser.py` | **PASS** (0 console/page errors; 12 core views + IndexedDB persistence verified) |

---

## 2. Scientific Calculation & Ground-Truth Verification

1. **Native Bit-Depth TIFF & OME-TIFF Integrity:**
   - 16-bit unsigned multi-page OME-TIFF roundtrip preserved every pixel value bit-for-bit without 8-bit conversion (`Uint16Array` retained), extracted `PhysicalSizeX = 0.325 µm`, channel names, and parsed Operetta (`r04c11f03p02-ch2sk1fk1fl1.tiff` → Well `D11`, Field `3`, Z `1`, Channel `2`) and ImageXpress (`PlateA_C07_s2_w4_LysoTracker.tif` → Well `C07`, Site `2`, Wavelength `4`) metadata accurately.
2. **Exact Analytical Colocalization Reference:**
   - Perfect linear colocalization ($B = 2A$): `Pearson r = 1.000000`, `Spearman ρ = 1.000000`, `MOC = 1.000000`, `Manders M1 = 1.000000`, `Manders M2 = 1.000000`, `Li ICQ = +0.500000`, `Jaccard = 1.000000`, `Dice = 1.000000`.
   - Completely disjoint signals: `Manders M1 = 0`, `Manders M2 = 0`, `Jaccard = 0`, `Pearson r < 0`.
   - Exact partial overlap phantom (20 px in A, 16 px in B, 12 px overlap): `M1 = 0.600000`, `M2 = 0.750000`, `Jaccard = 0.500000`, `Dice = 0.666667`, matching independent Python SciPy/NumPy reference to `< 1e-6`.
   - Constant channels & zero denominators: `pearsonR = null` with explicit warning; `safeRatio(42, 0)` returns `value = null` preserving numerator/denominator and warning (never coerced to `0`).
3. **3D Z-Stack Projection-Trap Verification:**
   - Synthetic 6-plane 3D stack with ADC puncta at `Z=1` and acidic compartments at `Z=4` (identical XY): 2D MIP produced `M1 > 0.45` (projection-induced false colocalization), whereas true 3D volumetric colocalization produced `M1 < 0.05` (and `0.0000` with exact `1.5000 µm` Z surface separation in `local-engine/volumetric-analysis/volume3d.py`).
4. **Classical Segmentation & Trafficking Phenotype Separation:**
   - Against ground-truth 5-cell 4-channel 16-bit synthetic phantom: Nuclear F1/Dice `> 0.88`, Whole-Cell F1/Dice `> 0.85`, exact cell count (`5 / 5`).
   - Apparent internalization fraction separated 37°C internalized ADC (`> 0.75`) from 4°C membrane-bound control (`< 0.55`, delta `> 0.25`).
   - Occupancy-adjusted enrichment `> 1.5×`, and cell-constrained object permutation test confirmed `observed > nullMean` with `empirical p < 0.05`.
5. **Browser-Native Trainable Random Forest Pixel Classifier:**
   - Verified anti-circularity guardrail excludes organelle channels (`ch_3`) from ADC puncta classifier and excludes ADC channel (`ch_2`) from organelle classifier.
   - Trained on synthetic Image A (`seed = 11`) and evaluated on **independent held-out Image B (`seed = 99`)**: true-positive recall `> 85%`, background specificity `> 95%`, OOB accuracy `> 90%`, and bit-identical predictions after JSON export/reload.
6. **Kinetics & 4PL Pharmacology Recovery:**
   - Exponential internalization fit recovered true $k = 0.030\text{ min}^{-1}$ and $t_{1/2} = 23.1\text{ min}$ within `< 2%` ($R^2 > 0.999$).
   - 4PL dose-response fit recovered true $\text{EC}_{50} = 12.5\text{ nM}$ and Hill slope $1.40$ within `< 2%` ($R^2 > 0.999$) and flagged absolute threshold potency outside the measured concentration range as `EXTRAPOLATED`.
7. **Native Cellpose & Native ilastik Honesty Verification:**
   - Verified `local-engine/api/main.py` reports `cellpose.available = false` and `ilastik.available = false` in environments lacking those packages, and returns explicit `HTTP 501` rather than simulating outputs.

---

## 3. Measured Processing Benchmarks

Measured via `npm run benchmark` on Linux x64, Node.js `v22.23.5` (V8 engine, single-threaded JS execution):

| Image Dimensions (4ch 16-bit) | Full End-to-End Pipeline (Preproc + Seg + Puncta + Compartments + Costes Pixel & Object Coloc + 50 Spatial Permutations + QC) | Browser-Native Random Forest (16 trees, depth 8, 22 multiscale features) |
|---|---|---|
| **256 × 256** | **1,316.0 ms** (`5` cells, `41` ADC puncta) | Features: `298 ms` • Train: `232 ms` • Inference: `55 ms` (OOB `100.0%`) |
| **512 × 512** | **2,584.9 ms** (`5` cells, `43` ADC puncta) | Features: `989 ms` • Train: `152 ms` • Inference: `231 ms` (OOB `100.0%`) |
| **1024 × 1024** | **5,111.8 ms** (`43` ADC puncta; note scaled phantom exceeded 3,500 µm² cell max-area filter) | Skipped in automated interactive benchmark (recommended to use local engine or tiled batch for very large stacks) |
