# Scientific Methods & Mathematical Definitions — ADC Trafficking Studio

**Version:** 0.1.0 | **Designation:** Research Use Only

> **Scientific Interpretation Boundary:** Fluorescence colocalization, compartment masking, and enrichment metrics quantify spatial co-occurrence and intensity partitioning within the optical resolution limits of the imaging system. They do **not** constitute proof of direct molecular interaction, luminal organelle entry, intact ADC delivery, or cytotoxic payload release.

---

## 1. Image Representation & Intensity Integrity

- Every quantitative fluorescence plane is stored in native bit depth (`Uint8Array`, `Uint16Array`, or `Float32Array`). Display contrast (min/max, LUT color, gamma) is applied exclusively to an isolated RGBA display buffer and never alters quantitative arrays.
- Every analysis explicitly records its dimensionality representation:
  - `single_slice`: Single optical section ($z = z_0$).
  - `mip`: Maximum-intensity projection ($\max_z I(t, c, z, y, x)$) — triggers a scientific caveat regarding projection-induced false colocalization.
  - `mean_ip`: Mean-intensity projection ($\frac{1}{Z}\sum_z I(t, c, z, y, x)$).
  - `full_3d`: Volumetric 3D voxel stack ($T, C, Z, Y, X$).
- Segmentation preprocessing (e.g., Gaussian/DoG/LoG enhancement) is strictly decoupled from quantitative intensity preprocessing (raw or explicit dark-current, flat-field, and background correction).

---

## 2. Compartment Mask Definitions (Per Cell $k$)

Given whole-cell label mask $C_k$, nuclear mask $N_k \subseteq C_k$, and calibrated pixel size $\Delta x$ (µm/px):

1. **Plasma Membrane Band ($M_k$):**
   Let $d_{\text{in}}(p)$ be the exact Euclidean distance from pixel $p \in C_k$ to the exterior ($C_k^c$) in micrometers, and $d_{\text{out}}(p)$ the distance from exterior pixel $p \notin C_k$ to $C_k$:
   $$M_k = \{ p \in C_k \setminus N_k : d_{\text{in}}(p) \le w_{\text{in}} \} \cup \{ p \notin \bigcup_j C_j : d_{\text{out}}(p) \le w_{\text{out}} \text{ and nearest cell is } k \}$$
   Default inner band $w_{\text{in}} = 0.75\,\mu\text{m}$ (configurable; recommended $0.5\text{--}1.0\,\mu\text{m}$ as an initial starting point, adjusted for objective NA and cell geometry), $w_{\text{out}} = 0\,\mu\text{m}$ by default.
   *Caveat:* Optical diffraction and membrane-dye internalization limit the certainty with which $M_k$ separates surface-bound from immediately sub-cortical internalized ADC.
2. **Intracellular Region ($I_k$):** $I_k = C_k \setminus M_k$ (mutually exclusive with $M_k$ inside $C_k$).
3. **Cytoplasm ($Y_k$):** $Y_k = I_k \setminus N_k$ (with optional nuclear exclusion dilation).
4. **Organelle-Positive & Organelle-Negative Cytoplasm:** For each organelle marker $m$ with mask $O_m$, $Y_{k,m}^+ = Y_k \cap O_m$ and $Y_{k,m}^- = Y_k \setminus O_m$. When multiple organelle channels are analyzed simultaneously, $O_{m_1}$ and $O_{m_2}$ may overlap; their individual delivery fractions are reported independently and are **not** artificially normalized to sum to 100%.
5. **ADC Punctate vs. Diffuse Intracellular:** $P_k = I_k \cap P_{\text{ADC}}$ and $D_k = I_k \setminus P_k$.

---

## 3. Intensity Quantification & Ratio Integrity

For each compartment $R$ and background-corrected quantitative intensity $I(p) = \max(0, I_{\text{raw}}(p) - B)$ (with raw values also preserved):

- **Integrated intensity:** $S(R) = \sum_{p \in R} I(p)$
- **Mean intensity:** $\bar{I}(R) = \frac{1}{|R|} \sum_{p \in R} I(p)$
- **Apparent Internalization Fraction:** $\text{AIF}_k = \frac{S(I_k)}{S(C_k)}$
- **Organelle Delivery Fraction:** $\text{ODF}_{k,m} = \frac{S(Y_{k,m}^+)}{S(C_k)}$
- **Intracellular Trafficking Efficiency:** $\text{ITE}_{k,m} = \frac{S(Y_{k,m}^+)}{S(I_k)}$

**Denominator Integrity Rule:** Every ratio preserves `{ value, numerator, denominator, warning }`. Whenever `denominator <= detectionLimit` (default `0` or user-configured minimum signal threshold), `value` is returned as `null` (`undefined` in UI/exports) with an explicit QC warning—never silently replaced with `0`.

---

## 4. Pixel-Based Colocalization (Channel $A$ = ADC, Channel $B$ = Organelle within ROI $\Omega$)

1. **Pearson Correlation Coefficient ($r$):**
   $$r = \frac{\sum_{i \in \Omega} (A_i - \bar{A})(B_i - \bar{B})}{\sqrt{\sum_{i \in \Omega} (A_i - \bar{A})^2 \sum_{i \in \Omega} (B_i - \bar{B})^2}}$$
   Returns `null` with warning when $\text{Var}(A) = 0$ or $\text{Var}(B) = 0$.
2. **Spearman Rank Correlation ($\rho$):** Pearson correlation computed on mid-rank transformed values $\text{rank}(A_i), \text{rank}(B_i)$ over $\Omega$.
3. **Manders Overlap Coefficient (MOC):**
   $$\text{MOC} = \frac{\sum_{i \in \Omega} A_i B_i}{\sqrt{\sum_{i \in \Omega} A_i^2 \sum_{i \in \Omega} B_i^2}}$$
   Reported strictly separate from thresholded Manders M1/M2.
4. **Thresholded Manders Coefficients ($M_1, M_2$):**
   Given channel thresholds $T_A, T_B$ (Manual, Otsu, Background $\mu + k\sigma$, Negative-Control, Costes automatic, or AI probability mask):
   $$M_1 = \frac{\sum_{i \in \Omega : A_i > T_A \land B_i > T_B} A_i}{\sum_{i \in \Omega : A_i > T_A} A_i}, \qquad M_2 = \frac{\sum_{i \in \Omega : B_i > T_B \land A_i > T_A} B_i}{\sum_{i \in \Omega : B_i > T_B} B_i}$$
   Both thresholds, eligible pixel counts, numerators, and denominators are recorded explicitly.
5. **Costes Automatic Thresholding:**
   Fits orthogonal/total least-squares line $B = a A + b$ ($a > 0$) across $\Omega$, then steps $T_A$ downward from $\max(A)$ with $T_B = a T_A + b$ until the Pearson correlation of pixels satisfying $(A_i < T_A \lor B_i < T_B)$ reaches $r \le 0$.
6. **Li's Intensity Correlation Quotient (ICQ):**
   $$\text{ICQ} = \frac{|\{ i \in \Omega : (A_i - \bar{A})(B_i - \bar{B}) > 0 \}|}{|\Omega|} - 0.5 \in [-0.5, +0.5]$$
7. **Binary Mask Metrics:** For masks $M_A, M_B \subseteq \Omega$:
   $$\text{Jaccard (IoU)} = \frac{|M_A \cap M_B|}{|M_A \cup M_B|}, \qquad \text{Dice} = \frac{2|M_A \cap M_B|}{|M_A| + |M_B|}, \qquad \text{Overlap Coeff.} = \frac{|M_A \cap M_B|}{\min(|M_A|, |M_B|)}$$

---

## 5. Object-Based Colocalization & Organelle Enrichment

For every detected ADC punctum $p$ and organelle object $q$ within cell $k$:

- **Centroid strategy:** `true` iff centroid $(x_p, y_p)$ lies inside mask $q$.
- **Overlap strategy:** computes intersection area/volume $|p \cap q|$, punctum overlap fraction $|p \cap q|/|p|$, organelle overlap fraction $|p \cap q|/|q|$, IoU, and Dice; associated if punctum overlap fraction $\ge \tau_{\text{overlap}}$ (configurable, default `0.15`).
- **Distance strategy:** computes calibrated centroid-to-centroid distance, centroid-to-organelle surface distance, and minimum boundary-to-boundary distance via exact EDT (µm). Proximity is reported independently and never equated with direct colocalization.
- **One-to-many / many-to-one accounting:** Unique associated puncta and unique ADC-positive organelles are counted via deduplicated ID sets to prevent double counting.

### Organelle Abundance & Enrichment (Consistent Region $Y_k$)

- **Intensity Enrichment:**
  $$E_{\text{int}} = \frac{\bar{I}_{\text{ADC}}(Y_{k,m}^+)}{\bar{I}_{\text{ADC}}(Y_{k,m}^-)}$$
- **Occupancy-Adjusted Enrichment:**
  $$E_{\text{occ}} = \frac{S_{\text{ADC}}(Y_{k,m}^+) / S_{\text{ADC}}(Y_k)}{|Y_{k,m}^+| / |Y_k|}$$
  (using voxel volumes for true 3D stacks). Enrichment > 1 indicates higher-than-uniform ADC intensity density inside the organelle mask, not direct proof of active transport.

---

## 6. Spatial Distribution & Null-Model Randomization

- **Normalized Radial Position** for object centroid $p \in I_k$:
  $$\rho(p) = \frac{d_{\text{nuc}}(p)}{d_{\text{nuc}}(p) + d_{\text{mem}}(p)} \in [0, 1]$$
  where $\rho \to 0$ is perinuclear (inner tertile $[0, 1/3)$) and $\rho \to 1$ is peripheral (outer tertile $(2/3, 1]$).
- **Spatial Randomization Tests (Seeded PRNG):**
  1. **Cell-Constrained Object Permutation:** Randomly repositions each ADC punctum's exact pixel footprint uniformly within its parent cell's intracellular mask $I_k$, preserving cell geometry, puncta sizes, and puncta counts across $N_{\text{iter}}$ permutations.
  2. **Costes PSF-Block Shuffling:** Partitions the ROI into blocks of width $\approx \text{PSF FWHM}$ (default 3–5 px) and permutes channel $A$ blocks to preserve local spatial autocorrelation.
  - Reports observed statistic, null mean $\mu_0$, null SD $\sigma_0$, $z = (\text{obs} - \mu_0)/\sigma_0$, one-sided empirical $p = \frac{1 + \sum \mathbb{I}(\text{null}_j \ge \text{obs})}{N_{\text{iter}} + 1}$, seed, and iteration count.

---

## 7. Anti-Circularity Guardrail in Trainable Pixel Classification

By default, the browser-native Random Forest pixel classifier **excludes** the ADC channel when extracting features for organelle segmentation, and **excludes** organelle channels when extracting features for ADC puncta segmentation. Overriding this safeguard requires explicit user action and records an audit warning.

---

## 8. Trafficking Kinetics & Pharmacology

- **Continuous-Exposure vs. Pulse-Chase:** Maintained as distinct experiment types.
- **Internalization Kinetics:** Single-exponential saturation model $y(t) = y_0 + (y_{\max} - y_0)(1 - e^{-k t})$ fitted via damped Levenberg-Marquardt nonlinear least squares; apparent $t_{1/2} = \ln(2)/k$. Pulse-chase signal loss is modeled separately with $y(t) = y_{\infty} + (y_0 - y_{\infty}) e^{-k_{\text{loss}} t}$ with explicit caveat that fluorescence loss does not prove ADC degradation (e.g., pH quenching, photobleaching, recycling/exocytosis).
- **Dose-Response (3PL / 4PL):**
  $$y(c) = \text{Bottom} + \frac{\text{Top} - \text{Bottom}}{1 + 10^{(\log_{10}\text{EC}_{50} - \log_{10} c)\cdot h}}$$
  (3PL constrains $h = \pm 1$). Fitted via multi-start damped Levenberg-Marquardt with approximate 95% confidence intervals from $(J^T J)^{-1} s^2$. Absolute potency thresholds outside $[c_{\min}, c_{\max}]$ are explicitly flagged as extrapolated.
