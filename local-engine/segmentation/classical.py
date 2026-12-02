"""
Independent Python (NumPy / SciPy / scikit-image) reference colocalization and classical
segmentation routines for cross-validating the browser TypeScript implementation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def reference_pixel_colocalization(
    plane_a: np.ndarray,
    plane_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    roi_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute reference Pearson r, Spearman rho, MOC, Manders M1/M2, Li ICQ, Jaccard, Dice."""
    a = np.asarray(plane_a, dtype=np.float64)
    b = np.asarray(plane_b, dtype=np.float64)
    if roi_mask is not None:
        m = np.asarray(roi_mask) > 0
        a = a[m]
        b = b[m]
    else:
        a = a.ravel()
        b = b.ravel()

    n = a.size
    if n < 2:
        return {"pearson_r": None, "spearman_rho": None, "manders_m1": None, "manders_m2": None}

    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        pearson_r = None
        spearman_rho = None
    else:
        pearson_r = float(stats.pearsonr(a, b).statistic)
        spearman_rho = float(stats.spearmanr(a, b).statistic)

    denom_moc = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    moc = float(np.sum(a * b) / denom_moc) if denom_moc > 1e-12 else None

    pos_a = a > threshold_a
    pos_b = b > threshold_b
    both = pos_a & pos_b
    either = pos_a | pos_b

    m1_den = float(np.sum(a[pos_a]))
    m2_den = float(np.sum(b[pos_b]))
    m1 = float(np.sum(a[both]) / m1_den) if m1_den > 0 else None
    m2 = float(np.sum(b[both]) / m2_den) if m2_den > 0 else None

    li_icq = float(np.mean(((a - np.mean(a)) * (b - np.mean(b))) > 0) - 0.5)
    inter = int(np.sum(both))
    union = int(np.sum(either))
    n_a = int(np.sum(pos_a))
    n_b = int(np.sum(pos_b))

    return {
        "roi_pixel_count": n,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "manders_overlap_coeff": moc,
        "manders_m1": m1,
        "manders_m2": m2,
        "li_icq": li_icq,
        "jaccard": (inter / union) if union > 0 else None,
        "dice": (2 * inter / (n_a + n_b)) if (n_a + n_b) > 0 else None,
        "intersection_px": inter,
        "union_px": union,
    }
