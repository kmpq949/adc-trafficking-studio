"""
True 3D Volumetric Analysis Module (Phase 6 foundation).
Performs anisotropic 3D Euclidean distance transform, 3D connected-component labeling,
volumetric Manders/Pearson colocalization, and 3D organelle surface distance calculations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage, stats


def analyze_volumetric_colocalization_3d(
    adc_volume: np.ndarray,
    organelle_volume: np.ndarray,
    threshold_adc: float,
    threshold_org: float,
    voxel_spacing_zyx_um: tuple[float, float, float] = (0.5, 0.325, 0.325),
    cell_mask_3d: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute true 3D volumetric colocalization and calibrated 3D surface distances."""
    a = np.asarray(adc_volume, dtype=np.float64)
    b = np.asarray(organelle_volume, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected matching 3D volumes (Z, Y, X); got {a.shape} and {b.shape}")

    if cell_mask_3d is not None:
        roi = np.asarray(cell_mask_3d) > 0
        a_roi = a[roi]
        b_roi = b[roi]
    else:
        roi = np.ones_like(a, dtype=bool)
        a_roi = a.ravel()
        b_roi = b.ravel()

    pearson_r = (
        float(stats.pearsonr(a_roi, b_roi).statistic)
        if (a_roi.size >= 2 and np.std(a_roi) > 1e-12 and np.std(b_roi) > 1e-12)
        else None
    )

    pos_a = (a > threshold_adc) & roi
    pos_b = (b > threshold_org) & roi
    both = pos_a & pos_b
    either = pos_a | pos_b

    m1_den = float(np.sum(a[pos_a]))
    m2_den = float(np.sum(b[pos_b]))
    m1 = float(np.sum(a[both]) / m1_den) if m1_den > 0 else None
    m2 = float(np.sum(b[both]) / m2_den) if m2_den > 0 else None

    voxel_vol_um3 = float(voxel_spacing_zyx_um[0] * voxel_spacing_zyx_um[1] * voxel_spacing_zyx_um[2])
    inter_vox = int(np.sum(both))
    union_vox = int(np.sum(either))

    # 3D connected components and anisotropic 3D surface-to-surface distance via SciPy EDT
    adc_labels, n_adc = ndimage.label(pos_a)
    org_labels, n_org = ndimage.label(pos_b)

    mean_surface_dist_um: float | None = None
    if n_adc > 0 and n_org > 0:
        dist_to_org_um = ndimage.distance_transform_edt(~pos_b, sampling=voxel_spacing_zyx_um)
        min_dists = ndimage.minimum(dist_to_org_um, labels=adc_labels, index=np.arange(1, n_adc + 1))
        mean_surface_dist_um = float(np.mean(min_dists))

    # Occupancy-adjusted 3D volumetric enrichment within ROI
    org_vol_frac = float(np.sum(pos_b) / max(1, int(np.sum(roi))))
    adc_in_org_frac = float(np.sum(a[pos_b]) / max(1e-12, float(np.sum(a[roi])))) if np.sum(a[roi]) > 0 else None
    occ_enrichment_3d = (
        float(adc_in_org_frac / org_vol_frac)
        if (adc_in_org_frac is not None and org_vol_frac > 0)
        else None
    )

    return {
        "shape_zyx": list(a.shape),
        "voxel_spacing_zyx_um": list(voxel_spacing_zyx_um),
        "pearson_r_3d": pearson_r,
        "manders_m1_3d": m1,
        "manders_m2_3d": m2,
        "intersection_voxels": inter_vox,
        "intersection_volume_um3": inter_vox * voxel_vol_um3,
        "union_voxels": union_vox,
        "union_volume_um3": union_vox * voxel_vol_um3,
        "jaccard_3d": (inter_vox / union_vox) if union_vox > 0 else None,
        "dice_3d": (2 * inter_vox / (int(np.sum(pos_a)) + int(np.sum(pos_b))))
        if (int(np.sum(pos_a)) + int(np.sum(pos_b))) > 0
        else None,
        "adc_objects_3d": int(n_adc),
        "organelle_objects_3d": int(n_org),
        "mean_min_surface_dist_um_3d": mean_surface_dist_um,
        "organelle_volume_fraction_3d": org_vol_frac,
        "occupancy_enrichment_3d": occ_enrichment_3d,
    }
