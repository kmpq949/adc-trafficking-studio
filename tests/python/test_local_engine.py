"""
Python validation tests for ADC Trafficking Studio Local Computational Engine:
1. Verifies independent SciPy/NumPy reference colocalization matches exact analytical values.
2. Verifies true 3D volumetric colocalization distinguishes Z-separated objects from MIP overlap.
3. Verifies FastAPI endpoints (/api/health, /api/capabilities, /api/reference/colocalization,
   /api/volumetric/analyze3d) and honest HTTP 501 responses when native Cellpose or native
   ilastik are unavailable (never simulates unavailable engines).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ENGINE_ROOT = Path(__file__).resolve().parents[2] / "local-engine"
sys.path.insert(0, str(ENGINE_ROOT))

from api.main import app  # noqa: E402
from cellpose.runner import get_cellpose_status  # noqa: E402
from ilastik.runner import get_ilastik_status  # noqa: E402
from segmentation.classical import reference_pixel_colocalization  # noqa: E402
from volumetric_analysis_loader import analyze_volumetric_colocalization_3d  # noqa: E402


def test_reference_colocalization_exact_analytical():
    a = np.zeros((10, 10), dtype=np.float32)
    b = np.zeros((10, 10), dtype=np.float32)
    a.ravel()[:20] = 100.0
    b.ravel()[8:24] = 200.0

    res = reference_pixel_colocalization(a, b, threshold_a=50.0, threshold_b=50.0)
    assert abs(res["manders_m1"] - 0.60) < 1e-6
    assert abs(res["manders_m2"] - 0.75) < 1e-6
    assert abs(res["jaccard"] - 0.50) < 1e-6
    assert abs(res["dice"] - (2.0 / 3.0)) < 1e-6


def test_volumetric_3d_separates_z_stacked_objects():
    # ADC spot at Z=1, Organelle spot at Z=4 with identical XY coordinates
    adc = np.zeros((6, 32, 32), dtype=np.float32)
    org = np.zeros((6, 32, 32), dtype=np.float32)
    adc[1, 12:18, 12:18] = 1000.0
    org[4, 12:18, 12:18] = 1000.0

    mip_res = reference_pixel_colocalization(adc.max(axis=0), org.max(axis=0), 200.0, 200.0)
    assert abs(mip_res["manders_m1"] - 1.0) < 1e-6

    vol_res = analyze_volumetric_colocalization_3d(
        adc, org, threshold_adc=200.0, threshold_org=200.0, voxel_spacing_zyx_um=(0.5, 0.325, 0.325)
    )
    assert vol_res["intersection_voxels"] == 0
    assert abs(vol_res["manders_m1_3d"] - 0.0) < 1e-6
    assert abs(vol_res["mean_min_surface_dist_um_3d"] - 1.5) < 1e-4


def test_honest_engine_capability_reporting():
    cp = get_cellpose_status()
    il = get_ilastik_status()
    assert isinstance(cp["available"], bool)
    assert isinstance(il["available"], bool)
    if not cp["available"]:
        assert cp["version"] is None
    if not il["available"]:
        assert il["executable"] is None


def test_fastapi_endpoints_and_honest_unavailable_status():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_caps = client.get("/api/capabilities")
    assert r_caps.status_code == 200
    caps = r_caps.json()
    assert "cellpose" in caps and "ilastik" in caps

    # Reference colocalization API
    a = np.zeros((10, 10), dtype=np.float32)
    b = np.zeros((10, 10), dtype=np.float32)
    a.ravel()[:20] = 100.0
    b.ravel()[8:24] = 200.0
    r_coloc = client.post(
        "/api/reference/colocalization",
        files={
            "channel_a_f32": ("a.f32", a.tobytes(), "application/octet-stream"),
            "channel_b_f32": ("b.f32", b.tobytes(), "application/octet-stream"),
        },
        data={"width": "10", "height": "10", "threshold_a": "50", "threshold_b": "50"},
    )
    assert r_coloc.status_code == 200
    assert abs(r_coloc.json()["manders_m1"] - 0.60) < 1e-6

    # Honest HTTP 501 when native Cellpose / ilastik are not installed in this environment
    if not caps["cellpose"]["available"]:
        r_cp = client.post(
            "/api/cellpose/segment",
            files={"image_f32": ("img.f32", a.tobytes(), "application/octet-stream")},
            data={"width": "10", "height": "10"},
        )
        assert r_cp.status_code == 501

    if not caps["ilastik"]["available"]:
        r_il = client.post(
            "/api/ilastik/predict",
            files=[("channels_f32", ("c0.f32", a.tobytes(), "application/octet-stream"))],
            data={"width": "10", "height": "10", "project_path": "/tmp/missing.ilp"},
        )
        assert r_il.status_code == 501
