"""
ADC Trafficking Studio — Optional Local Python Computational Engine (Mode B)

Security & Enterprise Boundaries:
- Strictly binds to 127.0.0.1 (localhost) by default.
- Restricts CORS strictly to localhost / 127.0.0.1 origins.
- Never transmits experimental data to external servers.
- Serves the compiled static browser frontend (`dist/`) from the same localhost origin
  when present so users avoid mixed-content restrictions without weakening browser security.
"""

from __future__ import annotations

import base64
import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure local-engine root is importable regardless of working directory
ENGINE_ROOT = Path(__file__).resolve().parent.parent
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from cellpose.runner import get_cellpose_status, run_native_cellpose  # noqa: E402
from ilastik.runner import get_ilastik_status, run_native_ilastik  # noqa: E402
from segmentation.classical import reference_pixel_colocalization  # noqa: E402
from volumetric_analysis_loader import analyze_volumetric_colocalization_3d  # noqa: E402

APP_VERSION = "0.1.0"

app = FastAPI(
    title="ADC Trafficking Studio — Local Computational Engine",
    version=APP_VERSION,
    description="Optional workstation-local Python backend for native Cellpose, native ilastik, and 3D volumetric microscopy analysis (Research Use Only).",
)

# Strict localhost-only CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "http://127.0.0.1:8765",
        "http://localhost:8765",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except ImportError:
        return None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": APP_VERSION, "mode": "local_python_engine"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    cp = get_cellpose_status()
    il = get_ilastik_status()
    packages = {
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "skimage": _pkg_version("skimage"),
        "tifffile": _pkg_version("tifffile"),
        "cv2": _pkg_version("cv2"),
        "torch": _pkg_version("torch"),
        "cellpose": cp["version"],
        "zarr": _pkg_version("zarr"),
        "dask": _pkg_version("dask"),
        "polars": _pkg_version("polars"),
        "duckdb": _pkg_version("duckdb"),
    }
    return {
        "version": APP_VERSION,
        "gpu_available": bool(cp["cuda_available"]),
        "device": "cuda" if cp["cuda_available"] else "cpu",
        "cellpose": cp,
        "ilastik": il,
        "packages": packages,
    }


@app.post("/api/cellpose/segment")
async def cellpose_segment(
    image_f32: UploadFile = File(...),
    nuclear_f32: UploadFile | None = File(None),
    width: int = Form(...),
    height: int = Form(...),
    model_type: str = Form("cyto3"),
    pretrained_model_path: str | None = Form(None),
    diameter: float | None = Form(None),
    flow_threshold: float = Form(0.4),
    cellprob_threshold: float = Form(0.0),
    min_size: int = Form(15),
    use_gpu: bool = Form(True),
) -> dict[str, Any]:
    cp = get_cellpose_status()
    if not cp["available"]:
        raise HTTPException(
            status_code=501,
            detail=cp["note"],
        )

    raw_bytes = await image_f32.read()
    expected = width * height * 4
    if len(raw_bytes) != expected:
        raise HTTPException(status_code=400, detail=f"Expected {expected} bytes for float32 image, got {len(raw_bytes)}")
    primary = np.frombuffer(raw_bytes, dtype=np.float32).reshape((height, width))

    nuclear = None
    if nuclear_f32 is not None:
        nuc_bytes = await nuclear_f32.read()
        if len(nuc_bytes) == expected:
            nuclear = np.frombuffer(nuc_bytes, dtype=np.float32).reshape((height, width))

    try:
        res = run_native_cellpose(
            primary_image=primary,
            nuclear_image=nuclear,
            model_type=model_type,
            pretrained_model_path=pretrained_model_path,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            use_gpu=use_gpu,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    b64_labels = base64.b64encode(np.ascontiguousarray(res.labels, dtype=np.int32).tobytes()).decode("ascii")
    return {
        "width": width,
        "height": height,
        "object_count": int(res.labels.max()),
        "cellpose_version": res.cellpose_version,
        "model_used": res.model_used,
        "device_used": res.device_used,
        "elapsed_ms": res.elapsed_ms,
        "labels_int32_b64": b64_labels,
    }


@app.post("/api/ilastik/predict")
async def ilastik_predict(
    channels_f32: list[UploadFile] = File(...),
    width: int = Form(...),
    height: int = Form(...),
    project_path: str = Form(...),
    selected_class_index: int = Form(1),
    probability_threshold: float = Form(0.5),
    watershed_separate: bool = Form(True),
    min_size: int = Form(4),
) -> dict[str, Any]:
    il = get_ilastik_status()
    if not il["available"]:
        raise HTTPException(status_code=501, detail=il["note"])

    expected = width * height * 4
    planes: list[np.ndarray] = []
    for upload in channels_f32:
        raw = await upload.read()
        if len(raw) != expected:
            raise HTTPException(status_code=400, detail=f"Channel byte size mismatch: expected {expected}, got {len(raw)}")
        planes.append(np.frombuffer(raw, dtype=np.float32).reshape((height, width)))

    try:
        res = run_native_ilastik(
            channel_planes=planes,
            project_path=project_path,
            selected_class_index=selected_class_index,
            probability_threshold=probability_threshold,
            watershed_separate=watershed_separate,
            min_size=min_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "width": width,
        "height": height,
        "ilastik_version": res.ilastik_version,
        "project_checksum": res.project_checksum,
        "elapsed_ms": res.elapsed_ms,
        "probability_f32_b64": base64.b64encode(res.probability_map.tobytes()).decode("ascii"),
        "labels_int32_b64": base64.b64encode(res.labels.tobytes()).decode("ascii"),
    }


@app.post("/api/reference/colocalization")
async def reference_coloc_endpoint(
    channel_a_f32: UploadFile = File(...),
    channel_b_f32: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
    threshold_a: float = Form(...),
    threshold_b: float = Form(...),
) -> dict[str, Any]:
    raw_a = await channel_a_f32.read()
    raw_b = await channel_b_f32.read()
    a = np.frombuffer(raw_a, dtype=np.float32).reshape((height, width))
    b = np.frombuffer(raw_b, dtype=np.float32).reshape((height, width))
    return reference_pixel_colocalization(a, b, threshold_a, threshold_b)


@app.post("/api/volumetric/analyze3d")
async def volumetric_3d_endpoint(
    adc_vol_f32: UploadFile = File(...),
    org_vol_f32: UploadFile = File(...),
    depth: int = Form(...),
    height: int = Form(...),
    width: int = Form(...),
    threshold_adc: float = Form(...),
    threshold_org: float = Form(...),
    z_spacing_um: float = Form(0.5),
    pixel_size_um: float = Form(0.325),
) -> dict[str, Any]:
    adc = np.frombuffer(await adc_vol_f32.read(), dtype=np.float32).reshape((depth, height, width))
    org = np.frombuffer(await org_vol_f32.read(), dtype=np.float32).reshape((depth, height, width))
    return analyze_volumetric_colocalization_3d(
        adc, org, threshold_adc, threshold_org, (z_spacing_um, pixel_size_um, pixel_size_um)
    )


# Optionally serve locally built static frontend (`dist/`) from same origin http://127.0.0.1:8765
DIST_DIR = ENGINE_ROOT.parent / "dist"
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("ADC_ENGINE_HOST", "127.0.0.1")
    port = int(os.environ.get("ADC_ENGINE_PORT", "8765"))
    uvicorn.run(app, host=host, port=port, log_level="info")
