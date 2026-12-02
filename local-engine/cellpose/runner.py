"""
Native Cellpose integration for ADC Trafficking Studio local computational engine.

Never simulates Cellpose when the `cellpose` package is absent.
Explicitly reports installed version and parameter compatibility (v3 vs v4/Cellpose-SAM).
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def get_cellpose_status() -> dict[str, Any]:
    """Inspect whether actual `cellpose` and `torch` GPU acceleration are installed."""
    torch_version = None
    cuda_available = False
    try:
        import torch  # type: ignore

        torch_version = getattr(torch, "__version__", None)
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass

    try:
        cp = importlib.import_module("cellpose")
        version = getattr(cp, "__version__", "unknown")
        major = int(str(version).split(".")[0]) if str(version)[0].isdigit() else 0
        return {
            "available": True,
            "version": version,
            "major_version": major,
            "torch_version": torch_version,
            "cuda_available": cuda_available,
            "supported_models": (
                ["cpsam", "cyto3", "nuclei"] if major >= 4 else ["cyto3", "cyto2", "nuclei", "cyto"]
            ),
            "note": (
                "Cellpose v4+ detected (Cellpose-SAM API)"
                if major >= 4
                else "Cellpose v3 API detected"
            ),
        }
    except ImportError:
        return {
            "available": False,
            "version": None,
            "major_version": None,
            "torch_version": torch_version,
            "cuda_available": cuda_available,
            "supported_models": [],
            "note": "Native Cellpose is not installed. Run scripts/setup-local-engine.ps1 or `pip install cellpose==3.1.0`.",
        }


@dataclass
class CellposeResult:
    labels: np.ndarray
    cellpose_version: str
    model_used: str
    device_used: str
    elapsed_ms: float


def run_native_cellpose(
    primary_image: np.ndarray,
    nuclear_image: np.ndarray | None = None,
    model_type: str = "cyto3",
    pretrained_model_path: str | None = None,
    diameter: float | None = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    min_size: int = 15,
    use_gpu: bool = True,
) -> CellposeResult:
    """Execute actual native Cellpose segmentation on a 2D (or 2-channel) image."""
    status = get_cellpose_status()
    if not status["available"]:
        raise RuntimeError(
            "Native Cellpose package is not installed in this Python environment. "
            "Install pinned Cellpose (e.g. `pip install cellpose==3.1.0`) to enable native Cellpose segmentation."
        )

    from cellpose import models  # type: ignore

    t0 = time.perf_counter()
    gpu_flag = bool(use_gpu and status["cuda_available"])
    device_used = "cuda" if gpu_flag else "cpu"
    major = status["major_version"] or 3

    # Construct 2-channel stack [cyto/membrane, nucleus] if nuclear channel provided
    if nuclear_image is not None and nuclear_image.shape == primary_image.shape:
        img = np.stack([primary_image.astype(np.float32), nuclear_image.astype(np.float32)], axis=-1)
        channels = [1, 2]
    else:
        img = primary_image.astype(np.float32)
        channels = [0, 0]

    model_label = pretrained_model_path or model_type
    if major >= 4:
        # Cellpose v4 / Cellpose-SAM API
        model = models.CellposeModel(gpu=gpu_flag, pretrained_model=pretrained_model_path or model_type)
        masks, _flows, _styles = model.eval(
            img,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
        )
    else:
        # Pinned Cellpose v3 API
        if pretrained_model_path:
            model = models.CellposeModel(gpu=gpu_flag, pretrained_model=pretrained_model_path)
            masks, _flows, _styles = model.eval(
                img,
                channels=channels,
                diameter=diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                min_size=min_size,
            )
        else:
            model = models.Cellpose(gpu=gpu_flag, model_type=model_type)
            masks, _flows, _styles, _diams = model.eval(
                img,
                channels=channels,
                diameter=diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                min_size=min_size,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CellposeResult(
        labels=np.asarray(masks, dtype=np.int32),
        cellpose_version=str(status["version"]),
        model_used=model_label,
        device_used=device_used,
        elapsed_ms=elapsed_ms,
    )
