"""
Native ilastik headless CLI integration for ADC Trafficking Studio local computational engine.

Never simulates ilastik when the ilastik executable is absent.
Records ilastik version, SHA-256 project checksum, channel config, selected class,
probability threshold, and object separation parameters.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed
import tifffile


def _locate_ilastik_executable() -> str | None:
    env_path = os.environ.get("ILASTIK_PATH")
    if env_path and Path(env_path).is_file():
        return env_path
    for candidate in ("run_ilastik.sh", "ilastik", "ilastik.exe"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def get_ilastik_status() -> dict[str, Any]:
    exe = _locate_ilastik_executable()
    if not exe:
        return {
            "available": False,
            "executable": None,
            "version": None,
            "note": (
                "Native ilastik executable not found on PATH or ILASTIK_PATH. "
                "Install ilastik (https://www.ilastik.org) and set ILASTIK_PATH to run .ilp projects headlessly."
            ),
        }

    version = "unknown"
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10, check=False)
        out = (proc.stdout or proc.stderr).strip().splitlines()
        if out:
            version = out[0][:120]
    except Exception:
        pass

    return {
        "available": True,
        "executable": exe,
        "version": version,
        "note": "Native headless ilastik CLI available.",
    }


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class IlastikResult:
    probability_map: np.ndarray
    labels: np.ndarray
    ilastik_version: str
    project_checksum: str
    elapsed_ms: float


def run_native_ilastik(
    channel_planes: list[np.ndarray],
    project_path: str,
    selected_class_index: int = 1,
    probability_threshold: float = 0.5,
    watershed_separate: bool = True,
    min_size: int = 4,
) -> IlastikResult:
    """Invoke headless native ilastik on a user-trained `.ilp` pixel classification project."""
    status = get_ilastik_status()
    if not status["available"] or not status["executable"]:
        raise RuntimeError(
            "Native ilastik executable is not available. Configure ILASTIK_PATH pointing to run_ilastik.sh or ilastik.exe."
        )

    ilp = Path(project_path).expanduser().resolve()
    if not ilp.is_file() or ilp.suffix.lower() != ".ilp":
        raise ValueError(f"Invalid ilastik project file path: {project_path}")

    project_checksum = compute_file_sha256(ilp)
    t0 = time.perf_counter()

    # Stack channels as (Y, X, C) float32 TIFF for ilastik headless input
    if len(channel_planes) == 1:
        inp = channel_planes[0].astype(np.float32)
    else:
        inp = np.stack([p.astype(np.float32) for p in channel_planes], axis=-1)

    with tempfile.TemporaryDirectory(prefix="adc_ilastik_") as tmpdir:
        tmp = Path(tmpdir)
        in_tif = tmp / "input.tif"
        out_tif = tmp / "probabilities.tif"
        tifffile.imwrite(in_tif, inp)

        cmd = [
            status["executable"],
            "--headless",
            f"--project={str(ilp)}",
            "--export_source=Probabilities",
            "--output_format=tif",
            f"--output_filename_format={str(out_tif)}",
            str(in_tif),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if proc.returncode != 0 or not out_tif.is_file():
            raise RuntimeError(
                f"ilastik headless inference failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[:500]}"
            )

        probs = tifffile.imread(out_tif).astype(np.float32)

    # Extract selected class channel (handle YXC or CYX layouts)
    h, w = channel_planes[0].shape
    if probs.ndim == 2:
        prob_2d = probs
    elif probs.ndim == 3 and probs.shape[0] == h and probs.shape[1] == w:
        c_idx = min(max(0, selected_class_index), probs.shape[2] - 1)
        prob_2d = probs[:, :, c_idx]
    elif probs.ndim == 3 and probs.shape[1] == h and probs.shape[2] == w:
        c_idx = min(max(0, selected_class_index), probs.shape[0] - 1)
        prob_2d = probs[c_idx, :, :]
    else:
        raise RuntimeError(f"Unexpected ilastik probability output shape: {probs.shape}")

    binary = prob_2d >= probability_threshold
    if watershed_separate and np.any(binary):
        dist = ndimage.distance_transform_edt(binary)
        local_max = dist == ndimage.maximum_filter(dist, size=5)
        markers, _ = ndimage.label(local_max & binary)
        labels = watershed(-dist, markers, mask=binary).astype(np.int32)
    else:
        labels, _ = ndimage.label(binary)
        labels = labels.astype(np.int32)

    # Remove tiny fragments below min_size
    if min_size > 1:
        counts = np.bincount(labels.ravel())
        remove = counts < min_size
        remove[0] = False
        labels[remove[labels]] = 0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return IlastikResult(
        probability_map=np.ascontiguousarray(prob_2d, dtype=np.float32),
        labels=np.ascontiguousarray(labels, dtype=np.int32),
        ilastik_version=str(status["version"]),
        project_checksum=project_checksum,
        elapsed_ms=elapsed_ms,
    )
