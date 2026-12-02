"""Helper shim importing volumetric-analysis/volume3d.py (directory uses hyphen per repo layout spec)."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_vol_path = Path(__file__).resolve().parent / "volumetric-analysis" / "volume3d.py"
_spec = spec_from_file_location("volume3d", _vol_path)
assert _spec and _spec.loader
_mod = module_from_spec(_spec)
_spec.loader.exec_module(_mod)

analyze_volumetric_colocalization_3d = _mod.analyze_volumetric_colocalization_3d
