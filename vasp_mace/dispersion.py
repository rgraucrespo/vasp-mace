"""Dispersion baselines stored next to fine-tuned MACE models.

A model fine-tuned on ``DFT - D3/D4`` labels comes with a sidecar file
``<model>.dispersion.json`` describing the baseline that was subtracted during
training. MACE reproduces the DFT labels only when *exactly* that baseline is
added back, so vasp-mace adds it automatically whenever the file is present.

The baseline settings use the fine-tuner's format::

    {"method": "d3", "xc": "pbe", "damping": "bj", "cutoff": 50.2,
     "cn_cutoff": 21.2, "abc": false, "model": "d4", "three_body": true,
     "realspace_cutoff": {}, "params": {"s6": 1.0, ...}}

``make_dispersion_calc`` builds the calculator exactly as the fine-tuner does,
so production energies match the ones used for training.
"""

import json
import os
from typing import Any, Dict, Optional

# VASP IVDW tag of the dispersion correction matching each baseline.
VASP_IVDW = {("d3", "zero"): 11, ("d3", "bj"): 12, ("d4", None): 13}

# Allowed ``params`` per baseline, and the torch-dftd names of the D3 ones.
DISP_PARAMS = {
    ("d3", "bj"): {"s6": "s6", "s8": "s18", "a1": "rs6", "a2": "rs18"},
    ("d3", "zero"): {"s6": "s6", "s8": "s18", "sr": "rs6"},
    ("d4", None): {k: k for k in ("s6", "s8", "s9", "a1", "a2")},
}

_D3_DAMPINGS = ("zero", "bj", "zerom", "bjm")

# Settings a baseline file must define, per method.
_REQUIRED = {
    "d3": ("xc", "damping", "cutoff", "cn_cutoff", "abc"),
    "d4": ("xc", "model", "three_body"),
}


def _disp_key(dcfg: Dict[str, Any]) -> tuple:
    return dcfg["method"], dcfg["damping"] if dcfg["method"] == "d3" else None


def baseline_label(dcfg: Dict[str, Any]) -> str:
    """Short human-readable name of a baseline, e.g. ``D3(BJ)`` or ``D4``."""
    if dcfg["method"] == "d4":
        return "D4"
    return f"D3({dcfg['damping'].upper()})"


def dispersion_file(model_path: str) -> str:
    """Path of the dispersion sidecar of ``model_path`` (``x.model`` -> ``x.dispersion.json``)."""
    root, _ext = os.path.splitext(str(model_path))
    return root + ".dispersion.json"


def load_baseline(model_path: str) -> Optional[Dict[str, Any]]:
    """Read and validate the dispersion sidecar of ``model_path``.

    Returns ``None`` when the model has no sidecar (no baseline was subtracted
    during training).

    Raises
    ------
    ValueError
        If the sidecar is not valid JSON or does not describe a D3/D4 baseline.
    """
    path = dispersion_file(model_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as fh:
            dcfg = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(dcfg, dict):
        raise ValueError(f"{path}: expected a JSON object of baseline settings")

    method = dcfg.get("method")
    if method not in _REQUIRED:
        raise ValueError(f"{path}: method must be 'd3' or 'd4', got {method!r}")
    missing = [k for k in _REQUIRED[method] if k not in dcfg]
    if missing:
        raise ValueError(f"{path}: missing baseline setting(s) {missing}")
    if method == "d3" and dcfg["damping"] not in _D3_DAMPINGS:
        raise ValueError(
            f"{path}: damping must be one of {list(_D3_DAMPINGS)}, "
            f"got {dcfg['damping']!r}"
        )
    params = dcfg.get("params") or {}
    allowed = DISP_PARAMS.get(_disp_key(dcfg))
    if params and allowed is None:
        raise ValueError(
            f"{path}: params are not supported for damping {dcfg['damping']!r}"
        )
    unknown = set(params) - set(allowed or ())
    if unknown:
        raise ValueError(
            f"{path}: unknown params {sorted(unknown)} for "
            f"{baseline_label(dcfg)} (allowed: {sorted(allowed)})"
        )
    dcfg.setdefault("params", {})
    dcfg.setdefault("realspace_cutoff", {})
    return dcfg


def check_ivdw(ivdw: int, dcfg: Dict[str, Any], model_path: str) -> None:
    """Reject an INCAR ``IVDW`` that asks for a different dispersion than the model's baseline.

    ``IVDW = 0`` is always accepted (the baseline is added anyway). A non-zero
    ``IVDW`` is accepted only if it names the same method and damping; the
    baseline's own parameters and cutoffs are then used, not vasp-mace's IVDW
    defaults.
    """
    if ivdw == 0:
        return
    expected = VASP_IVDW.get(_disp_key(dcfg))
    if ivdw == expected:
        return
    if expected is None:
        hint = "set IVDW = 0"
    else:
        hint = f"set IVDW = 0 or IVDW = {expected}"
    raise ValueError(
        f"IVDW={ivdw} conflicts with the {baseline_label(dcfg)} dispersion "
        f"baseline this model was fine-tuned with "
        f"({dispersion_file(model_path)}). vasp-mace adds that baseline "
        f"automatically; {hint}."
    )


def make_dispersion_calc(dcfg: Dict[str, Any], device: str = "cpu") -> Any:
    """Build the dispersion baseline calculator described by ``dcfg``.

    Identical to the fine-tuner's construction, so MACE + baseline reproduces
    the training labels. D3 uses torch-dftd in float64; D4 uses dftd4 (CPU).
    """
    params = dcfg.get("params") or {}
    if dcfg["method"] == "d3":
        try:
            import torch
            from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        except ImportError as exc:
            raise RuntimeError(
                "This model's D3 dispersion baseline requires the optional "
                "torch-dftd package. Install it with `pip install torch-dftd`."
            ) from exc

        calc = TorchDFTD3Calculator(
            damping=dcfg["damping"],
            xc=dcfg["xc"],
            cutoff=dcfg["cutoff"],
            cnthr=dcfg["cn_cutoff"],
            abc=dcfg["abc"],
            device=device,
            dtype=torch.float64,
        )
        # The calculator and its torch module share this dict, so updating it
        # in place is enough.
        names = DISP_PARAMS[_disp_key(dcfg)]
        calc.params.update({names[k]: float(v) for k, v in params.items()})
        return calc

    try:
        from dftd4.ase import DFTD4
        from dftd4.parameters import get_damping_param
    except ImportError as exc:
        raise RuntimeError(
            "This model's D4 dispersion baseline requires the optional dftd4 "
            "package. Install it with `pip install dftd4` "
            "(see requirements/dftd4.txt)."
        ) from exc

    kw: Dict[str, Any] = {
        "model": dcfg["model"],
        "realspace_cutoff": dcfg.get("realspace_cutoff") or {},
    }
    tweaks: Dict[str, float] = {} if dcfg["three_body"] else {"s9": 0.0}
    tweaks.update({k: float(v) for k, v in params.items()})
    if tweaks:  # dftd4 takes either a method name or a full parameter set
        kw["params_tweaks"] = {**get_damping_param(dcfg["xc"]), **tweaks}
    else:
        kw["method"] = dcfg["xc"]
    return DFTD4(**kw)
