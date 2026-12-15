#!/usr/bin/env python
"""Fine-tune a MACE foundation model on VASP OUTCAR data while avoiding
catastrophic forgetting.

Strategy
--------
Uses MACE's *multihead replay fine-tuning*:

* A new readout head ("Default") is fitted to your DFT data, while a second
  head ("pt_head") keeps being trained on a replay subset of the foundation
  model's pre-training data (e.g. MPtrj for MACE-MP models).  The shared
  message-passing backbone therefore keeps seeing the original chemistry and
  does not drift away from it.
* The replay subset is selected to be relevant to your system (by default:
  structures containing only elements present in your data, chosen with
  farthest-point sampling).
* Optionally the replay data are relabelled with the foundation model itself
  ("pseudolabel replay"), so the pt_head is anchored exactly to the original
  model predictions.  This also makes it possible to replay on *any* set of
  structures (labels not needed).
* Small learning rate, EMA of the weights and E0s taken from the foundation
  model keep the update gentle.

After training, the fine-tuned head is extracted into a standalone model and
both the foundation and the fine-tuned model are evaluated on the held-out
test set (and on optional benchmark files to quantify forgetting).

Usage
-----
    vasp-mace-tuna settings.yaml                # prepare + train + evaluate
    vasp-mace-tuna settings.yaml --stage prepare
    vasp-mace-tuna settings.yaml --dry-run      # print mace_run_train command
    vasp-mace-tuna settings.yaml --cv           # leave-one-OUTCAR-out cross-validation

(Formerly ``~/software/finetune/mace_finetune.py``, which is now a shim importing this
module. vasp-mace's INCAR route, ``ML_FINETUNE = .TRUE.``, builds the same settings from
the INCAR and ML_OUTCARS; see ``vasp_mace/finetune_input.py``.)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase import Atoms
from ase.io import read, write
from ase.io.formats import string2index
from ase.units import Bohr

# The baseline definitions and calculator are shared with vasp-mace's production runs,
# so a model's .dispersion.json is rebuilt exactly as it was subtracted.
from .dispersion import (  # noqa: F401  (re-exported: scripts use mf.make_dispersion_calc)
    DISP_PARAMS,
    VASP_IVDW,
    _disp_key,
    make_dispersion_calc,
)

log = logging.getLogger("mace_finetune")

# Foundation models for which MACE knows a downloadable replay dataset.
REPLAY_DATASETS = {
    "small": "mp",
    "medium": "mp",
    "large": "mp",
    "small-0b": "mp",
    "medium-0b": "mp",
    "small-0b2": "mp",
    "medium-0b2": "mp",
    "large-0b2": "mp",
    "medium-0b3": "mp",
    "medium-mpa-0": "mp",
    "small-omat-0": "omat",
    "medium-omat-0": "omat",
    "mace-matpes-pbe-0": "matpes_pbe",
    "mace-matpes-r2scan-0": "matpes_r2scan",
}

DEFAULTS: dict[str, Any] = {
    "name": "mace_ft",
    "work_dir": "mace_ft_run",
    "seed": 123,
    "device": "cuda",
    "default_dtype": "float64",
    "data": {
        "outcars": [],
        "index": ":",  # ionic steps to read from each OUTCAR
        "stride": 1,
        "energy": "free_energy",  # "free_energy" (TOTEN) or "energy" (sigma->0)
        "use_stress": "auto",  # auto | true | false
        "max_force": None,  # eV/A; drop frames with larger |F|
        "valid_fraction": 0.1,
        "test_fraction": 0.1,
        "split": "random",  # random | by_file
    },
    "foundation": {
        "model": "medium-mpa-0",
        "head": None,  # head to start from, for multi-head foundation models
    },
    "replay": {
        "enabled": True,
        "data": "auto",  # auto | mp | omat | matpes_pbe | matpes_r2scan | path/to/file.xyz
        "num_samples": 10000,
        "subselect": "fps",  # fps | random
        "filter_type": "combinations",  # none | combinations | inclusive | exclusive
        "weight": 1.0,  # loss weight of the replay head
        "pseudolabel": False,
        "pseudolabel_stress": False,
    },
    "training": {
        "max_num_epochs": 100,
        "batch_size": 4,
        "valid_batch_size": 8,
        "lr": 1.0e-4,
        "ema_decay": 0.99999,
        "energy_weight": 1.0,
        "forces_weight": 10.0,
        "stress_weight": 10.0,
        "E0s": "foundation",
        "patience": 30,
        "eval_interval": 1,
        "stage_two": True,
        "start_stage_two": None,  # epoch; default: 75 % of max_num_epochs
        "extra_args": {},  # passed verbatim to mace_run_train
    },
    "dispersion": {
        "subtract": False,  # train on DFT - baseline, evaluate/run MACE + baseline
        "method": "d3",  # d3 (torch-dftd) | d4 (dftd4)
        "xc": "pbe",  # functional whose dispersion parameters are used
        # d3 only
        "damping": "bj",  # zero | bj | zerom | bjm
        "cutoff": 95 * Bohr,  # A; torch-dftd default, close to VASP VDW_RADIUS (50.2 A)
        "cn_cutoff": 40
        * Bohr,  # A; torch-dftd default, close to VASP VDW_CNRADIUS (20 A)
        "abc": False,  # three-body term (VASP's D3 has none)
        # d4 only
        "model": "d4",  # d4 | d4s
        "three_body": True,  # ATM term (s9 = 1, as in dftd4 and VASP IVDW=13)
        "realspace_cutoff": {},  # A, e.g. {disp2: 60, disp3: 40, cn: 30}; {} = dftd4 defaults
        # damping parameters overriding the xc defaults:
        # d3 bj: s6 s8 a1 a2 | d3 zero: s6 s8 sr | d4: s6 s8 s9 a1 a2
        "params": {},
        # auto: subtract exactly the D3/D4 the OUTCARs report (IVDW, VDW_* tags) when it can
        # be reproduced, else the settings above | true: require that | false: ignore OUTCARs
        "from_vasp": "auto",
        "check_vasp": True,  # compare with VASP's Edisp when the OUTCAR used IVDW=11/12/13
    },
    "evaluation": {
        "benchmark_files": [],  # labelled extxyz files to check for forgetting
        "batch_size": 8,
    },
}

# OUTCAR VDW_* tags -> dispersion.params
VASP_PARAM_TAGS = {
    "VDW_S6": "s6",
    "VDW_S8": "s8",
    "VDW_S9": "s9",
    "VDW_A1": "a1",
    "VDW_A2": "a2",
    "VDW_SR": "sr",
}


# ----------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------
def _merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if (
            isinstance(val, dict)
            and isinstance(out.get(key), dict)
            and key != "extra_args"
        ):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def load_settings(path: Path) -> dict:
    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    return settings_from_dict(user, Path(path).resolve().parent)


def settings_from_dict(user: dict, base: Path) -> dict:
    """Merge user settings into DEFAULTS and validate them; relative paths are taken
    relative to ``base`` (the settings file's directory)."""
    cfg = _merge(DEFAULTS, user)

    outcars = []
    for entry in cfg["data"]["outcars"]:
        if isinstance(entry, str):
            entry = {"path": entry}
        entry = {
            "index": cfg["data"]["index"],
            "stride": cfg["data"]["stride"],
            "config_type": None,
            "weight": 1.0,
            "energy_weight": 1.0,  # energy-only loss weight (0 = train on forces only)
            "split": "auto",
            **entry,
        }
        if entry["split"] not in ("auto", "train", "valid", "test"):
            raise ValueError(
                f"{entry['path']}: split must be auto, train, valid or test"
            )
        p = Path(entry["path"]).expanduser()
        entry["path"] = p if p.is_absolute() else base / p
        outcars.append(entry)
    if not outcars:
        raise ValueError("settings: data.outcars is empty")
    cfg["data"]["outcars"] = outcars

    work_dir = Path(cfg["work_dir"]).expanduser()
    cfg["work_dir"] = work_dir if work_dir.is_absolute() else base / work_dir

    disp = cfg["dispersion"]
    unknown = set(disp) - set(DEFAULTS["dispersion"])
    if unknown:
        raise ValueError(f"settings: unknown dispersion option(s) {sorted(unknown)}")
    if disp["method"] not in ("d3", "d4"):
        raise ValueError("settings: dispersion.method must be d3 or d4")
    if disp["method"] == "d3" and disp["damping"] not in ("zero", "bj", "zerom", "bjm"):
        raise ValueError("settings: dispersion.damping must be zero, bj, zerom or bjm")
    if str(disp["from_vasp"]).lower() not in ("auto", "true", "false"):
        raise ValueError("settings: dispersion.from_vasp must be auto, true or false")
    disp["from_vasp"] = str(disp["from_vasp"]).lower()
    _check_disp_params(disp)

    benchmarks = []
    for entry in cfg["evaluation"]["benchmark_files"]:
        if isinstance(entry, str):
            entry = {"path": entry}
        # by default, benchmark labels are assumed to come from the same DFT(-D) setup
        entry = {"includes_dispersion": disp["subtract"], **entry}
        if entry["includes_dispersion"] and not disp["subtract"]:
            raise ValueError(
                f"{entry['path']}: includes_dispersion needs dispersion.subtract: true"
            )
        p = Path(entry["path"]).expanduser()
        entry["path"] = p if p.is_absolute() else base / p
        benchmarks.append(entry)
    cfg["evaluation"]["benchmark_files"] = benchmarks

    model = cfg["foundation"]["model"]
    if model not in REPLAY_DATASETS:
        p = Path(model).expanduser()
        p = p if p.is_absolute() else base / p
        if p.exists():  # otherwise a model name understood by mace_mp
            cfg["foundation"]["model"] = str(p)

    rdata = cfg["replay"]["data"]
    if rdata not in ("auto", "mp", "omat", "matpes_pbe", "matpes_r2scan"):
        p = Path(rdata).expanduser()
        cfg["replay"]["data"] = str(p if p.is_absolute() else base / p)
    return cfg


# ----------------------------------------------------------------------------
# data preparation
# ----------------------------------------------------------------------------
def _vasp_dispersion(
    entry: dict, n_frames: int
) -> tuple[int | None, list[float] | None]:
    """IVDW tag and the per-step dispersion energies (``Edisp``) VASP printed, sliced like the
    frames.  The energies are None if they cannot be matched one-to-one with the frames.
    """
    text = Path(entry["path"]).read_text(errors="replace")
    m = re.search(r"^\s*IVDW\s*=\s*(-?\d+)", text, re.MULTILINE)
    ivdw = int(m.group(1)) if m else None
    edisp = [
        float(x) for x in re.findall(r"Edisp\s*\(eV\)\s*[:=]?\s*(-?\d+\.\d+)", text)
    ]
    sel = edisp[string2index(entry["index"])]
    sel = (sel if isinstance(sel, list) else [sel])[:: int(entry["stride"])]
    return ivdw, (sel if edisp and len(sel) == n_frames else None)


def read_outcar(
    entry: dict, energy_kind: str, use_stress: str, vasp_disp: bool = False
) -> list[Atoms]:
    frames = read(entry["path"], index=entry["index"], format="vasp-out")
    if isinstance(frames, Atoms):
        frames = [frames]
    frames = frames[:: int(entry["stride"])]
    ivdw, edisp = _vasp_dispersion(entry, len(frames)) if vasp_disp else (None, None)

    out = []
    for i, atoms in enumerate(frames):
        calc = atoms.calc
        energy = calc.get_potential_energy(
            atoms, force_consistent=(energy_kind == "free_energy")
        )
        forces = calc.get_forces(atoms)
        stress = None
        if use_stress != "false":
            try:
                stress = calc.get_stress(atoms)  # eV/A^3, ASE sign convention
            except Exception:  # noqa: BLE001 -- ASE raises various errors when missing
                stress = None
            if stress is None and use_stress == "true":
                raise ValueError(
                    f"{entry['path']} frame {i}: stress requested but not found (ISIF=0?)"
                )

        new = Atoms(
            atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc
        )
        new.info["REF_energy"] = float(energy)
        new.arrays["REF_forces"] = np.asarray(forces, dtype=float)
        if stress is not None:
            new.info["REF_stress"] = np.asarray(
                stress, dtype=float
            )  # Voigt, 6 components
        new.info["config_type"] = (
            entry["config_type"] or Path(entry["path"]).parent.name or "default"
        )
        new.info["config_weight"] = float(entry["weight"])
        if float(entry["energy_weight"]) != 1.0:
            new.info["config_energy_weight"] = float(
                entry["energy_weight"]
            )  # read by MACE
        new.info["source"] = f"{entry['path']}[{entry['index']}]::{entry['stride']}#{i}"
        if ivdw is not None:
            new.info["VASP_IVDW"] = ivdw
        if edisp is not None:
            new.info["VASP_Edisp"] = edisp[i]
        out.append(new)
    return out


def _check_disp_params(dcfg: dict) -> None:
    params = dcfg.get("params") or {}
    allowed = DISP_PARAMS.get(_disp_key(dcfg))
    if params and allowed is None:
        raise ValueError(
            f"dispersion.params is not supported for damping '{dcfg['damping']}'"
        )
    unknown = set(params) - set(allowed or ())
    if unknown:
        raise ValueError(
            f"dispersion.params: unknown {sorted(unknown)} for {_dispersion_label(dcfg)} "
            f"(allowed: {sorted(allowed)})"
        )


def _vasp_dispersion_setup(path: Path) -> dict | None:
    """IVDW and VDW_* tags from an OUTCAR header, or None if no vdW correction was used."""
    text = Path(path).read_text(errors="replace")
    m = re.search(r"^\s*IVDW\s*=\s*(-?\d+)", text, re.MULTILINE)
    if not m or int(m.group(1)) == 0:
        return None
    setup: dict[str, Any] = {"IVDW": int(m.group(1))}
    for tag, val in re.findall(
        r"^\s*(VDW_[A-Z0-9]+)\s*=\s*(-?\d+\.?\d*(?:[Ee][+-]?\d+)?)", text, re.MULTILINE
    ):
        setup.setdefault(
            tag, float(val)
        )  # first occurrence (INCAR echo or header) wins
    return setup


def resolve_dispersion(cfg: dict) -> dict:
    """The baseline to subtract: exactly the D3/D4 reported in the OUTCARs when it can be
    reproduced (so the residual is the bare functional), else the configured settings.
    """
    dcfg = cfg["dispersion"]
    mode = str(dcfg["from_vasp"]).lower()  # YAML/Python booleans or strings
    if mode == "false":
        return dcfg
    setups = {
        str(e["path"]): _vasp_dispersion_setup(e["path"])
        for e in cfg["data"]["outcars"]
    }
    found = {p: s for p, s in setups.items() if s is not None}

    def unusable(msg: str) -> dict:
        if mode == "true":
            raise ValueError(f"dispersion.from_vasp: {msg}")
        log.warning(
            "%s; subtracting the configured %s instead", msg, _dispersion_label(dcfg)
        )
        return dcfg

    if not found:
        if mode == "true":
            raise ValueError(
                "dispersion.from_vasp: no OUTCAR reports a vdW correction (IVDW)"
            )
        log.info(
            "No vdW correction in the OUTCARs: subtracting the configured %s as a baseline",
            _dispersion_label(dcfg),
        )
        return dcfg
    if len(found) < len(setups):
        raise ValueError(
            "Some OUTCARs use a vdW correction (IVDW) and some do not: "
            + ", ".join(p for p, s in setups.items() if s is None)
            + " have none. "
            "All OUTCARs must share one DFT setup."
        )

    def same(
        a: dict, b: dict
    ) -> bool:  # VASP versions print VDW_* with 4 or 8 decimals
        return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-4 for k in a)

    ref = next(iter(found.values()))
    if not all(same(ref, s) for s in found.values()):
        raise ValueError(
            "OUTCARs use different vdW settings:\n"
            + "\n".join(f"  {p}: {s}" for p, s in found.items())
        )

    # most precisely printed copy of the shared setup
    setup = max(found.values(), key=lambda s: sum(len(repr(v)) for v in s.values()))
    ivdw = setup["IVDW"]
    key = next((k for k, v in VASP_IVDW.items() if v == ivdw), None)
    if key is None:
        return unusable(
            f"IVDW={ivdw} in the OUTCARs cannot be reproduced (only 11, 12, 13)"
        )
    eff = deepcopy(dcfg)
    eff["method"] = key[0]
    if key[1]:
        eff["damping"] = key[1]
    params = {VASP_PARAM_TAGS[t]: v for t, v in setup.items() if t in VASP_PARAM_TAGS}
    unknown = sorted(
        t
        for t in setup
        if t.startswith("VDW_")
        and t not in VASP_PARAM_TAGS
        and t not in ("VDW_RADIUS", "VDW_CNRADIUS")
    )
    if unknown:
        return unusable(f"OUTCAR vdW tags {unknown} cannot be reproduced")
    eff["params"] = {k: v for k, v in params.items() if k in DISP_PARAMS[key]}
    if eff["method"] == "d3":
        eff["abc"] = False  # VASP's D3 has no three-body term
        eff["cutoff"] = setup.get("VDW_RADIUS", eff["cutoff"])
        eff["cn_cutoff"] = setup.get("VDW_CNRADIUS", eff["cn_cutoff"])
    elif "VDW_RADIUS" in setup or "VDW_CNRADIUS" in setup:
        log.warning(
            "D4: VDW_RADIUS/VDW_CNRADIUS in the OUTCAR are not mapped; dftd4 cutoffs "
            "from dispersion.realspace_cutoff are used"
        )
    changed = {k: (dcfg.get(k), eff[k]) for k in eff if eff[k] != dcfg.get(k)}
    log.info(
        "Subtracting the %s reported in the OUTCARs (IVDW=%d)%s",
        _dispersion_label(eff),
        ivdw,
        "".join(f"\n    {k}: {a} -> {b}" for k, (a, b) in changed.items()),
    )
    return eff


def _dispersion_label(dcfg: dict) -> str:
    if dcfg["method"] == "d3":
        return {"zero": "D3(0)", "bj": "D3(BJ)", "zerom": "D3M(0)", "bjm": "D3M(BJ)"}[
            dcfg["damping"]
        ]
    return "D4" if dcfg["model"] == "d4" else "D4S"


def subtract_dispersion(cfg: dict, groups: list[list[Atoms]], use_stress: bool) -> None:
    """Replace REF_* by DFT - baseline in place; the raw labels are kept as DFT_* and the
    baseline as DISP_*.  Compares with VASP's own dispersion energy where possible."""
    # from here on the effective baseline is what the data, meta.json and the model refer to
    cfg["dispersion"] = dcfg = resolve_dispersion(cfg)
    label = _dispersion_label(dcfg)
    calc = make_dispersion_calc(dcfg, cfg["device"])
    expected = VASP_IVDW.get(_disp_key(dcfg))
    for entry, frames in zip(cfg["data"]["outcars"], groups):
        for a in frames:
            b = Atoms(a.numbers, positions=a.positions, cell=a.cell, pbc=a.pbc)
            b.calc = calc
            e, f = b.get_potential_energy(), b.get_forces()
            a.info["DFT_energy"], a.info["DISP_energy"] = a.info["REF_energy"], float(e)
            a.info["REF_energy"] = a.info["DFT_energy"] - float(e)
            a.arrays["DFT_forces"], a.arrays["DISP_forces"] = a.arrays[
                "REF_forces"
            ], np.array(f)
            a.arrays["REF_forces"] = a.arrays["DFT_forces"] - a.arrays["DISP_forces"]
            if use_stress:
                s = b.get_stress(voigt=True)
                a.info["DFT_stress"], a.info["DISP_stress"] = a.info[
                    "REF_stress"
                ], np.array(s)
                a.info["REF_stress"] = a.info["DFT_stress"] - a.info["DISP_stress"]
        if not frames:
            continue

        # diagnostics only: any baseline is valid as long as production uses the same one
        ivdw = frames[0].info.get("VASP_IVDW")
        mean = 1000 * np.mean([a.info["DISP_energy"] / len(a) for a in frames])
        log.info("%s: %s baseline %.2f meV/atom on average", entry["path"], label, mean)
        if not dcfg["check_vasp"]:
            continue
        if ivdw is None:
            log.info(
                "%s: no IVDW in OUTCAR, subtracting %s as a baseline from non-D3/D4 data",
                entry["path"],
                label,
            )
            continue
        if ivdw != expected:
            log.warning(
                "%s: OUTCAR used IVDW=%d but the baseline is %s (IVDW=%s); fine as a baseline, "
                "but the residual is not the bare functional",
                entry["path"],
                ivdw,
                label,
                expected,
            )
        if "VASP_Edisp" not in frames[0].info:
            log.warning(
                "%s: could not match VASP's Edisp lines to the frames, VASP check skipped",
                entry["path"],
            )
            continue
        dev = 1000 * max(
            abs(a.info["DISP_energy"] - a.info["VASP_Edisp"]) / len(a) for a in frames
        )
        (log.warning if dev > 1.0 else log.info)(
            "%s: %s vs VASP Edisp: max deviation %.3f meV/atom",
            entry["path"],
            label,
            dev,
        )


def _split_counts(n: int, fv: float, ft: float) -> tuple[int, int]:
    n_valid = max(1, int(round(fv * n))) if fv > 0 else 0
    n_test = max(1, int(round(ft * n))) if ft > 0 else 0
    if n - n_valid - n_test < 1:
        raise ValueError(
            f"Only {n} configurations/files: too few for the requested valid/test fractions"
        )
    return n_valid, n_test


def split_data(cfg: dict, groups: list[list[Atoms]]) -> dict[str, list[Atoms]]:
    """Assign frames to train/valid/test.

    OUTCARs with an explicit ``split`` go entirely to that set.  The remaining
    ("auto") OUTCARs are split according to ``data.split``; a random valid or
    test subset is only carved out of them when no OUTCAR was explicitly
    assigned to that set.
    """
    dcfg = cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    sets: dict[str, list[Atoms]] = {"train": [], "valid": [], "test": []}
    auto_groups = []
    for entry, frames in zip(dcfg["outcars"], groups):
        if entry["split"] == "auto":
            auto_groups.append(frames)
        else:
            sets[entry["split"]].extend(frames)

    fv = 0.0 if sets["valid"] else dcfg["valid_fraction"]
    ft = 0.0 if sets["test"] else dcfg["test_fraction"]
    if auto_groups:
        if dcfg["split"] == "by_file":
            # whole OUTCARs go to one set; avoids leaking correlated MD/relaxation frames
            order = rng.permutation(len(auto_groups))
            n_valid, n_test = _split_counts(len(auto_groups), fv, ft)
            chunks = {
                "test": order[:n_test],
                "valid": order[n_test : n_test + n_valid],
                "train": order[n_test + n_valid :],
            }
            for name, idx in chunks.items():
                sets[name].extend(a for i in idx for a in auto_groups[i])
        else:
            frames = [a for g in auto_groups for a in g]
            order = rng.permutation(len(frames))
            n_valid, n_test = _split_counts(len(frames), fv, ft)
            sets["test"].extend(frames[i] for i in order[:n_test])
            sets["valid"].extend(frames[i] for i in order[n_test : n_test + n_valid])
            sets["train"].extend(frames[i] for i in order[n_test + n_valid :])
    if not sets["train"]:
        raise ValueError("No training data: every OUTCAR is assigned to valid/test")
    return sets


def read_all_outcars(cfg: dict) -> tuple[list[list[Atoms]], bool]:
    """Read every OUTCAR; returns one frame list per OUTCAR and whether stress is used."""
    dcfg, disp = cfg["data"], cfg["dispersion"]
    use_stress = str(dcfg["use_stress"]).lower()

    groups: list[list[Atoms]] = []
    for entry in dcfg["outcars"]:
        frames = read_outcar(
            entry,
            dcfg["energy"],
            use_stress,
            vasp_disp=disp["subtract"] and disp["check_vasp"],
        )
        if dcfg["max_force"] is not None:
            keep = [
                a
                for a in frames
                if np.abs(a.arrays["REF_forces"]).max() <= dcfg["max_force"]
            ]
            if len(keep) < len(frames):
                log.info(
                    "%s: dropped %d frames with |F| > %s",
                    entry["path"],
                    len(frames) - len(keep),
                    dcfg["max_force"],
                )
            frames = keep
        log.info("%s: %d frames", entry["path"], len(frames))
        groups.append(frames)

    all_frames = [a for g in groups for a in g]
    has_stress = [("REF_stress" in a.info) for a in all_frames]
    if use_stress == "auto":
        use_stress_final = all(has_stress)
        if any(has_stress) and not all(has_stress):
            log.warning(
                "Stress present in only %d/%d frames: training without stress",
                sum(has_stress),
                len(has_stress),
            )
    else:
        use_stress_final = use_stress == "true"
    if not use_stress_final:
        for a in all_frames:
            a.info.pop("REF_stress", None)
    if disp["subtract"]:
        subtract_dispersion(cfg, groups, use_stress_final)
    return groups, use_stress_final


def prepare_data(
    cfg: dict, loaded: tuple[list[list[Atoms]], bool] | None = None
) -> dict:
    groups, use_stress_final = loaded or read_all_outcars(cfg)
    all_frames = [a for g in groups for a in g]

    sets = split_data(cfg, groups)
    train, valid, test = sets["train"], sets["valid"], sets["test"]

    data_dir = cfg["work_dir"] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frames in (("train", train), ("valid", valid), ("test", test)):
        if not frames:
            continue
        paths[name] = data_dir / f"{name}.xyz"
        write(paths[name], frames, format="extxyz")

    elements = sorted({int(z) for a in all_frames for z in a.numbers})
    meta = {
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "use_stress": use_stress_final,
        "atomic_numbers": elements,
        "files": {k: str(v) for k, v in paths.items()},
        "dispersion": None,
    }
    if cfg["dispersion"]["subtract"]:
        meta["dispersion"] = {
            "settings": _dispersion_settings(cfg),
            "mean_meV_per_atom": 1000
            * float(np.mean([a.info["DISP_energy"] / len(a) for a in all_frames])),
        }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "Data: %d train / %d valid / %d test, stress=%s, Z=%s",
        len(train),
        len(valid),
        len(test),
        use_stress_final,
        elements,
    )
    return meta


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def build_train_command(cfg: dict, meta: dict) -> list[str]:
    tcfg, rcfg, fcfg = cfg["training"], cfg["replay"], cfg["foundation"]
    wd = cfg["work_dir"]
    use_stress = meta["use_stress"]

    args: dict[str, Any] = {
        "name": cfg["name"],
        "seed": cfg["seed"],
        "device": cfg["device"],
        "default_dtype": cfg["default_dtype"],
        "foundation_model": fcfg["model"],
        "train_file": meta["files"]["train"],
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
        "E0s": tcfg["E0s"],
        "model_dir": wd,
        "log_dir": wd / "logs",
        "checkpoints_dir": wd / "checkpoints",
        "results_dir": wd / "results",
        "loss": "stress" if use_stress else "weighted",
        "energy_weight": tcfg["energy_weight"],
        "forces_weight": tcfg["forces_weight"],
        "stress_weight": tcfg["stress_weight"] if use_stress else 0.0,
        "compute_stress": use_stress,
        "batch_size": tcfg["batch_size"],
        "valid_batch_size": tcfg["valid_batch_size"],
        "max_num_epochs": tcfg["max_num_epochs"],
        "patience": tcfg["patience"],
        "eval_interval": tcfg["eval_interval"],
        "lr": tcfg["lr"],
        "ema": True,
        "ema_decay": tcfg["ema_decay"],
        "error_table": "PerAtomRMSEstressvirials" if use_stress else "PerAtomRMSE",
        "keep_isolated_atoms": True,
        "save_cpu": True,
    }
    if fcfg["head"]:
        args["foundation_head"] = fcfg["head"]
    if "valid" in meta["files"]:
        args["valid_file"] = meta["files"]["valid"]
    else:
        args["valid_fraction"] = 0.1
    if "test" in meta["files"]:
        args["test_file"] = meta["files"]["test"]

    if tcfg["stage_two"]:
        start = tcfg["start_stage_two"] or max(1, int(0.75 * tcfg["max_num_epochs"]))
        args.update(
            {
                "stage_two": True,
                "start_stage_two": start,
                "swa_lr": tcfg["lr"] / 10,
                "swa_energy_weight": 10 * tcfg["energy_weight"],
                "swa_forces_weight": tcfg["forces_weight"],
                "swa_stress_weight": tcfg["stress_weight"] if use_stress else 0.0,
            }
        )

    if rcfg["enabled"]:
        rdata = rcfg["data"]
        if rdata == "auto":
            rdata = REPLAY_DATASETS.get(fcfg["model"])
            if rdata is None:
                raise ValueError(
                    f"No known replay dataset for foundation model '{fcfg['model']}'. Set "
                    "replay.data to a structure file (labelled, or unlabelled with "
                    "replay.pseudolabel: true), or disable replay (not recommended)."
                )
        if fcfg["model"] in ("small", "medium", "large") and rdata != "mp":
            raise ValueError(
                "MACE always replays MPtrj for foundation models 'small'/'medium'/'large'; "
                "give the model as a file path to use custom replay data."
            )
        args.update(
            {
                "multiheads_finetuning": True,
                "pt_train_file": rdata,
                "num_samples_pt": rcfg["num_samples"],
                "subselect_pt": rcfg["subselect"],
                "filter_type_pt": rcfg["filter_type"],
                "weight_pt_head": rcfg["weight"],
                "atomic_numbers": str(meta["atomic_numbers"]),
                "force_mh_ft_lr": True,  # respect our lr/EMA instead of MACE's hard-coded ones
            }
        )
        if rcfg["pseudolabel"]:
            args["pseudolabel_replay"] = True
            args["pseudolabel_replay_compute_stress"] = bool(rcfg["pseudolabel_stress"])
    else:
        log.warning(
            "Replay disabled: plain fine-tuning is prone to catastrophic forgetting"
        )
        args["multiheads_finetuning"] = False

    args.update(tcfg["extra_args"] or {})

    store_true = _store_true_flags()
    cmd = ["mace_run_train"]
    for key, val in args.items():
        if val is None:
            continue
        if key in store_true:
            if val:
                cmd.append(f"--{key}")  # store_true flags take no value; False = omit
        else:
            cmd.append(f"--{key}={val}")  # str2bool options need an explicit False too
    return cmd


def _store_true_flags() -> set[str]:
    """mace_run_train options that are plain switches (argparse store_true)."""
    try:
        import argparse as ap
        from mace.tools import build_default_arg_parser
    except ImportError:  # e.g. --dry-run on a machine without MACE
        return {
            "amsgrad",
            "distributed",
            "dry_run",
            "ema",
            "keep_checkpoints",
            "lbfgs",
            "pair_repulsion",
            "restart_latest",
            "save_all_checkpoints",
            "save_cpu",
            "stage_two",
            "swa",
            "wandb",
        }
    parser = build_default_arg_parser()
    return {
        s[2:]
        for a in parser._actions
        if isinstance(a, ap._StoreTrueAction)
        for s in a.option_strings
        if s.startswith("--")
    }


def train(cfg: dict, meta: dict, dry_run: bool = False) -> None:
    cmd = build_train_command(cfg, meta)
    cmd_str = " \\\n    ".join(shlex.quote(c) for c in cmd)
    (cfg["work_dir"] / "train_command.sh").write_text(f"#!/bin/bash\n{cmd_str}\n")
    log.info("Training command:\n%s", cmd_str)
    if dry_run:
        return
    log_file = cfg["work_dir"] / "mace_run_train.out"
    with open(log_file, "w") as fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=cfg["work_dir"],
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        if proc.wait() != 0:
            raise RuntimeError(
                f"mace_run_train failed (exit {proc.returncode}); see {log_file}"
            )


# ----------------------------------------------------------------------------
# post-processing / evaluation
# ----------------------------------------------------------------------------
def extract_ft_model(cfg: dict, meta: dict) -> Path:
    """Write a single-head model containing only the fine-tuned head."""
    import torch
    from mace.tools.scripts_utils import remove_pt_head

    wd, name = cfg["work_dir"], cfg["name"]
    # only look for a stage-two model if this configuration uses stage two, so a leftover
    # one from an earlier run in the same work_dir is never picked up
    candidates = [wd / f"{name}.model"]
    if cfg["training"]["stage_two"]:
        candidates.insert(0, wd / f"{name}_stagetwo.model")
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise FileNotFoundError(f"No trained model found in {wd}")
    model = torch.load(src, map_location="cpu", weights_only=False)
    heads = list(getattr(model, "heads", ["Default"]))
    out = wd / f"{name}_finetuned.model"
    if len(heads) > 1:
        head = (
            "Default"
            if "Default" in heads
            else next(h for h in heads if h != "pt_head")
        )
        torch.set_default_dtype(next(model.parameters()).dtype)
        model = remove_pt_head(model, head)
        log.info("Extracted head '%s' from %s (heads: %s)", head, src.name, heads)
    torch.save(model, out)
    # the baseline actually subtracted from the training data, not the current settings
    disp = (meta.get("dispersion") or {}).get("settings")
    disp_file = _dispersion_file(out)
    if disp:
        disp_file.write_text(json.dumps(disp, indent=2))
        log.info(
            "Model trained on DFT - %s: use it with load_calculator(), which adds the same %s",
            _dispersion_label(disp),
            _dispersion_label(disp),
        )
    else:
        disp_file.unlink(
            missing_ok=True
        )  # left over from an earlier run with subtraction
    return out


def _dispersion_settings(cfg: dict) -> dict:
    """The settings that define the baseline (what production must reproduce)."""
    return {
        k: v
        for k, v in cfg["dispersion"].items()
        if k not in ("subtract", "check_vasp", "from_vasp")
    }


def _dispersion_file(model_path: Path) -> Path:
    return Path(model_path).with_suffix(".dispersion.json")


def _use_cueq(device: str) -> bool:
    """cuEquivariance kernels for INFERENCE (2026-12-14): on when installed and on a GPU, off with MACE_CUEQ=0.
    float64 results equal e3nn to ~1e-11 eV, 4-11x faster, ~4x less memory (ReBN analysis/mlip_v10/precision).
    Training (mace_run_train) is not affected."""
    if os.environ.get("MACE_CUEQ", "1") == "0" or not str(device).startswith("cuda"):
        return False
    try:
        import cuequivariance_torch  # noqa: F401

        return True
    except ImportError:
        return False


def load_calculator(model_path, device: str = "cuda", default_dtype: str = "float64"):
    """Calculator for a model written by this tool: MACE, plus the dispersion baseline it was
    trained against (exactly the one subtracted from the labels) if there was one."""
    from mace.calculators import MACECalculator

    calc = MACECalculator(
        model_paths=str(model_path),
        device=device,
        default_dtype=default_dtype,
        enable_cueq=_use_cueq(device),
    )
    disp_file = _dispersion_file(model_path)
    if not disp_file.exists():
        return calc
    from ase.calculators.mixing import SumCalculator

    return SumCalculator(
        [calc, make_dispersion_calc(json.loads(disp_file.read_text()), device)]
    )


def _foundation_calc(cfg: dict):
    from mace.calculators import MACECalculator, mace_mp

    model, head = cfg["foundation"]["model"], cfg["foundation"]["head"]
    kw = {"device": cfg["device"], "default_dtype": cfg["default_dtype"]}
    if head:
        kw["head"] = head
    if Path(model).exists():
        return MACECalculator(model_paths=model, **kw)
    return mace_mp(model=model, **kw)


EV_A3_TO_GPA = 160.21766

# Fixed series identity: color + marker shape, so models stay distinguishable in grayscale/CVD.
MODEL_STYLE = {
    "foundation": {"color": "#eb6834", "marker": "^"},
    "fine-tuned": {"color": "#2a78d6", "marker": "o"},
}


def _to_voigt(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float).ravel()
    if s.size == 9:
        s = s.reshape(3, 3)
        s = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    return s


def predict(
    calc, frames: list[Atoms], use_stress: bool, ref: str = "REF"
) -> dict[str, np.ndarray]:
    """Reference values (``<ref>_energy`` etc.) and predictions: energies per atom (eV), force
    components (eV/A) and Voigt stress components (GPa)."""
    out: dict[str, list] = {
        k: [] for k in ("e_ref", "e_pred", "f_ref", "f_pred", "s_ref", "s_pred")
    }
    for atoms in frames:
        a = Atoms(
            atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc
        )
        a.calc = calc
        if f"{ref}_energy" in atoms.info:
            out["e_ref"].append(atoms.info[f"{ref}_energy"] / len(a))
            out["e_pred"].append(a.get_potential_energy() / len(a))
        if f"{ref}_forces" in atoms.arrays:
            out["f_ref"].append(atoms.arrays[f"{ref}_forces"].ravel())
            out["f_pred"].append(a.get_forces().ravel())
        if use_stress and f"{ref}_stress" in atoms.info:
            out["s_ref"].append(_to_voigt(atoms.info[f"{ref}_stress"]) * EV_A3_TO_GPA)
            out["s_pred"].append(a.get_stress(voigt=True) * EV_A3_TO_GPA)
    res = {}
    for k, v in out.items():
        if k[0] == "e":
            res[k] = np.asarray(v, dtype=float)
        else:
            res[k] = np.concatenate(v) if v else np.empty(0)
    return res


def metrics(p: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    if p["e_ref"].size:
        de = p["e_pred"] - p["e_ref"]
        out["E_MAE_meV/atom"] = 1000 * np.abs(de).mean()
        out["E_RMSE_meV/atom"] = 1000 * np.sqrt((de**2).mean())
        # energies from different DFT setups can carry a constant offset per atom
        out["E_RMSE_shifted_meV/atom"] = 1000 * np.sqrt(((de - de.mean()) ** 2).mean())
    if p["f_ref"].size:
        df = p["f_pred"] - p["f_ref"]
        out["F_MAE_meV/A"] = 1000 * np.abs(df).mean()
        out["F_RMSE_meV/A"] = 1000 * np.sqrt((df**2).mean())
    if p["s_ref"].size:
        out["S_RMSE_GPa"] = float(np.sqrt(((p["s_pred"] - p["s_ref"]) ** 2).mean()))
    return out


def plot_parity(
    preds: dict[str, dict[str, np.ndarray]], title: str, path: Path
) -> None:
    """DFT-vs-ML parity plots (energy, forces, stress) for several models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("e", "Energy", "eV/atom", 1000, "meV/atom"),
        ("f", "Forces", "eV/Å", 1000, "meV/Å"),
        ("s", "Stress", "GPa", 1, "GPa"),
    ]
    panels = [p for p in panels if any(v[f"{p[0]}_ref"].size for v in preds.values())]
    if not panels:
        return

    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3dd"
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.4 * len(panels), 4.6), squeeze=False
    )
    for ax, (key, label, unit, err_scale, err_unit) in zip(axes[0], panels):
        lo, hi = np.inf, -np.inf
        stats = []
        for model, p in preds.items():
            ref, pred = p[f"{key}_ref"], p[f"{key}_pred"]
            if not ref.size:
                continue
            style = MODEL_STYLE.get(model, {"color": "#1baf7a", "marker": "s"})
            n = ref.size
            ax.scatter(
                ref,
                pred,
                s=36 if n < 200 else 12,
                alpha=0.85 if n < 200 else 0.45,
                color=style["color"],
                marker=style["marker"],
                linewidths=0,
                label=model,
                zorder=3 if model == "fine-tuned" else 2,
                rasterized=n > 5000,
            )
            lo, hi = min(lo, ref.min(), pred.min()), max(hi, ref.max(), pred.max())
            d = pred - ref
            stats.append(
                f"{model}: MAE {err_scale * np.abs(d).mean():.3g}, "
                f"RMSE {err_scale * np.sqrt((d ** 2).mean()):.3g} {err_unit}"
            )
        pad = 0.05 * (hi - lo) if hi > lo else 0.1 * max(abs(hi), 1e-3)
        lims = (lo - pad, hi + pad)
        ax.plot(lims, lims, ls="--", lw=1, color=muted, zorder=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"DFT {label.lower()} ({unit})", color=ink)
        ax.set_ylabel(f"MACE {label.lower()} ({unit})", color=ink)
        ax.set_title(label, color=ink, loc="left", fontsize=11, fontweight="bold")
        ax.grid(color=grid, lw=0.6, zorder=0)
        ax.tick_params(colors=muted, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.text(
            0.98,
            0.03,
            "\n".join(stats),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=ink,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": grid, "alpha": 0.9},
        )
    # one legend for the whole figure, outside the data area
    handles, labels = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        labelcolor=ink,
        markerscale=1.4,
    )
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.suptitle(title, color=ink, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    # equal-aspect axes are resized after tight_layout; fit the saved image to what is drawn
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _save_predictions(path: Path, preds: dict[str, dict[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"{m}__{k}": v for m, p in preds.items() for k, v in p.items()})


def load_predictions(path: Path) -> dict[str, dict[str, np.ndarray]]:
    preds: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as data:
        for key in data.files:
            model, k = key.split("__")
            preds.setdefault(model, {})[k] = data[key]
    return preds


def evaluate(cfg: dict, meta: dict, ft_model: Path) -> dict:
    from mace.calculators import MACECalculator

    plain = {
        "foundation": _foundation_calc(cfg),
        "fine-tuned": MACECalculator(
            model_paths=str(ft_model),
            device=cfg["device"],
            default_dtype=cfg["default_dtype"],
        ),
    }
    # with a subtracted baseline, both models are judged as MACE + baseline against the raw DFT
    # labels: that is what runs in production, and foundation + baseline is the fair reference
    disp = (meta.get("dispersion") or {}).get("settings")
    with_disp = {}
    if disp:
        from ase.calculators.mixing import SumCalculator

        disp_calc = make_dispersion_calc(disp, cfg["device"])
        with_disp = {m: SumCalculator([c, disp_calc]) for m, c in plain.items()}

    # set name -> (frames, use stress, label prefix, calculators, title suffix)
    sets = {}
    for name in ("train", "valid", "test"):
        if name in meta["files"]:
            frames = read(meta["files"][name], ":")
            if disp:
                sets[name] = (
                    frames,
                    meta["use_stress"],
                    "DFT",
                    with_disp,
                    f", MACE + {_dispersion_label(disp)}",
                )
            else:
                sets[name] = (frames, meta["use_stress"], "REF", plain, "")
    for bench in cfg["evaluation"]["benchmark_files"]:
        if bench["includes_dispersion"] and not disp:
            raise ValueError(
                f"{bench['path']}: includes_dispersion, but no baseline was subtracted "
                "from the training data (data prepared without dispersion.subtract)"
            )
        f = bench["path"]
        frames = read(f, ":")
        for a in frames:  # accept either REF_* keys or a single-point calculator
            if "REF_energy" not in a.info and a.calc is not None:
                a.info["REF_energy"] = a.get_potential_energy()
                a.arrays["REF_forces"] = a.get_forces()
                try:
                    a.info["REF_stress"] = a.get_stress(voigt=True)
                except Exception:  # noqa: BLE001 -- no stress in the file
                    pass
        if bench["includes_dispersion"]:
            sets[f"benchmark_{Path(f).stem}"] = (
                frames,
                True,
                "REF",
                with_disp,
                f", MACE + {_dispersion_label(disp)}",
            )
        else:
            sets[f"benchmark_{Path(f).stem}"] = (frames, True, "REF", plain, "")

    wd = cfg["work_dir"]
    report: dict[str, dict] = {}
    for set_name, (frames, stress, ref, calcs, suffix) in sets.items():
        preds = {m: predict(c, frames, stress, ref) for m, c in calcs.items()}
        report[set_name] = {m: metrics(p) for m, p in preds.items()}
        _save_predictions(wd / "predictions" / f"{set_name}.npz", preds)
        plot_parity(
            preds,
            f"{cfg['name']} – {set_name} set ({len(frames)} configurations{suffix})",
            wd / "plots" / f"parity_{set_name}.png",
        )

    lines = []
    for set_name, res in report.items():
        lines.append(f"\n== {set_name} ==")
        keys = sorted({k for r in res.values() for k in r})
        lines.append(f"{'metric':26s}" + "".join(f"{m:>14s}" for m in res))
        for k in keys:
            lines.append(
                f"{k:26s}"
                + "".join(f"{res[m].get(k, float('nan')):14.3f}" for m in res)
            )
    text = "\n".join(lines)
    print(text)
    (wd / "evaluation.txt").write_text(text + "\n")
    (wd / "evaluation.json").write_text(json.dumps(report, indent=2))
    log.info("Parity plots written to %s", wd / "plots")
    return report


# ----------------------------------------------------------------------------
# leave-one-OUTCAR-out cross-validation
# ----------------------------------------------------------------------------
def cross_validate(cfg: dict, dry_run: bool = False) -> None:
    """Train one model per fold, each holding out one OUTCAR as the test set.

    OUTCARs marked ``split: train`` or ``split: valid`` are never held out and
    keep their role in every fold; all other OUTCARs take turns as the test
    set, the rest being split into train/valid as usual.  Finished folds
    (evaluation.json present) are skipped, so an interrupted run can be resumed.
    """
    loaded = read_all_outcars(cfg)
    outcars = cfg["data"]["outcars"]
    folds = [i for i, e in enumerate(outcars) if e["split"] in ("auto", "test")]
    if len(folds) < 2:
        raise ValueError(
            "Cross-validation needs at least 2 OUTCARs not marked split: train/valid"
        )

    cv_dir = cfg["work_dir"] / "cv"
    results = []
    for k, held in enumerate(folds):
        fold_cfg = deepcopy(cfg)
        fold_cfg["name"] = f"{cfg['name']}_fold{k}"
        fold_cfg["work_dir"] = cv_dir / f"fold{k}"
        fold_cfg["work_dir"].mkdir(parents=True, exist_ok=True)
        for i, entry in enumerate(fold_cfg["data"]["outcars"]):
            if i == held:
                entry["split"] = "test"
            elif entry["split"] == "test":
                entry["split"] = "auto"
        held_path = str(outcars[held]["path"])
        if outcars[held]["index"] != ":":
            held_path += f"[{outcars[held]['index']}]"
        log.info("===== CV fold %d/%d: test = %s =====", k + 1, len(folds), held_path)

        eval_file = fold_cfg["work_dir"] / "evaluation.json"
        if eval_file.exists() and not dry_run:
            log.info("Fold %d already evaluated, skipping", k)
            report = json.loads(eval_file.read_text())
        else:
            meta = prepare_data(fold_cfg, loaded)
            train(fold_cfg, meta, dry_run=dry_run)
            if dry_run:
                continue
            report = evaluate(fold_cfg, meta, extract_ft_model(fold_cfg, meta))
        results.append(
            {
                "fold": k,
                "test_outcar": held_path,
                "n_test": len(loaded[0][held]),
                "test": report["test"],
            }
        )

    if not dry_run:
        write_cv_summary(cfg, results)


def write_cv_summary(cfg: dict, results: list[dict]) -> None:
    models = list(results[0]["test"])
    metric_names = sorted({k for r in results for m in models for k in r["test"][m]})
    lines = [
        "Leave-one-OUTCAR-out cross-validation (errors on the held-out OUTCAR)",
        "",
    ]
    for metric in metric_names:
        lines.append(f"== {metric} ==")
        lines.append(
            f"{'fold':>4s}  {'n':>4s}"
            + "".join(f"{m:>14s}" for m in models)
            + "  test OUTCAR"
        )
        for r in results:
            vals = "".join(
                f"{r['test'][m].get(metric, float('nan')):14.3f}" for m in models
            )
            lines.append(f"{r['fold']:4d}  {r['n_test']:4d}{vals}  {r['test_outcar']}")
        for label, fn in (("mean", np.nanmean), ("std", np.nanstd)):
            vals = "".join(
                f"{fn([r['test'][m].get(metric, np.nan) for r in results]):14.3f}"
                for m in models
            )
            lines.append(f"{label:>10s}{vals}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (cfg["work_dir"] / "cv_summary.txt").write_text(text)
    (cfg["work_dir"] / "cv_summary.json").write_text(json.dumps(results, indent=2))

    # parity plot of all held-out predictions pooled over the folds
    pooled: dict[str, dict[str, list]] = {}
    for r in results:
        pred_file = (
            cfg["work_dir"] / "cv" / f"fold{r['fold']}" / "predictions" / "test.npz"
        )
        if not pred_file.exists():
            continue
        for model, p in load_predictions(pred_file).items():
            for k, v in p.items():
                pooled.setdefault(model, {}).setdefault(k, []).append(v)
    if pooled:
        merged = {
            m: {k: np.concatenate(v) for k, v in p.items()} for m, p in pooled.items()
        }
        plot_parity(
            merged,
            f"{cfg['name']} – leave-one-OUTCAR-out CV, held-out data of {len(results)} folds",
            cfg["work_dir"] / "plots" / "parity_cv.png",
        )


# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("settings", type=Path, help="settings.yaml")
    parser.add_argument(
        "--stage", choices=["all", "prepare", "train", "evaluate"], default="all"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="prepare data and print the training command only",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="leave-one-OUTCAR-out cross-validation (one training per OUTCAR)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cfg = load_settings(args.settings)
    run(cfg, stage=args.stage, dry_run=args.dry_run, cv=args.cv)


def load_meta(meta_file: Path) -> dict:
    """Read ``data/meta.json`` written by the prepare stage.

    The data files are recorded with absolute paths. When the run directory was
    copied or moved since (e.g. prepared on one machine, trained on another), a
    recorded path that no longer exists is replaced by the file of the same name
    next to ``meta.json``.
    """
    if not meta_file.is_file():
        raise FileNotFoundError(
            f"{meta_file} not found: run the prepare stage first (--stage prepare)"
        )
    meta = json.loads(meta_file.read_text())
    for key, recorded in meta["files"].items():
        local = meta_file.parent / Path(recorded).name
        if not Path(recorded).is_file() and local.is_file():
            meta["files"][key] = str(local)
            log.info("Data file %s moved: using %s", recorded, local)
    return meta


def run(
    cfg: dict, stage: str = "all", dry_run: bool = False, cv: bool = False
) -> Path | None:
    """Run the requested stage(s) on normalised settings; returns the fine-tuned model
    path when the evaluate stage ran."""
    cfg["work_dir"].mkdir(parents=True, exist_ok=True)
    if cv:
        cross_validate(cfg, dry_run=dry_run)
        return None
    meta_file = cfg["work_dir"] / "data" / "meta.json"

    if stage in ("all", "prepare") or dry_run:
        meta = prepare_data(cfg)
    else:
        meta = load_meta(meta_file)

    if stage in ("all", "train") or dry_run:
        train(cfg, meta, dry_run=dry_run)
    if dry_run:
        return None

    if stage in ("all", "evaluate"):
        ft_model = extract_ft_model(cfg, meta)
        log.info("Fine-tuned single-head model: %s", ft_model)
        evaluate(cfg, meta, ft_model)
        return ft_model
    return None


if __name__ == "__main__":
    main()
