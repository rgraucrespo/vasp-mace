"""Fine-tuning from the INCAR: ``ML_FINETUNE = .TRUE.`` plus an ``ML_OUTCARS`` file.

This module turns the INCAR tags and the ``ML_OUTCARS`` list into the settings
of the fine-tuning tool (:mod:`vasp_mace.tuna`, the same settings its YAML
files hold) and runs it. All training, evaluation and output logic lives in
:mod:`vasp_mace.tuna`; only the translation from INCAR/``ML_OUTCARS`` is here.

Rules (user guide: README "Fine-tuning (ML_FINETUNE)" and FINETUNING.md):

* ``ML_MODEL`` is the starting model: a foundation name (recommended, it also
  selects the replay data) or a path.
* ``IVDW`` is the dispersion production will add. That baseline is subtracted
  from the labels, whatever method produced them, and stored with the model.
* Whole OUTCARs are split into train/valid/test (``by_file``) unless there are
  too few of them.
* ``ML_FT_SETTINGS`` names a YAML in the tool's format for everything else;
  INCAR tags override it.
"""

import glob
import os
import re
import shlex
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .incar import _get_float, _get_int, _unquote
from .mace_loader import expand_path
from .types_ import IncarConfig

DATA_FILE = "ML_OUTCARS"
SETTINGS_OUT = "finetune_settings.yaml"

# INCAR tags of the fine-tuning route (besides ML_FINETUNE, ML_MODEL, IVDW, RANDOM_SEED).
FT_TAGS = (
    "ML_FT_NAME",
    "ML_FT_EPOCHS",
    "ML_FT_EWEIGHT",
    "ML_FT_BATCH",
    "ML_FT_REPLAY",
    "ML_FT_REPLAY_WEIGHT",
    "ML_FT_REPLAY_SAMPLES",
    "ML_FT_SETTINGS",
)

# Calculation tags that have no meaning in a fine-tuning run (reported once).
CALC_TAGS = (
    "IBRION",
    "NSW",
    "ISIF",
    "EDIFFG",
    "PSTRESS",
    "POTIM",
    "TEBEG",
    "TEEND",
    "MDALGO",
    "SMASS",
    "ANDERSEN_PROB",
    "LANGEVIN_GAMMA",
    "LANGEVIN_GAMMA_L",
    "PMASS",
    "NBLOCK",
    "NFREE",
    "IMAGES",
    "SPRING",
    "LCLIMB",
    "LSOL",
    "TAU",
    "EB_K",
    "ML_LHEAT",
    "ML_HEAT_INTERVAL",
)

REPLAY_KEYWORDS = ("auto", "mp", "omat", "matpes_pbe", "matpes_r2scan")

# IVDW -> (method, damping) of the baseline it stands for
IVDW_BASELINE = {11: ("d3", "zero"), 12: ("d3", "bj"), 13: ("d4", None)}

# per-line ML_OUTCARS option -> tool setting of an OUTCAR entry
LINE_OPTIONS = {
    "split": "split",
    "weight": "weight",
    "eweight": "energy_weight",
    "label": "config_type",
    "frames": "index",
}

# an integer, or a slice start:stop[:step] with optional (possibly negative) integers
_FRAMES_OK = re.compile(r"^(-?\d+|-?\d*:-?\d*(:-?\d*)?)$")
_NAME_OK = re.compile(r"^[A-Za-z0-9._+-]+$")
_GLOB_CHARS = set("*?[")

Message = Tuple[str, str]  # ("note" | "warn", text)


# ---------------------------------------------------------------------------
# ML_OUTCARS
# ---------------------------------------------------------------------------


def read_ml_outcars(
    path: str, env: Optional[Mapping[str, str]] = None
) -> List[Dict[str, Any]]:
    """Read an ``ML_OUTCARS`` file into the tool's per-OUTCAR entries.

    Each non-empty line is ``path [key=value ...]``; ``#`` and ``!`` start a
    comment and quotes protect spaces. Paths are relative to the file's
    directory and may use ``~``, ``$VAR`` and globs; a directory means
    ``<dir>/OUTCAR``. Options: ``split=``, ``weight=``, ``eweight=``,
    ``label=``, ``frames=`` (an ASE index such as ``-1`` or ``::5``).

    Raises
    ------
    FileNotFoundError
        If the file, or an OUTCAR it lists, does not exist.
    ValueError
        For a malformed line, an unknown option or an empty list.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{DATA_FILE} not found ({os.path.abspath(path)}). With ML_FINETUNE = "
            f".TRUE., list the OUTCARs to fine-tune on in {DATA_FILE}, one per line."
        )
    base = os.path.dirname(os.path.abspath(path))
    entries: List[Dict[str, Any]] = []
    with open(path) as fh:
        lines = fh.read().splitlines()
    for lineno, line in enumerate(lines, start=1):
        where = f"{DATA_FILE} line {lineno}"
        lexer = shlex.shlex(line, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = "#!"
        try:
            tokens = list(lexer)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if not tokens:
            continue
        options = _line_options(tokens[1:], where)
        for outcar in _expand_outcar_path(tokens[0], base, env, where):
            entries.append({"path": outcar, **options})
    if not entries:
        raise ValueError(f"{DATA_FILE} lists no OUTCARs.")
    return entries


def _line_options(tokens: List[str], where: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tok in tokens:
        key, sep, val = tok.partition("=")
        key = key.strip().lower()
        if not sep or not val.strip():
            raise ValueError(f"{where}: expected key=value, got {tok!r}")
        if key not in LINE_OPTIONS:
            raise ValueError(
                f"{where}: unknown option {key!r} "
                f"(allowed: {', '.join(sorted(LINE_OPTIONS))})"
            )
        if LINE_OPTIONS[key] in out:
            raise ValueError(f"{where}: option {key!r} given twice")
        val = val.strip()
        if key == "split":
            val = val.lower()
            if val not in ("auto", "train", "valid", "test"):
                raise ValueError(f"{where}: split must be auto, train, valid or test")
        elif key in ("weight", "eweight"):
            try:
                val = float(val.replace("D", "E").replace("d", "e"))
            except ValueError as exc:
                raise ValueError(f"{where}: {key} must be a number") from exc
            if not val >= 0.0:
                raise ValueError(f"{where}: {key} must be >= 0")
        elif key == "frames":
            if not _FRAMES_OK.match(val):
                raise ValueError(
                    f"{where}: frames must be an ASE index such as -1, ::5 or "
                    f"0:500, got {val!r}"
                )
        out[LINE_OPTIONS[key]] = val
    return out


def _expand_outcar_path(
    value: str, base: str, env: Optional[Mapping[str, str]], where: str
) -> List[str]:
    path = expand_path(value, base, env, f"{where} ({value})")
    if _GLOB_CHARS & set(path):
        matches = sorted(glob.glob(path))
        if not matches:
            raise FileNotFoundError(f"{where}: {value} matches no files")
    else:
        matches = [path]
    out = []
    for p in matches:
        if os.path.isdir(p):
            p = os.path.join(p, "OUTCAR")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{where}: OUTCAR not found ({p})")
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# dispersion in the OUTCARs
# ---------------------------------------------------------------------------

_LUSE_VDW = re.compile(r"^\s*LUSE_VDW\s*=\s*\.?T", re.IGNORECASE | re.MULTILINE)


def outcar_dispersion(path: str) -> Optional[str]:
    """Dispersion setup an OUTCAR was computed with, as a short label.

    ``"IVDW=<n>"`` for VASP's pairwise corrections, ``"vdW-DF"`` for a
    non-local functional (``LUSE_VDW``), ``None`` for neither (which includes
    e.g. RPA or plain GGA).
    """
    from .tuna import _vasp_dispersion_setup

    setup = _vasp_dispersion_setup(Path(path))
    if setup is not None:
        return f"IVDW={setup['IVDW']}"
    with open(path, errors="replace") as fh:
        head = fh.read(2_000_000)  # the INCAR echo / parameter block is at the top
    if _LUSE_VDW.search(head):
        return "vdW-DF"
    return None


def _dispersion_settings(
    ivdw: int,
    outcars: List[Dict[str, Any]],
    yaml_disp: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Message]]:
    """The tool's ``dispersion`` block for the INCAR route (FINETUNING.md, "Dispersion")."""
    msgs: List[Message] = []
    setups = {e["path"]: outcar_dispersion(e["path"]) for e in outcars}
    kinds = set(setups.values())
    if len(kinds) > 1:
        listing = "\n".join(f"  {p}: {s or 'no dispersion'}" for p, s in setups.items())
        raise ValueError(
            "The OUTCARs were computed with different dispersion setups, so the "
            "training labels mix levels of theory:\n" + listing
        )
    labels_disp = next(iter(kinds))

    want_subtract = ivdw > 0
    method, damping = IVDW_BASELINE.get(ivdw, (None, None))
    for key, value in (("subtract", want_subtract), ("method", method)):
        if key in yaml_disp and yaml_disp[key] != value and want_subtract:
            raise ValueError(
                f"ML_FT_SETTINGS: dispersion.{key} = {yaml_disp[key]!r} disagrees "
                f"with IVDW = {ivdw}, which sets the baseline production will add."
            )
    if not want_subtract and yaml_disp.get("subtract"):
        raise ValueError(
            "ML_FT_SETTINGS: dispersion.subtract = true needs IVDW = 11, 12 or 13 "
            "in the INCAR (the baseline production will add)."
        )
    if method == "d3" and "damping" in yaml_disp and yaml_disp["damping"] != damping:
        raise ValueError(
            f"ML_FT_SETTINGS: dispersion.damping = {yaml_disp['damping']!r} "
            f"disagrees with IVDW = {ivdw} ({damping})."
        )

    disp = deepcopy(yaml_disp)
    if not want_subtract:
        disp["subtract"] = False
        if labels_disp is not None:
            msgs.append(
                (
                    "warn",
                    f"The OUTCARs include dispersion ({labels_disp}) but IVDW = 0: "
                    "MACE has to learn it itself, a poor target (longer-ranged than "
                    "MACE's ~12 Å receptive field, and at odds with the "
                    "dispersion-free replay data). Set IVDW to the D3/D4 you will "
                    "use in production to subtract it as a baseline.",
                )
            )
        return disp, msgs

    disp["subtract"] = True
    disp["method"] = method
    if damping:
        disp["damping"] = damping
    same = labels_disp == f"IVDW={ivdw}"
    yaml_from_vasp = str(disp.get("from_vasp", "")).lower()
    if yaml_from_vasp == "false":
        disp["from_vasp"] = "false"
    elif yaml_from_vasp in ("true", "auto") and not same:
        raise ValueError(
            f"ML_FT_SETTINGS: dispersion.from_vasp = {yaml_from_vasp} needs OUTCARs "
            f"computed with IVDW = {ivdw}; they report {labels_disp or 'none'}."
        )
    else:
        disp["from_vasp"] = "true" if same else "false"

    label = {11: "D3(0)", 12: "D3(BJ)", 13: "D4"}[ivdw]
    if labels_disp is None:
        msgs.append(
            (
                "note",
                f"IVDW = {ivdw}: subtracting a {label} baseline from labels without "
                f"dispersion, so MACE + {label} will reproduce these labels (the "
                f"baseline is part of them, not added on top). For DFT + {label} "
                f"instead, fine-tune with IVDW = 0 and set IVDW only in production.",
            )
        )
    elif not same:
        msgs.append(
            (
                "note",
                f"IVDW = {ivdw}: subtracting a {label} baseline (default parameters) "
                f"from labels computed with {labels_disp}; MACE learns the "
                f"difference.",
            )
        )
    elif disp["from_vasp"] == "true":
        msgs.append(
            (
                "note",
                f"IVDW = {ivdw}: subtracting the OUTCARs' own {label} (VASP's "
                f"parameters and cutoffs), so MACE learns the bare functional.",
            )
        )
    return disp, msgs


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    if not isinstance(user, dict):
        raise ValueError(f"ML_FT_SETTINGS ({path}): expected a mapping of settings")
    for keys in (("data", "outcars"), ("foundation", "model"), ("work_dir",)):
        node: Any = user
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and keys[-1] in node:
            where = {
                "outcars": f"the OUTCARs are listed in {DATA_FILE}",
                "model": "the starting model is ML_MODEL",
                "work_dir": "the run directory is the work directory",
            }[keys[-1]]
            raise ValueError(
                f"ML_FT_SETTINGS ({path}): remove {'.'.join(keys)}; in the INCAR "
                f"route {where}."
            )
    # paths inside the YAML are relative to the YAML file, not the INCAR
    base = os.path.dirname(os.path.abspath(path))
    replay = user.get("replay")
    if isinstance(replay, dict) and isinstance(replay.get("data"), str):
        if replay["data"] not in REPLAY_KEYWORDS:
            replay["data"] = expand_path(replay["data"], base)
    evaluation = user.get("evaluation")
    if isinstance(evaluation, dict):
        bench = []
        for entry in evaluation.get("benchmark_files") or []:
            if isinstance(entry, str):
                entry = {"path": entry}
            entry = dict(entry)
            entry["path"] = expand_path(str(entry["path"]), base)
            bench.append(entry)
        evaluation["benchmark_files"] = bench
    return user


def _set(user: Dict[str, Any], section: str, key: str, value: Any) -> None:
    user.setdefault(section, {})[key] = value


def _resolve_device(device: str) -> Tuple[str, List[Message]]:
    if device != "auto":
        return device, []
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", []
    except ImportError:
        pass
    return "cpu", [
        ("warn", "No CUDA GPU found: training on the CPU will be very slow.")
    ]


def finetune_settings(
    cfg: IncarConfig,
    incar_dir: str,
    model_path: str,
    model_source: str,
    device: str = "auto",
    dtype: str = "auto",
    env: Optional[Mapping[str, str]] = None,
    reuse_prepared: bool = False,
) -> Tuple[Dict[str, Any], List[Message]]:
    """Build the fine-tuning tool's settings from the INCAR and ``ML_OUTCARS``.

    Parameters
    ----------
    cfg
        Parsed INCAR (``ML_FINETUNE`` true).
    incar_dir
        Directory of the INCAR: the run (work) directory, and the base of
        relative paths.
    model_path, model_source
        The starting model as resolved by
        :func:`vasp_mace.mace_loader.resolve_model_path`.
    device, dtype
        ``--device`` / ``--dtype`` from the command line.
    reuse_prepared
        Take the data and dispersion settings from the ``finetune_settings.yaml``
        of an earlier prepare stage instead of reading ``ML_OUTCARS`` and the
        OUTCARs (``--stage train`` / ``--stage evaluate``).

    Returns
    -------
    tuple
        ``(settings, messages)``: settings in the tool's YAML format (absolute
        paths), and ``("note"|"warn", text)`` messages to print.
    """
    from .dispersion import dispersion_file
    from .tuna import REPLAY_DATASETS

    raw = cfg.raw
    msgs: List[Message] = []
    incar_dir = os.path.abspath(incar_dir)

    unknown = sorted(k for k in raw if k.startswith("ML_FT_") and k not in FT_TAGS)
    if unknown:
        raise ValueError(
            f"Unknown fine-tuning tag(s) {', '.join(unknown)} "
            f"(allowed: {', '.join(FT_TAGS)})."
        )
    ignored = [k for k in CALC_TAGS if k in raw]
    if ignored:
        msgs.append(
            (
                "note",
                f"ML_FINETUNE = .TRUE.: ignoring calculation tag(s) "
                f"{', '.join(ignored)}.",
            )
        )

    # --- YAML for everything without a tag (lowest precedence) --------------
    user: Dict[str, Any] = {}
    if "ML_FT_SETTINGS" in raw:
        yaml_path = expand_path(
            _unquote(raw["ML_FT_SETTINGS"]), incar_dir, env, "ML_FT_SETTINGS"
        )
        if not os.path.isfile(yaml_path):
            raise FileNotFoundError(f"ML_FT_SETTINGS: file not found ({yaml_path})")
        user = _load_yaml(yaml_path)

    # --- name and work directory --------------------------------------------
    if "ML_FT_NAME" in raw:
        name = _unquote(raw["ML_FT_NAME"])
        if not _NAME_OK.match(name):
            raise ValueError(
                f"ML_FT_NAME = {name!r}: use letters, digits and . _ + - only."
            )
        user["name"] = name
    elif "name" not in user:
        user["name"] = (
            re.sub(r"[^A-Za-z0-9._+-]", "_", os.path.basename(incar_dir)) or "mace_ft"
        )
    user["work_dir"] = incar_dir

    # --- starting model ------------------------------------------------------
    if os.path.isfile(dispersion_file(model_path)):
        raise ValueError(
            f"{model_path} was itself fine-tuned with a dispersion baseline "
            "(.dispersion.json). Fine-tuning such a model again is not supported "
            "yet; start from a foundation model."
        )
    # A foundation *name* (only possible through ML_MODEL) is passed on as a name,
    # so MACE picks the matching replay data; anything else is a path.
    foundation_name = None
    if model_source.startswith("INCAR ML_MODEL = "):
        foundation_name = model_source[len("INCAR ML_MODEL = ") :]
    _set(user, "foundation", "model", foundation_name or model_path)

    # --- training tags --------------------------------------------------------
    if "ML_FT_EPOCHS" in raw:
        epochs = _get_int(raw, "ML_FT_EPOCHS", 100)
        if epochs < 1:
            raise ValueError(f"ML_FT_EPOCHS must be >= 1, got {epochs}")
        _set(user, "training", "max_num_epochs", epochs)
    if "ML_FT_EWEIGHT" in raw:
        ew = _get_float(raw, "ML_FT_EWEIGHT", 1.0)
        if ew < 0:
            raise ValueError(f"ML_FT_EWEIGHT must be >= 0, got {ew}")
        _set(user, "training", "energy_weight", ew)
    if "ML_FT_BATCH" in raw:
        batch = _get_int(raw, "ML_FT_BATCH", 4)
        if batch < 1:
            raise ValueError(f"ML_FT_BATCH must be >= 1, got {batch}")
        _set(user, "training", "batch_size", batch)
    if cfg.RANDOM_SEED is not None:
        user["seed"] = cfg.RANDOM_SEED

    # --- replay ---------------------------------------------------------------
    if "ML_FT_REPLAY" in raw:
        value = _unquote(raw["ML_FT_REPLAY"])
        if value.lower() == "none":
            _set(user, "replay", "enabled", False)
            msgs.append(
                (
                    "warn",
                    "ML_FT_REPLAY = none: plain fine-tuning without replay is "
                    "prone to catastrophic forgetting.",
                )
            )
        elif value.lower() in REPLAY_KEYWORDS:
            _set(user, "replay", "data", value.lower())
            _set(user, "replay", "enabled", True)
        else:
            replay_file = expand_path(value, incar_dir, env, "ML_FT_REPLAY")
            if not os.path.isfile(replay_file):
                raise FileNotFoundError(f"ML_FT_REPLAY: file not found ({replay_file})")
            _set(user, "replay", "data", replay_file)
            _set(user, "replay", "enabled", True)
    if "ML_FT_REPLAY_WEIGHT" in raw:
        rw = _get_float(raw, "ML_FT_REPLAY_WEIGHT", 1.0)
        if rw < 0:
            raise ValueError(f"ML_FT_REPLAY_WEIGHT must be >= 0, got {rw}")
        _set(user, "replay", "weight", rw)
    if "ML_FT_REPLAY_SAMPLES" in raw:
        ns = _get_int(raw, "ML_FT_REPLAY_SAMPLES", 10000)
        if ns < 1:
            raise ValueError(f"ML_FT_REPLAY_SAMPLES must be >= 1, got {ns}")
        _set(user, "replay", "num_samples", ns)
    replay = user.get("replay", {})
    if replay.get("enabled", True) and replay.get("data", "auto") == "auto":
        if foundation_name not in REPLAY_DATASETS:
            if foundation_name is None:
                why = "ML_MODEL is a file path"
            else:
                why = f"there is no known replay dataset for {foundation_name}"
            raise ValueError(
                f"{why}, so the replay data cannot be chosen automatically: use a "
                "foundation name (e.g. ML_MODEL = medium-mpa-0) or set ML_FT_REPLAY "
                "(mp, omat, matpes_pbe, matpes_r2scan, or a structure file)."
            )

    if reuse_prepared:
        # --stage train / evaluate: the data were prepared (and the OUTCARs read)
        # earlier, possibly on another machine; train and evaluate use only data/.
        prev = _prepared_settings(incar_dir)
        _check_prepared_dispersion(cfg.IVDW, prev.get("dispersion") or {})
        if "ML_FT_NAME" not in raw and prev.get("name"):
            user["name"] = prev["name"]  # also if the directory was renamed since
        user["data"] = prev["data"]
        user["dispersion"] = prev["dispersion"]
        msgs.append(
            (
                "note",
                f"Using the data prepared in data/ (OUTCARs listed in "
                f"{SETTINGS_OUT}); {DATA_FILE} and the OUTCARs are not read again.",
            )
        )
    else:
        _data_and_dispersion(user, cfg, incar_dir, env, msgs)

    # --- device / dtype ---------------------------------------------------------
    if device != "auto" or "device" not in user:
        user["device"], dev_msgs = _resolve_device(device)
        msgs.extend(dev_msgs)
    if dtype not in ("auto", user.get("default_dtype", "float64")):
        msgs.append(
            (
                "note",
                f"--dtype={dtype} ignored: fine-tuning runs in "
                f"{user.get('default_dtype', 'float64')}.",
            )
        )
    return user, msgs


def _prepared_settings(incar_dir: str) -> Dict[str, Any]:
    """The settings written by an earlier prepare stage in ``incar_dir``."""
    import yaml

    settings = os.path.join(incar_dir, SETTINGS_OUT)
    meta = os.path.join(incar_dir, "data", "meta.json")
    for path in (settings, meta):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} not found: --stage train and --stage evaluate use the data "
                "prepared in this directory, so run 'vasp-mace --stage prepare' first."
            )
    with open(settings) as fh:
        prev = yaml.safe_load(fh) or {}
    if not isinstance(prev.get("data"), dict) or "dispersion" not in prev:
        raise ValueError(
            f"{settings}: no data/dispersion settings; rerun --stage prepare."
        )
    return prev


def _check_prepared_dispersion(ivdw: int, prev: Dict[str, Any]) -> None:
    """IVDW must still name the baseline that was subtracted when preparing."""
    method, damping = IVDW_BASELINE.get(ivdw, (None, None))
    prepared = bool(prev.get("subtract"))
    same = prepared == (ivdw > 0) and (
        not prepared
        or (
            prev.get("method") == method
            and (method != "d3" or prev.get("damping") == damping)
        )
    )
    if not same:
        raise ValueError(
            f"IVDW = {ivdw}, but the data in data/ were prepared with a different "
            "dispersion baseline: rerun 'vasp-mace --stage prepare' after changing IVDW."
        )


def _data_and_dispersion(
    user: Dict[str, Any],
    cfg: IncarConfig,
    incar_dir: str,
    env: Optional[Mapping[str, str]],
    msgs: List[Message],
) -> None:
    """Fill ``user["data"]`` and ``user["dispersion"]`` from ML_OUTCARS and IVDW."""
    from .tuna import _split_counts

    outcars = read_ml_outcars(os.path.join(incar_dir, DATA_FILE), env)
    data = user.setdefault("data", {})
    data["outcars"] = outcars
    if "split" not in data:
        data["split"] = "by_file"
        auto = [e for e in outcars if e.get("split", "auto") == "auto"]
        fv = (
            0.0
            if any(e.get("split") == "valid" for e in outcars)
            else data.get("valid_fraction", 0.1)
        )
        ft = (
            0.0
            if any(e.get("split") == "test" for e in outcars)
            else data.get("test_fraction", 0.1)
        )
        if auto:
            try:
                _split_counts(len(auto), fv, ft)
            except ValueError:
                data["split"] = "random"
                msgs.append(
                    (
                        "warn",
                        f"Only {len(auto)} OUTCAR(s) to split into train/valid/test: "
                        "splitting frames at random instead of by file, so correlated "
                        "frames of one run can end up in both training and test. Add "
                        f"OUTCARs, list frames= ranges of one file on separate lines, "
                        f"or mark an entry split=test in {DATA_FILE}.",
                    )
                )

    # --- dispersion -------------------------------------------------------------
    disp, disp_msgs = _dispersion_settings(
        cfg.IVDW, outcars, user.get("dispersion", {})
    )
    user["dispersion"] = disp
    msgs.extend(disp_msgs)


def write_settings(user: Dict[str, Any], path: str) -> None:
    """Write resolved settings as a YAML usable with ``vasp-mace-tuna``."""
    import yaml

    header = (
        "# Settings resolved by vasp-mace from INCAR + ML_OUTCARS "
        "(ML_FINETUNE = .TRUE.).\n"
        "# Reproduce this run with: vasp-mace-tuna finetune_settings.yaml\n"
    )
    with open(path, "w") as fh:
        fh.write(header)
        yaml.safe_dump(user, fh, sort_keys=False, default_flow_style=False)


def run_finetune(
    cfg: IncarConfig,
    incar_dir: str,
    model_path: str,
    model_source: str,
    device: str = "auto",
    dtype: str = "auto",
    stage: str = "all",
    dry_run: bool = False,
    cv: bool = False,
) -> Optional[str]:
    """Fine-tune ``model_path`` as the INCAR and ``ML_OUTCARS`` describe.

    Returns the fine-tuned model's path when the evaluate stage ran.
    """
    import logging

    from . import tuna

    reuse = stage in ("train", "evaluate") and not dry_run and not cv
    user, msgs = finetune_settings(
        cfg,
        incar_dir,
        model_path,
        model_source,
        device=device,
        dtype=dtype,
        reuse_prepared=reuse,
    )
    for level, text in msgs:
        print(f"[{level}] {text}")

    settings = tuna.settings_from_dict(deepcopy(user), Path(incar_dir))
    out_model = settings["work_dir"] / f"{settings['name']}_finetuned.model"
    if stage == "all" and not dry_run and not cv and out_model.exists():
        raise FileExistsError(
            f"{out_model} already exists. Delete it or set a different ML_FT_NAME "
            "(single --stage runs and --cv are allowed)."
        )

    write_settings(user, os.path.join(incar_dir, SETTINGS_OUT))
    n = len(user["data"]["outcars"])
    source = "data/ (prepared earlier)" if reuse else DATA_FILE
    print(
        f"[info] Fine-tuning {user['foundation']['model']} on {n} OUTCAR(s) "
        f"from {source} -> {out_model.name} (settings: {SETTINGS_OUT})"
    )

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("mace_finetune").setLevel(logging.INFO)
    ft_model = tuna.run(settings, stage=stage, dry_run=dry_run, cv=cv)
    if ft_model is not None:
        rel = os.path.relpath(ft_model)
        print(f"[done] Fine-tuned model: {ft_model}")
        print(f"[done] Use it in production with: ML_MODEL = {rel}")
        return str(ft_model)
    if dry_run:
        print(
            "[done] Dry run: data in data/, training command in train_command.sh; "
            "nothing was trained."
        )
    return None
