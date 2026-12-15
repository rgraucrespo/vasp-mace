import io
import os
import re
import warnings
import logging
from contextlib import redirect_stdout, redirect_stderr
from typing import Any, Mapping, Optional, Tuple

# vasp_mace/mace_loader.py


# IVDW -> torch-dftd D3 damping name. None means "no dispersion".
_IVDW_DAMPING = {0: None, 11: "zero", 12: "bj"}

# IVDW value selecting DFT-D4 (VASP >= 6.2), provided by the dftd4 backend.
_IVDW_D4 = 13

# xc functional passed to torch-dftd. Hardcoded to PBE: vasp-mace MACE models
# are trained against PBE references, and exposing this as an INCAR tag would
# invite mismatches with the underlying potential.
_D3_XC = "pbe"

# DFT-D4 functional, fixed to PBE for the same reason as D3.
_D4_METHOD = "pbe"


_UNSET_VAR = re.compile(r"\$(\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)")


def expand_path(
    value: str, base_dir: str, env: Optional[Mapping[str, str]] = None, what: str = ""
) -> str:
    """Expand ``~`` and ``$VAR``/``${VAR}`` in ``value`` and make it absolute.

    A relative path is taken relative to ``base_dir``. ``what`` names the
    setting in the error raised for an unset variable.
    """
    env = os.environ if env is None else env
    path = value
    if path == "~" or path.startswith("~/"):
        path = (env.get("HOME") or os.path.expanduser("~")) + path[1:]
    elif path.startswith("~"):  # ~user/...
        path = os.path.expanduser(path)

    def _sub(m: "re.Match[str]") -> str:
        name = m.group(1).strip("{}")
        if name not in env:
            raise ValueError(
                f"{what or value} uses the environment variable ${name}, "
                "which is not set."
            )
        return env[name]

    path = _UNSET_VAR.sub(_sub, path)
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return os.path.normpath(os.path.abspath(path))


def foundation_names() -> frozenset:
    """Foundation-model names known to the installed mace-torch (``mace_mp`` names)."""
    try:
        from mace.calculators.foundations_models import mace_mp_urls
    except ImportError:
        return frozenset()
    return frozenset(mace_mp_urls)


def is_foundation_name(value: str) -> bool:
    """True if ``value`` is a mace-torch foundation-model name, e.g. ``medium-mpa-0``.

    Values that look like paths (containing ``/`` or ending in ``.model``) are
    never names, so ordinary paths do not need mace-torch to be imported.
    """
    if not value or "/" in value or value.endswith(".model"):
        return False
    return value in foundation_names()


def foundation_checkpoint(name: str) -> str:
    """Local checkpoint file of foundation model ``name``.

    Uses mace-torch's cache (``~/.cache/mace``), downloading the file only if it
    is not there yet.

    Raises
    ------
    RuntimeError
        If the file is not cached and cannot be downloaded (e.g. no internet
        access on an HPC compute node).
    """
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    buf = io.StringIO()
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            path = download_mace_mp_checkpoint(name)
    except Exception as exc:
        raise RuntimeError(
            f"ML_MODEL = {name}: could not get the foundation model ({exc}). "
            "It is downloaded on first use, which needs internet access; on a "
            "machine without it, give ML_MODEL the path to the .model file."
        ) from exc
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"ML_MODEL = {name}: checkpoint not found ({path}).")
    # report the real file (cache entries may be symlinks to a shared model folder)
    return os.path.realpath(path)


def resolve_model_path(
    cli_model: Optional[str],
    incar_model: Optional[str],
    incar_dir: str = ".",
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[str, str]:
    """Choose the MACE model file for a run.

    Precedence: the ``--model`` command-line option, then the INCAR tag
    ``ML_MODEL``, then the ``MACE_MODEL_PATH`` environment variable.

    ``ML_MODEL`` may also be a mace-torch foundation-model name such as
    ``medium-mpa-0`` (see :func:`is_foundation_name`); it is then resolved to
    the cached checkpoint file. Otherwise it is a path: it may use ``~`` and ``$VARS``; a relative path is taken relative
    to ``incar_dir`` (the directory holding the INCAR). The resolved
    ``ML_MODEL`` path is absolute and must exist.

    Parameters
    ----------
    cli_model
        Value of ``--model``, or ``None`` if not given.
    incar_model
        Value of ``ML_MODEL`` (quotes already removed), or ``None`` if not set.
    incar_dir
        Directory of the INCAR, for relative ``ML_MODEL`` paths.
    env
        Environment to read ``MACE_MODEL_PATH`` and ``$VARS`` from; defaults to
        ``os.environ``.

    Returns
    -------
    tuple
        ``(model_path, source)``, where ``source`` is ``"--model"``,
        ``"INCAR ML_MODEL"`` (``"INCAR ML_MODEL = <name>"`` for a foundation
        name) or ``"MACE_MODEL_PATH"``.

    Raises
    ------
    ValueError
        If no model is specified anywhere, or ``ML_MODEL`` uses an environment
        variable that is not set.
    FileNotFoundError
        If the ``ML_MODEL`` file does not exist.
    """
    env = os.environ if env is None else env
    if cli_model:
        return cli_model, "--model"

    if incar_model:
        if is_foundation_name(incar_model):
            return (
                foundation_checkpoint(incar_model),
                f"INCAR ML_MODEL = {incar_model}",
            )
        path = expand_path(incar_model, incar_dir, env, f"ML_MODEL = {incar_model}")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"ML_MODEL = {incar_model}: model file not found ({path})."
            )
        return path, "INCAR ML_MODEL"

    env_model = env.get("MACE_MODEL_PATH")
    if env_model:
        return env_model, "MACE_MODEL_PATH"

    raise ValueError(
        "no MACE model specified. Set ML_MODEL = /path/to/your.model in the "
        "INCAR, pass --model /path/to/your.model, or set the MACE_MODEL_PATH "
        "environment variable. See the 'Model checkpoint' section of the "
        "README for how to download one."
    )


def _silenced_import_mace() -> Any:
    # Import MACECalculator with stdout/stderr and warnings silenced
    buf = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with redirect_stdout(buf), redirect_stderr(buf):
            from mace.calculators.mace import MACECalculator
    return MACECalculator


def load_calc(
    model_path: str,
    device: str = "auto",
    dtype: str = "auto",
    ivdw: int = 0,
    lsol: bool = False,
    tau: float = 0.525,
    eb_k: float = 78.4,
    model_baseline: bool = True,
) -> Tuple[Any, str, str]:
    """Load a MACE calculator with device and dtype resolution.

    When ``ivdw`` selects a DFT-D3 flavor, the returned object is an
    ``ase.calculators.mixing.SumCalculator`` wrapping the MACE calculator and
    a ``torch_dftd.TorchDFTD3Calculator`` (xc=PBE, cutoff=40 Bohr). Passing
    ``dispersion=True`` directly into ``MACECalculator`` is a silent no-op in
    mace-torch 0.3.x — the kwarg is swallowed by ``Calculator.__init__`` — so
    D3 must be added on top.

    Parameters
    ----------
    model_path
        Path to a MACE ``.model`` checkpoint.
    device
        Requested execution device: ``"auto"``, ``"cpu"``, ``"cuda"``, or
        ``"mps"``. ``"auto"`` prefers CUDA, then MPS, then CPU.
    dtype
        Requested floating-point dtype: ``"auto"``, ``"float32"``, or
        ``"float64"``. ``"auto"`` uses ``float64`` on CPU and ``float32`` on
        accelerator devices.
    ivdw
        IVDW selector: ``0`` disables dispersion, ``11`` adds D3 with
        zero-damping, ``12`` adds D3 with Becke-Johnson damping, and ``13``
        adds DFT-D4 via the ``dftd4`` backend (periodic, xc=PBE). Other values
        are rejected by ``parse_incar`` upstream.
    lsol
        When true, add the implicit-solvation term (``SolvationCalculator``:
        nonpolar SASA + polar Generalized-Born) on top of MACE (and any
        dispersion). Slab/cluster only; dense 3D bulk is rejected at evaluation
        time.
    tau
        Solvation surface tension in meV/Angstrom^2 (used only when ``lsol``).
    eb_k
        Solvent dielectric for the polar GB term (used only when ``lsol``).
    model_baseline
        When true (default) and the model has a ``<model>.dispersion.json``
        sidecar (written when a model is fine-tuned on DFT minus a D3/D4
        baseline), add exactly that baseline instead of the ``ivdw`` one.
        ``ivdw`` must then be ``0`` or name the same method and damping.
        Pass ``False`` to get the bare MACE calculator (heat-flux backend).

    Returns
    -------
    tuple
        ``(calculator, resolved_device, resolved_dtype)``. The calculator is an
        ASE-compatible MACE calculator instance.

    Raises
    ------
    FileNotFoundError
        If ``model_path`` does not exist.
    ValueError
        If the model's dispersion sidecar is invalid or conflicts with ``ivdw``.
    """
    if ivdw not in _IVDW_DAMPING and ivdw != _IVDW_D4:
        raise ValueError(
            f"load_calc: IVDW={ivdw} is not supported; expected one of "
            f"{sorted(_IVDW_DAMPING) + [_IVDW_D4]}."
        )
    damping = _IVDW_DAMPING.get(ivdw)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"MACE model file not found: {model_path}")

    baseline = None
    if model_baseline:
        from .dispersion import check_ivdw, load_baseline

        baseline = load_baseline(model_path)
        if baseline is not None:
            check_ivdw(ivdw, baseline, model_path)

    import torch

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if dtype == "auto":
        dtype = "float64" if device == "cpu" else "float32"

    # hush third-party loggers as an extra guard
    for name in ("cuequivariance", "cuequivariance_torch", "e3nn", "mace"):
        logging.getLogger(name).setLevel(logging.ERROR)

    MACECalculator = _silenced_import_mace()

    def _build_mace(dev, dt):
        buf = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with redirect_stdout(buf), redirect_stderr(buf):
                return MACECalculator(
                    model_paths=[model_path],
                    device=dev,
                    default_dtype=dt,
                )

    def _build_calc(dev, dt):
        mace_calc = _build_mace(dev, dt)
        extras = []
        if baseline is not None:
            from .dispersion import make_dispersion_calc

            extras.append(make_dispersion_calc(baseline, dev))
        elif ivdw == _IVDW_D4:
            extras.append(_make_d4_calc())
        elif damping is not None:
            extras.append(_make_d3_calc(dev, dt, damping))
        if lsol:
            extras.append(_make_solvation_calc(tau, eb_k))
        if not extras:
            return mace_calc
        from ase.calculators.mixing import SumCalculator

        return SumCalculator([mace_calc, *extras])

    if device in ("cuda", "mps"):
        try:
            calc = _build_calc(device, dtype)
        except Exception as e:
            print(
                f"[warning] {device.upper()} device failed ({e}); falling back to CPU/float64."
            )
            device = "cpu"
            dtype = "float64"
            calc = _build_calc(device, dtype)
    else:
        calc = _build_calc(device, dtype)

    return calc, device, dtype


def _make_d3_calc(device: str, dtype: str, damping: str) -> Any:
    """Return a ``TorchDFTD3Calculator`` (xc=PBE, cutoff=40 Bohr)."""
    try:
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    except ImportError as exc:
        raise RuntimeError(
            "IVDW>0 requires the optional torch-dftd package. Install it with "
            "`pip install torch-dftd` (see https://github.com/pfnet-research/torch-dftd)."
        ) from exc
    from ase.units import Bohr
    import torch

    torch_dtype = torch.float64 if dtype == "float64" else torch.float32
    # 40 Bohr cutoff matches mace_mp()'s default; xc is fixed to PBE.
    return TorchDFTD3Calculator(
        device=device,
        damping=damping,
        dtype=torch_dtype,
        xc=_D3_XC,
        cutoff=40.0 * Bohr,
    )


def _make_d4_calc() -> Any:
    """Return a ``dftd4.ase.DFTD4`` calculator (xc=PBE, periodic-capable).

    DFT-D4 (``IVDW=13``) is provided by the Fortran-backed ``dftd4`` package,
    which supports periodic (3D bulk) systems and returns energy, forces, and
    stress. Unlike the torch D3 backend it runs on CPU and needs no device or
    dtype.
    """
    try:
        from dftd4.ase import DFTD4
    except ImportError as exc:
        raise RuntimeError(
            "IVDW=13 (DFT-D4) requires the optional dftd4 package. Install it "
            "with `pip install dftd4` (see requirements/dftd4.txt)."
        ) from exc

    return DFTD4(method=_D4_METHOD)


def _make_solvation_calc(tau: float, eb_k: Optional[float]) -> Any:
    """Return a ``SolvationCalculator`` (nonpolar SASA + optional polar GB).

    ``EB_K <= 1`` means "no dielectric contrast", i.e. the polar Generalized-Born
    term is disabled. Collapse it to ``None`` here so the calculator truly skips
    the polar branch: otherwise it would still call ``eeq_charges`` (which
    hard-requires the optional ``dftd4`` package) only to multiply the result by
    a zero prefactor, breaking nonpolar-only solvation on installs without
    ``dftd4``.
    """
    from .solvation import SolvationCalculator

    if eb_k is not None and eb_k <= 1.0:
        eb_k = None
    return SolvationCalculator(tau=tau, eb_k=eb_k)


def _wrap_with_d3(mace_calc: Any, device: str, dtype: str, damping: str) -> Any:
    """Return ``SumCalculator([mace_calc, TorchDFTD3Calculator(...)])``."""
    from ase.calculators.mixing import SumCalculator

    return SumCalculator([mace_calc, _make_d3_calc(device, dtype, damping)])


def _wrap_with_d4(mace_calc: Any) -> Any:
    """Return ``SumCalculator([mace_calc, DFTD4(method="pbe")])``."""
    from ase.calculators.mixing import SumCalculator

    return SumCalculator([mace_calc, _make_d4_calc()])
