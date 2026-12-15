"""Tests for the ML_MODEL INCAR tag and fine-tuned models' dispersion baselines.

The model is chosen by ``--model``, then ``ML_MODEL`` in the INCAR, then the
``MACE_MODEL_PATH`` environment variable. A model with a ``.dispersion.json``
sidecar (fine-tuned on DFT minus a D3/D4 baseline) gets exactly that baseline
added back. MACE itself is replaced by an EMT stub so no checkpoint is needed.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from vasp_mace.dispersion import (
    check_ivdw,
    dispersion_file,
    load_baseline,
)
from vasp_mace.incar import parse_incar
from vasp_mace.mace_loader import resolve_model_path

# The baseline ReBN models were fine-tuned with: VASP's D3(BJ) for PBE.
D3_BJ = {
    "method": "d3",
    "xc": "pbe",
    "damping": "bj",
    "cutoff": 50.2022,
    "cn_cutoff": 21.1671,
    "abc": False,
    "model": "d4",
    "three_body": True,
    "realspace_cutoff": {},
    "params": {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407},
}

POSCAR_CU2 = """\
Cu2
1.0
3.6 0.0 0.0
0.0 3.6 0.0
0.0 0.0 3.6
Cu
2
Cartesian
0.0 0.0 0.0
1.8 1.8 0.0
"""


def _torch_dftd_available() -> bool:
    try:
        import torch_dftd  # noqa: F401
    except ImportError:
        return False
    return True


def _write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text).lstrip())
    return path


class _FakeMACE:
    """Stands in for ``MACECalculator``: an EMT calculator with MACE's signature."""

    def __new__(cls, model_paths, device, default_dtype):
        from ase.calculators.emt import EMT

        calc = EMT()
        calc.fake_model_paths = model_paths
        return calc


def _fake_mace():
    return mock.patch(
        "vasp_mace.mace_loader._silenced_import_mace", return_value=_FakeMACE
    )


class MLModelIncarParsingTests(unittest.TestCase):
    def _parse(self, text: str):
        with tempfile.TemporaryDirectory() as td:
            return parse_incar(str(_write(Path(td) / "INCAR", text)))

    def test_absent_is_none(self) -> None:
        self.assertIsNone(self._parse("NSW = 0\n").ML_MODEL)

    def test_quotes_are_removed(self) -> None:
        cases = {
            'ML_MODEL = "~/mace/foundation/x.model"\n': "~/mace/foundation/x.model",
            "ML_MODEL = '/abs/x.model'\n": "/abs/x.model",
            "ML_MODEL = /abs/x.model\n": "/abs/x.model",
            'ML_MODEL = "/my models/x.model"   # comment\n': "/my models/x.model",
            "ml_model = $MACE_MODELS/x.model\n": "$MACE_MODELS/x.model",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self._parse(text).ML_MODEL, expected)

    def test_raw_keeps_the_written_value(self) -> None:
        cfg = self._parse('ML_MODEL = "/abs/x.model"\n')
        self.assertEqual(cfg.raw["ML_MODEL"], '"/abs/x.model"')

    def test_empty_value_is_rejected(self) -> None:
        for text in ("ML_MODEL =\n", 'ML_MODEL = ""\n'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "ML_MODEL is empty"):
                    self._parse(text)


class ResolveModelPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.model = self.tmp / "models" / "ft.model"
        self.model.parent.mkdir()
        self.model.write_bytes(b"")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_cli_wins_over_incar_and_env(self) -> None:
        env = {"MACE_MODEL_PATH": "/env/x.model"}
        self.assertEqual(
            resolve_model_path("/cli/x.model", str(self.model), str(self.tmp), env),
            ("/cli/x.model", "--model"),
        )

    def test_incar_wins_over_env(self) -> None:
        env = {"MACE_MODEL_PATH": "/env/x.model"}
        self.assertEqual(
            resolve_model_path(None, str(self.model), str(self.tmp), env),
            (str(self.model), "INCAR ML_MODEL"),
        )

    def test_env_is_the_fallback(self) -> None:
        env = {"MACE_MODEL_PATH": "/env/x.model"}
        self.assertEqual(
            resolve_model_path(None, None, str(self.tmp), env),
            ("/env/x.model", "MACE_MODEL_PATH"),
        )

    def test_nothing_set_names_all_three_sources(self) -> None:
        with self.assertRaisesRegex(ValueError, "ML_MODEL.*--model.*MACE_MODEL_PATH"):
            resolve_model_path(None, None, str(self.tmp), {})

    def test_tilde_and_variables_are_expanded(self) -> None:
        env = {"HOME": str(self.tmp), "MODELS": str(self.model.parent)}
        for value in ("~/models/ft.model", "$MODELS/ft.model", "${MODELS}/ft.model"):
            with self.subTest(value=value):
                path, _ = resolve_model_path(None, value, "/elsewhere", env)
                self.assertEqual(path, str(self.model))

    def test_relative_path_is_relative_to_the_incar_directory(self) -> None:
        path, _ = resolve_model_path(None, "models/ft.model", str(self.tmp), {})
        self.assertEqual(path, str(self.model))
        self.assertTrue(os.path.isabs(path))

    def test_unset_variable_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\$NO_SUCH_VAR.*not set"):
            resolve_model_path(None, "$NO_SUCH_VAR/ft.model", str(self.tmp), {})

    def test_missing_file_names_ml_model(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "ML_MODEL = missing.model"):
            resolve_model_path(None, "missing.model", str(self.tmp), {})

    def test_foundation_name_resolves_to_the_cached_file(self) -> None:
        names = frozenset({"medium-mpa-0", "small"})
        with (
            mock.patch("vasp_mace.mace_loader.foundation_names", return_value=names),
            mock.patch(
                "vasp_mace.mace_loader.foundation_checkpoint",
                return_value=str(self.model),
            ) as fetch,
        ):
            self.assertEqual(
                resolve_model_path(None, "medium-mpa-0", str(self.tmp), {}),
                (str(self.model), "INCAR ML_MODEL = medium-mpa-0"),
            )
            fetch.assert_called_once_with("medium-mpa-0")

    def test_path_like_values_are_never_names(self) -> None:
        from vasp_mace.mace_loader import is_foundation_name

        with mock.patch(
            "vasp_mace.mace_loader.foundation_names",
            side_effect=AssertionError("mace-torch should not be imported"),
        ):
            for value in ("models/ft.model", "./small", "x.model"):
                with self.subTest(value=value):
                    self.assertFalse(is_foundation_name(value))

    def test_unknown_name_is_a_missing_file(self) -> None:
        with mock.patch(
            "vasp_mace.mace_loader.foundation_names", return_value=frozenset({"small"})
        ):
            with self.assertRaisesRegex(FileNotFoundError, "ML_MODEL = mediumm"):
                resolve_model_path(None, "mediumm", str(self.tmp), {})

    def test_foundation_names_come_from_mace_torch(self) -> None:
        from vasp_mace.mace_loader import foundation_names

        try:
            import mace  # noqa: F401
        except ImportError:
            self.skipTest("mace-torch not installed")
        self.assertIn("medium-mpa-0", foundation_names())


class DispersionBaselineFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.model = Path(self._td.name) / "ReBN_final.model"
        self.model.write_bytes(b"")

    def tearDown(self) -> None:
        self._td.cleanup()

    def _sidecar(self, content) -> None:
        text = content if isinstance(content, str) else json.dumps(content)
        Path(dispersion_file(str(self.model))).write_text(text)

    def test_sidecar_name(self) -> None:
        self.assertEqual(
            dispersion_file("/m/ReBN_final.model"), "/m/ReBN_final.dispersion.json"
        )

    def test_no_sidecar_means_no_baseline(self) -> None:
        self.assertIsNone(load_baseline(str(self.model)))

    def test_reads_a_fine_tuner_sidecar(self) -> None:
        self._sidecar(D3_BJ)
        self.assertEqual(load_baseline(str(self.model)), D3_BJ)

    def test_invalid_sidecars_are_rejected(self) -> None:
        bad = {
            "not valid JSON": "{",
            "method must be": {**D3_BJ, "method": "d2"},
            "damping must be": {**D3_BJ, "damping": "nope"},
            "missing baseline setting": {"method": "d3", "xc": "pbe"},
            "unknown params": {**D3_BJ, "params": {"sr": 1.0}},
        }
        for message, content in bad.items():
            with self.subTest(message=message):
                self._sidecar(content)
                with self.assertRaisesRegex(ValueError, message):
                    load_baseline(str(self.model))

    def test_ivdw_zero_or_matching_is_accepted(self) -> None:
        check_ivdw(0, D3_BJ, str(self.model))
        check_ivdw(12, D3_BJ, str(self.model))
        check_ivdw(11, {**D3_BJ, "damping": "zero"}, str(self.model))
        check_ivdw(13, {**D3_BJ, "method": "d4"}, str(self.model))

    def test_conflicting_ivdw_is_rejected(self) -> None:
        for ivdw in (11, 13):
            with self.subTest(ivdw=ivdw):
                with self.assertRaisesRegex(
                    ValueError, f"IVDW={ivdw} conflicts with the D3\\(BJ\\)"
                ):
                    check_ivdw(ivdw, D3_BJ, str(self.model))

    def test_baseline_without_a_vasp_ivdw_only_accepts_zero(self) -> None:
        bjm = {**D3_BJ, "damping": "bjm", "params": {}}
        check_ivdw(0, bjm, str(self.model))
        with self.assertRaisesRegex(ValueError, "set IVDW = 0\\."):
            check_ivdw(12, bjm, str(self.model))


@unittest.skipUnless(_torch_dftd_available(), "torch_dftd not installed")
class LoadCalcBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.model = Path(self._td.name) / "ft.model"
        self.model.write_bytes(b"")
        Path(dispersion_file(str(self.model))).write_text(json.dumps(D3_BJ))

    def tearDown(self) -> None:
        self._td.cleanup()

    def _load(self, **kw):
        from vasp_mace.mace_loader import load_calc

        with _fake_mace():
            calc, _, _ = load_calc(str(self.model), device="cpu", **kw)
        return calc

    def test_sidecar_baseline_is_added(self) -> None:
        from ase.calculators.mixing import SumCalculator
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

        calc = self._load()
        self.assertIsInstance(calc, SumCalculator)
        d3 = calc.mixer.calcs[1]
        self.assertIsInstance(d3, TorchDFTD3Calculator)
        # the sidecar's cutoffs and VASP parameters, not vasp-mace's IVDW defaults
        self.assertAlmostEqual(d3.cutoff, D3_BJ["cutoff"])  # Å, as stored
        self.assertAlmostEqual(d3.params["s18"], 0.7875)
        self.assertAlmostEqual(d3.params["rs6"], 0.4289)
        self.assertAlmostEqual(d3.params["rs18"], 4.4407)

    def test_matching_ivdw_uses_the_sidecar_baseline(self) -> None:
        calc = self._load(ivdw=12)
        self.assertEqual(len(calc.mixer.calcs), 2)  # no second D3 on top
        self.assertAlmostEqual(calc.mixer.calcs[1].cutoff, D3_BJ["cutoff"])

    def test_conflicting_ivdw_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "IVDW=13 conflicts"):
            self._load(ivdw=13)

    def test_model_baseline_false_gives_bare_mace(self) -> None:
        from ase.calculators.emt import EMT

        self.assertIsInstance(self._load(model_baseline=False), EMT)

    def test_baseline_changes_the_energy(self) -> None:
        from ase.build import bulk

        atoms = bulk("Cu", "fcc", a=3.6)
        atoms.calc = self._load(model_baseline=False)
        e_bare = atoms.get_potential_energy()
        atoms.calc = self._load()
        self.assertLess(atoms.get_potential_energy(), e_bare - 1e-3)


class CliModelSelectionTests(unittest.TestCase):
    """Run the real CLI (single point, NSW = 0) with the EMT stub as MACE."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.models = self.tmp / "models"
        self.models.mkdir()
        for name in ("incar.model", "cli.model", "env.model"):
            (self.models / name).write_bytes(b"")
        _write(self.tmp / "POSCAR", POSCAR_CU2)
        self._cwd = os.getcwd()
        os.chdir(self.tmp)

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._td.cleanup()

    def _run(self, incar: str, argv=(), env=None) -> str:
        from vasp_mace import cli

        _write(self.tmp / "INCAR", incar)
        env = {} if env is None else env
        out = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["vasp-mace", *argv]),
            mock.patch.dict(os.environ, env, clear=False),
            _fake_mace(),
            contextlib.redirect_stdout(out),
        ):
            if "MACE_MODEL_PATH" not in env:
                os.environ.pop("MACE_MODEL_PATH", None)
            cli._run()
        return out.getvalue()

    def test_ml_model_selects_the_model(self) -> None:
        out = self._run(
            "NSW = 0\nML_MODEL = models/incar.model\n",
            env={"MACE_MODEL_PATH": str(self.models / "env.model")},
        )
        self.assertIn(
            f"[info] Model: {self.models / 'incar.model'} (from INCAR ML_MODEL)", out
        )
        self.assertIn("[done] Single-point written", out)
        self.assertTrue((self.tmp / "OUTCAR").exists())
        # the INCAR echo keeps the tag as written
        self.assertIn("ML_MODEL", (self.tmp / "OUTCAR").read_text())

    def test_cli_option_overrides_ml_model(self) -> None:
        out = self._run(
            "NSW = 0\nML_MODEL = models/incar.model\n",
            argv=["--model", str(self.models / "cli.model")],
        )
        self.assertIn("[note] --model overrides ML_MODEL = models/incar.model", out)
        self.assertIn(f"Model: {self.models / 'cli.model'} (from --model)", out)

    def test_env_fallback(self) -> None:
        out = self._run(
            "NSW = 0\n", env={"MACE_MODEL_PATH": str(self.models / "env.model")}
        )
        self.assertIn("(from MACE_MODEL_PATH)", out)

    def test_no_model_anywhere_is_a_usage_error(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            self._run("NSW = 0\n")
        self.assertIn("no MACE model specified", err.getvalue())

    @unittest.skipUnless(_torch_dftd_available(), "torch_dftd not installed")
    def test_baseline_is_reported_once(self) -> None:
        sidecar = dispersion_file(str(self.models / "incar.model"))
        Path(sidecar).write_text(json.dumps(D3_BJ))
        out = self._run("NSW = 0\nML_MODEL = models/incar.model\n")
        self.assertEqual(out.count("[info] Dispersion: adding the D3(BJ) baseline"), 1)

    def test_conflicting_ivdw_fails_before_any_output(self) -> None:
        sidecar = dispersion_file(str(self.models / "incar.model"))
        Path(sidecar).write_text(json.dumps(D3_BJ))
        with self.assertRaisesRegex(ValueError, "IVDW=13 conflicts"):
            self._run("NSW = 0\nIVDW = 13\nML_MODEL = models/incar.model\n")
        self.assertFalse((self.tmp / "OUTCAR").exists())

    def test_ml_lheat_rejects_a_baseline_model(self) -> None:
        from vasp_mace.cli import _check_model_baseline

        model = str(self.models / "incar.model")
        Path(dispersion_file(model)).write_text(json.dumps(D3_BJ))
        cfg = parse_incar(
            str(
                _write(
                    self.tmp / "INCAR",
                    "IBRION = 0\nMDALGO = 1\nML_LHEAT = .TRUE.\nNSW = 10\n",
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "ML_LHEAT=.TRUE. is not supported"):
            _check_model_baseline(model, cfg)


if __name__ == "__main__":
    unittest.main()
