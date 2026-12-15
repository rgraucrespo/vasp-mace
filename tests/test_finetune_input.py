"""Tests for fine-tuning from the INCAR (ML_FINETUNE, ML_FT_* tags, ML_OUTCARS).

Only the translation into the fine-tuning tool's settings is tested here: the
OUTCARs are fake files whose header carries the dispersion setup, and training
itself (``vasp_mace.tuna.run``) is mocked.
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

from vasp_mace.dispersion import dispersion_file
from vasp_mace.finetune_input import (
    finetune_settings,
    outcar_dispersion,
    read_ml_outcars,
    write_settings,
)
from vasp_mace.incar import parse_incar

NAME_SOURCE = "INCAR ML_MODEL = medium-mpa-0"


def _yaml_available() -> bool:
    try:
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


def _outcar(path: Path, header: str = "") -> Path:
    """A fake OUTCAR: only the header lines matter for these tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f" vasp.6.4.2\n{header}\n POSITION   TOTAL-FORCE\n")
    return path


D3BJ_HEADER = "   IVDW   =     12\n   VDW_S6 = 1.0000\n   VDW_A1 = 0.4289\n"
D4_HEADER = "   IVDW   =     13\n"
VDWDF_HEADER = "   LUSE_VDW =      T\n"


class FtCase(unittest.TestCase):
    """A run directory with INCAR, ML_OUTCARS and a dummy model file."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.run = Path(self._td.name) / "my_run"
        self.run.mkdir()
        self.model = Path(self._td.name) / "foundation.model"
        self.model.write_bytes(b"")

    def tearDown(self) -> None:
        self._td.cleanup()

    def outcars(self, *specs) -> None:
        """specs: (relative dir, header, options) -> fake OUTCARs + ML_OUTCARS."""
        lines = []
        for rel, header, opts in specs:
            _outcar(self.run / rel / "OUTCAR", header)
            lines.append(f"{rel} {opts}".strip())
        (self.run / "ML_OUTCARS").write_text("\n".join(lines) + "\n")

    def settings(self, incar: str, source: str = NAME_SOURCE, model=None):
        (self.run / "INCAR").write_text(
            "ML_FINETUNE = .TRUE.\n" + textwrap.dedent(incar)
        )
        cfg = parse_incar(str(self.run / "INCAR"))
        return finetune_settings(
            cfg, str(self.run), str(model or self.model), source, device="cpu"
        )


class ReadMlOutcarsTests(FtCase):
    def test_paths_options_comments_and_quotes(self) -> None:
        for d in ("a", "b dir", "c"):
            _outcar(self.run / d / "OUTCAR")
        (self.run / "ML_OUTCARS").write_text(
            textwrap.dedent(
                """
                # a comment line
                a/OUTCAR   label=relax weight=5 eweight=0   # trailing comment
                "b dir"    split=test frames=::5
                c          frames=-1 split=VALID           ! VASP-style comment
                """
            )
        )
        entries = read_ml_outcars(str(self.run / "ML_OUTCARS"))
        self.assertEqual(
            entries,
            [
                {
                    "path": str(self.run / "a" / "OUTCAR"),
                    "config_type": "relax",
                    "weight": 5.0,
                    "energy_weight": 0.0,
                },
                {
                    "path": str(self.run / "b dir" / "OUTCAR"),
                    "split": "test",
                    "index": "::5",
                },
                {
                    "path": str(self.run / "c" / "OUTCAR"),
                    "index": "-1",
                    "split": "valid",
                },
            ],
        )

    def test_glob_expands_sorted(self) -> None:
        for d in ("anchors/b", "anchors/a", "anchors/c"):
            _outcar(self.run / d / "OUTCAR")
        (self.run / "ML_OUTCARS").write_text("anchors/*/OUTCAR weight=2\n")
        entries = read_ml_outcars(str(self.run / "ML_OUTCARS"))
        self.assertEqual(
            [Path(e["path"]).parent.name for e in entries], ["a", "b", "c"]
        )
        self.assertTrue(all(e["weight"] == 2.0 for e in entries))

    def test_paths_are_relative_to_the_file_and_expand_variables(self) -> None:
        _outcar(Path(self._td.name) / "data" / "x" / "OUTCAR")
        (self.run / "ML_OUTCARS").write_text("../data/x\n$DATA/x/OUTCAR\n")
        entries = read_ml_outcars(
            str(self.run / "ML_OUTCARS"),
            env={"DATA": str(Path(self._td.name) / "data")},
        )
        self.assertEqual(len({e["path"] for e in entries}), 1)

    def test_errors(self) -> None:
        _outcar(self.run / "a" / "OUTCAR")
        bad = {
            "a bogus=1": "unknown option 'bogus'",
            "a weight": "expected key=value",
            "a split=holdout": "split must be",
            "a weight=-1": "weight must be >= 0",
            "a frames=abc": "frames must be an ASE index",
            "a label=x label=y": "given twice",
            "nothere": "OUTCAR not found",
            "zz*/OUTCAR": "matches no files",
            "# only a comment": "lists no OUTCARs",
            '"a': "No closing quotation",
        }
        for line, message in bad.items():
            with self.subTest(line=line):
                (self.run / "ML_OUTCARS").write_text(line + "\n")
                with self.assertRaisesRegex((ValueError, FileNotFoundError), message):
                    read_ml_outcars(str(self.run / "ML_OUTCARS"))

    def test_missing_file(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "ML_OUTCARS not found"):
            read_ml_outcars(str(self.run / "ML_OUTCARS"))


class OutcarDispersionTests(unittest.TestCase):
    def test_kinds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for header, expected in (
                (D3BJ_HEADER, "IVDW=12"),
                (D4_HEADER, "IVDW=13"),
                ("   IVDW   =      0\n", None),
                (VDWDF_HEADER, "vdW-DF"),
                ("   ALGO = ACFDT\n", None),
            ):
                with self.subTest(expected=expected):
                    p = _outcar(Path(td) / "OUTCAR", header)
                    self.assertEqual(outcar_dispersion(str(p)), expected)


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class TagMappingTests(FtCase):
    def test_defaults(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        user, msgs = self.settings("ML_MODEL = medium-mpa-0\n")
        self.assertEqual(user["name"], "my_run")
        self.assertEqual(user["work_dir"], str(self.run))
        self.assertEqual(user["foundation"]["model"], "medium-mpa-0")
        self.assertEqual(user["data"]["split"], "by_file")
        self.assertEqual(user["dispersion"], {"subtract": False})
        self.assertEqual(user["device"], "cpu")
        self.assertEqual(len(user["data"]["outcars"]), 3)
        self.assertEqual(msgs, [])

    def test_tags(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        user, _ = self.settings(
            """
            ML_FT_NAME = ReBN_v11
            ML_FT_EPOCHS = 50
            ML_FT_EWEIGHT = 10
            ML_FT_BATCH = 1
            ML_FT_REPLAY_WEIGHT = 2.5
            ML_FT_REPLAY_SAMPLES = 92
            RANDOM_SEED = 7
            """
        )
        self.assertEqual(user["name"], "ReBN_v11")
        self.assertEqual(
            user["training"],
            {"max_num_epochs": 50, "energy_weight": 10.0, "batch_size": 1},
        )
        self.assertEqual(user["replay"], {"weight": 2.5, "num_samples": 92})
        self.assertEqual(user["seed"], 7)

    def test_bad_tags(self) -> None:
        self.outcars(("a", "", ""))
        bad = {
            "ML_FT_EPOCH = 5\n": "Unknown fine-tuning tag",
            "ML_FT_EPOCHS = 0\n": "ML_FT_EPOCHS must be >= 1",
            "ML_FT_NAME = my/model\n": "ML_FT_NAME",
            "ML_FT_BATCH = two\n": "must be a number",
        }
        for incar, message in bad.items():
            with self.subTest(incar=incar):
                with self.assertRaisesRegex(ValueError, message):
                    self.settings(incar)

    def test_calculation_tags_are_reported(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        _, msgs = self.settings("IBRION = 2\nNSW = 100\n")
        self.assertIn(
            ("note", "ML_FINETUNE = .TRUE.: ignoring calculation tag(s) IBRION, NSW."),
            msgs,
        )

    def test_model_with_a_dispersion_sidecar_is_rejected(self) -> None:
        self.outcars(("a", "", ""))
        Path(dispersion_file(str(self.model))).write_text(json.dumps({}))
        with self.assertRaisesRegex(ValueError, "Fine-tuning such a model again"):
            self.settings("", source="--model")


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class ReplayTests(FtCase):
    def setUp(self) -> None:
        super().setUp()
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))

    def test_path_model_needs_ml_ft_replay(self) -> None:
        with self.assertRaisesRegex(ValueError, "ML_MODEL is a file path"):
            self.settings("", source="INCAR ML_MODEL")
        user, _ = self.settings("ML_FT_REPLAY = mp\n", source="INCAR ML_MODEL")
        self.assertEqual(user["foundation"]["model"], str(self.model))
        self.assertEqual(user["replay"], {"data": "mp", "enabled": True})

    def test_name_without_replay_dataset(self) -> None:
        with self.assertRaisesRegex(ValueError, "no known replay dataset for mh-1"):
            self.settings("", source="INCAR ML_MODEL = mh-1")

    def test_replay_file_and_none(self) -> None:
        (self.run / "replay.xyz").write_text("")
        user, _ = self.settings("ML_FT_REPLAY = replay.xyz\n", source="--model")
        self.assertEqual(user["replay"]["data"], str(self.run / "replay.xyz"))
        user, msgs = self.settings("ML_FT_REPLAY = none\n", source="--model")
        self.assertEqual(user["replay"], {"enabled": False})
        self.assertEqual(msgs[0][0], "warn")


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class SplitTests(FtCase):
    def test_too_few_files_fall_back_to_random(self) -> None:
        self.outcars(("md", "", ""))
        user, msgs = self.settings("")
        self.assertEqual(user["data"]["split"], "random")
        self.assertEqual(msgs[0][0], "warn")
        self.assertIn("Only 1 OUTCAR(s)", msgs[0][1])

    def test_explicit_test_and_valid_files_keep_by_file(self) -> None:
        self.outcars(("a", "", ""), ("b", "", "split=test"), ("c", "", "split=valid"))
        user, msgs = self.settings("")
        self.assertEqual(user["data"]["split"], "by_file")
        self.assertEqual(msgs, [])

    def test_yaml_split_is_respected(self) -> None:
        self.outcars(("md", "", ""))
        (self.run / "extra.yaml").write_text("data: {split: by_file}\n")
        user, msgs = self.settings("ML_FT_SETTINGS = extra.yaml\n")
        self.assertEqual(user["data"]["split"], "by_file")
        self.assertEqual(msgs, [])


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class DispersionTests(FtCase):
    def _three(self, header: str) -> None:
        self.outcars(("a", header, ""), ("b", header, ""), ("c", header, ""))

    def test_no_ivdw_no_dispersion(self) -> None:
        self._three("")
        user, msgs = self.settings("")
        self.assertEqual(user["dispersion"], {"subtract": False})
        self.assertEqual(msgs, [])

    def test_no_ivdw_but_dispersion_in_labels_warns(self) -> None:
        for header, kind in ((D3BJ_HEADER, "IVDW=12"), (VDWDF_HEADER, "vdW-DF")):
            with self.subTest(kind=kind):
                self._three(header)
                user, msgs = self.settings("")
                self.assertFalse(user["dispersion"]["subtract"])
                self.assertEqual(msgs[0][0], "warn")
                self.assertIn(f"include dispersion ({kind})", msgs[0][1])

    def test_same_correction_uses_vasp_parameters(self) -> None:
        self._three(D3BJ_HEADER)
        user, msgs = self.settings("IVDW = 12\n")
        self.assertEqual(
            user["dispersion"],
            {"subtract": True, "method": "d3", "damping": "bj", "from_vasp": "true"},
        )
        self.assertIn("OUTCARs' own D3(BJ)", msgs[0][1])

    def test_labels_without_dispersion_are_decomposed(self) -> None:
        self._three("")
        user, msgs = self.settings("IVDW = 12\n")
        self.assertEqual(user["dispersion"]["from_vasp"], "false")
        self.assertTrue(user["dispersion"]["subtract"])
        self.assertIn("MACE + D3(BJ) will reproduce these labels", msgs[0][1])

    def test_other_dispersion_in_labels_gets_the_incar_baseline(self) -> None:
        for header in (D4_HEADER, VDWDF_HEADER):
            with self.subTest(header=header):
                self._three(header)
                user, msgs = self.settings("IVDW = 12\n")
                self.assertEqual(
                    (user["dispersion"]["method"], user["dispersion"]["damping"]),
                    ("d3", "bj"),
                )
                self.assertEqual(user["dispersion"]["from_vasp"], "false")
                self.assertIn("MACE learns the difference", msgs[0][1])

    def test_d4(self) -> None:
        self._three(D4_HEADER)
        user, _ = self.settings("IVDW = 13\n")
        self.assertEqual(user["dispersion"]["method"], "d4")
        self.assertNotIn("damping", user["dispersion"])
        self.assertEqual(user["dispersion"]["from_vasp"], "true")

    def test_mixed_labels_are_an_error(self) -> None:
        self.outcars(("a", D3BJ_HEADER, ""), ("b", "", ""), ("c", D3BJ_HEADER, ""))
        for incar in ("", "IVDW = 12\n"):
            with self.subTest(incar=incar):
                with self.assertRaisesRegex(ValueError, "mix levels of theory"):
                    self.settings(incar)

    def test_yaml_refines_parameters(self) -> None:
        self._three(D3BJ_HEADER)
        (self.run / "extra.yaml").write_text(
            "dispersion: {from_vasp: false, cutoff: 20.0, cn_cutoff: 20.0}\n"
        )
        user, _ = self.settings("IVDW = 12\nML_FT_SETTINGS = extra.yaml\n")
        self.assertEqual(
            user["dispersion"],
            {
                "from_vasp": "false",
                "cutoff": 20.0,
                "cn_cutoff": 20.0,
                "subtract": True,
                "method": "d3",
                "damping": "bj",
            },
        )

    def test_yaml_cannot_contradict_ivdw(self) -> None:
        self._three(D3BJ_HEADER)
        bad = {
            "dispersion: {method: d4}\n": "dispersion.method = 'd4' disagrees",
            "dispersion: {damping: zero}\n": "dispersion.damping = 'zero' disagrees",
            "dispersion: {from_vasp: true}\n": None,  # same correction: allowed
        }
        for text, message in bad.items():
            with self.subTest(text=text):
                (self.run / "extra.yaml").write_text(text)
                incar = "IVDW = 12\nML_FT_SETTINGS = extra.yaml\n"
                if message is None:
                    self.settings(incar)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        self.settings(incar)
        (self.run / "extra.yaml").write_text("dispersion: {subtract: true}\n")
        with self.assertRaisesRegex(ValueError, "needs IVDW = 11, 12 or 13"):
            self.settings("ML_FT_SETTINGS = extra.yaml\n")

    def test_yaml_from_vasp_needs_matching_outcars(self) -> None:
        self._three("")
        (self.run / "extra.yaml").write_text("dispersion: {from_vasp: true}\n")
        with self.assertRaisesRegex(
            ValueError, "needs OUTCARs computed with IVDW = 12"
        ):
            self.settings("IVDW = 12\nML_FT_SETTINGS = extra.yaml\n")


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class SettingsFileTests(FtCase):
    def test_yaml_forbidden_keys(self) -> None:
        self.outcars(("a", "", ""))
        for text, message in (
            ("data: {outcars: [x]}\n", "remove data.outcars"),
            ("foundation: {model: small}\n", "remove foundation.model"),
            ("work_dir: elsewhere\n", "remove work_dir"),
        ):
            with self.subTest(text=text):
                (self.run / "extra.yaml").write_text(text)
                with self.assertRaisesRegex(ValueError, message):
                    self.settings("ML_FT_SETTINGS = extra.yaml\n")

    def test_yaml_paths_are_relative_to_the_yaml(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        cfg_dir = Path(self._td.name) / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "extra.yaml").write_text(
            "evaluation: {benchmark_files: [bench/other.xyz]}\n"
        )
        user, _ = self.settings("ML_FT_SETTINGS = ../cfg/extra.yaml\n")
        self.assertEqual(
            user["evaluation"]["benchmark_files"],
            [{"path": str(cfg_dir / "bench" / "other.xyz")}],
        )

    def test_written_settings_load_in_the_tool(self) -> None:
        from vasp_mace import tuna

        self.outcars(("a", D3BJ_HEADER, "label=x weight=5"), ("b", D3BJ_HEADER, ""))
        user, _ = self.settings("IVDW = 12\nML_FT_EPOCHS = 3\n")
        out = self.run / "finetune_settings.yaml"
        write_settings(user, str(out))
        cfg = tuna.load_settings(out)
        self.assertEqual(cfg["training"]["max_num_epochs"], 3)
        self.assertEqual(cfg["dispersion"]["from_vasp"], "true")
        self.assertEqual(cfg["data"]["outcars"][0]["config_type"], "x")
        self.assertEqual(cfg["data"]["outcars"][0]["weight"], 5.0)
        self.assertEqual(cfg["data"]["outcars"][1]["config_type"], None)
        self.assertEqual(cfg["work_dir"], self.run)


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class SettingsReferenceTests(unittest.TestCase):
    """examples/example13_finetuning/settings_reference.yaml documents every setting:
    it must list exactly the code's settings, with the code's default values."""

    REFERENCE = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "example13_finetuning"
        / "settings_reference.yaml"
    )

    def test_reference_matches_the_defaults(self) -> None:
        import yaml

        from vasp_mace import tuna

        ref = yaml.safe_load(self.REFERENCE.read_text())
        defaults = tuna.DEFAULTS

        def compare(r, d, where):
            self.assertEqual(set(r), set(d), f"keys of {where or 'top level'}")
            for key, dval in d.items():
                path = f"{where}.{key}".lstrip(".")
                if path == "data.outcars":
                    continue  # examples, not a default
                if isinstance(dval, dict) and dval:
                    compare(r[key], dval, path)
                elif isinstance(dval, float):
                    self.assertAlmostEqual(r[key], dval, places=2, msg=path)
                else:
                    self.assertEqual(r[key], dval, path)

        compare(ref, defaults, "")

    def test_reference_entry_options_are_the_tools(self) -> None:
        import yaml

        from vasp_mace import tuna

        ref = yaml.safe_load(self.REFERENCE.read_text())
        entry = next(e for e in ref["data"]["outcars"] if isinstance(e, dict))
        cfg = tuna.settings_from_dict(
            {"data": {"outcars": [{"path": "x/OUTCAR"}]}}, Path("/")
        )
        self.assertEqual(set(entry), set(cfg["data"]["outcars"][0]))
        # and the reference loads as a settings file
        tuna.load_settings(self.REFERENCE)


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class LoadMetaTests(unittest.TestCase):
    def test_moved_run_directory_finds_its_data(self) -> None:
        from vasp_mace import tuna

        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / "data"
            data.mkdir()
            (data / "train.xyz").write_text("")
            here = str(data / "train.xyz")
            gone = "/elsewhere/old_machine/data/valid.xyz"
            gone_test = "/elsewhere/old_machine/data/test.xyz"
            (data / "valid.xyz").write_text("")
            (data / "meta.json").write_text(
                json.dumps({"files": {"train": here, "valid": gone, "test": gone_test}})
            )
            meta = tuna.load_meta(data / "meta.json")
            self.assertEqual(meta["files"]["train"], here)
            self.assertEqual(meta["files"]["valid"], str(data / "valid.xyz"))
            # no local copy of test.xyz: the recorded path is kept (and fails later)
            self.assertEqual(meta["files"]["test"], gone_test)
            with self.assertRaisesRegex(FileNotFoundError, "--stage prepare"):
                tuna.load_meta(Path(td) / "nowhere" / "meta.json")


@unittest.skipUnless(_yaml_available(), "pyyaml not installed")
class CliFinetuneTests(FtCase):
    """The vasp-mace command with ML_FINETUNE; tuna.run is mocked."""

    def _cli(self, incar: str, argv=()):
        from vasp_mace import cli

        (self.run / "INCAR").write_text(textwrap.dedent(incar))
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.run)
        try:
            with (
                mock.patch.object(sys, "argv", ["vasp-mace", "--device", "cpu", *argv]),
                mock.patch.dict(os.environ, {"MACE_MODEL_PATH": str(self.model)}),
                mock.patch("vasp_mace.tuna.run", return_value=None) as run,
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                cli._run()
        finally:
            os.chdir(cwd)
        return out.getvalue(), err.getvalue(), run

    def test_dry_run_passes_settings_and_writes_them(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        out, _, run = self._cli(
            "ML_FINETUNE = .TRUE.\nML_FT_REPLAY = mp\n", argv=["--dry-run"]
        )
        settings = run.call_args.args[0]
        self.assertEqual(
            run.call_args.kwargs, {"stage": "all", "dry_run": True, "cv": False}
        )
        self.assertEqual(settings["work_dir"], self.run)
        self.assertEqual(settings["name"], "my_run")
        self.assertTrue((self.run / "finetune_settings.yaml").exists())
        self.assertIn("[info] Fine-tuning", out)
        self.assertIn("my_run_finetuned.model", out)

    def test_existing_model_stops_a_full_run(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        incar = "ML_FINETUNE = .TRUE.\nML_FT_REPLAY = mp\n"
        self._prepare(incar)
        (self.run / "my_run_finetuned.model").write_bytes(b"")
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            self._cli(incar)
        _, _, run = self._cli(incar, argv=["--stage", "evaluate"])
        self.assertEqual(run.call_args.kwargs["stage"], "evaluate")

    def _prepare(self, incar: str) -> None:
        """A (mocked) prepare stage: finetune_settings.yaml plus data/meta.json."""
        self._cli(incar, argv=["--stage", "prepare"])
        (self.run / "data").mkdir(exist_ok=True)
        (self.run / "data" / "meta.json").write_text("{}")

    def test_train_stage_reuses_the_prepared_data(self) -> None:
        # e.g. prepared on a workstation, trained on a GPU node without the OUTCARs
        self.outcars(("a", D3BJ_HEADER, "label=x"), ("b", D3BJ_HEADER, ""))
        incar = "ML_FINETUNE = .TRUE.\nIVDW = 12\nML_FT_REPLAY = mp\n"
        self._prepare(incar)
        prepared = self._settings_yaml()
        for d in ("a", "b"):
            (self.run / d / "OUTCAR").unlink()
        (self.run / "ML_OUTCARS").unlink()
        moved = self.run.with_name("copied_to_gpu_node")
        self.run.rename(moved)
        self.run = moved

        out, _, run = self._cli(incar + "ML_FT_EPOCHS = 7\n", argv=["--stage", "train"])
        self.assertEqual(run.call_args.kwargs["stage"], "train")
        settings = run.call_args.args[0]
        self.assertEqual(settings["training"]["max_num_epochs"], 7)
        self.assertEqual(settings["data"]["outcars"][0]["config_type"], "x")
        self.assertIn("not read again", out)
        self.assertEqual(settings["name"], "my_run")  # not the new directory's name
        self.assertEqual(settings["work_dir"], moved)
        after = self._settings_yaml()
        self.assertEqual(after["data"], prepared["data"])
        self.assertEqual(after["dispersion"], prepared["dispersion"])

    def test_train_stage_needs_a_prepare_stage(self) -> None:
        self.outcars(("a", "", ""), ("b", "", ""), ("c", "", ""))
        with self.assertRaisesRegex(FileNotFoundError, "--stage prepare"):
            self._cli(
                "ML_FINETUNE = .TRUE.\nML_FT_REPLAY = mp\n", argv=["--stage", "train"]
            )

    def test_train_stage_rejects_a_changed_ivdw(self) -> None:
        self.outcars(("a", D3BJ_HEADER, ""), ("b", D3BJ_HEADER, ""))
        self._prepare("ML_FINETUNE = .TRUE.\nIVDW = 12\nML_FT_REPLAY = mp\n")
        for ivdw in (0, 11, 13):
            with (
                self.subTest(ivdw=ivdw),
                self.assertRaisesRegex(ValueError, "rerun 'vasp-mace --stage prepare'"),
            ):
                self._cli(
                    f"ML_FINETUNE = .TRUE.\nIVDW = {ivdw}\nML_FT_REPLAY = mp\n",
                    argv=["--stage", "train"],
                )

    def _settings_yaml(self) -> dict:
        import yaml

        return yaml.safe_load((self.run / "finetune_settings.yaml").read_text())

    def test_flags_need_ml_finetune(self) -> None:
        with self.assertRaises(SystemExit):
            self._cli("NSW = 0\n", argv=["--cv"])

    def test_ml_ft_tags_without_ml_finetune_warn(self) -> None:
        from vasp_mace import cli

        (self.run / "INCAR").write_text("NSW = 0\nML_FT_EPOCHS = 5\n")
        out = io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.run)
        try:
            # stop right after the warning, before any calculation
            with (
                mock.patch.object(sys, "argv", ["vasp-mace"]),
                mock.patch.dict(os.environ, {"MACE_MODEL_PATH": str(self.model)}),
                mock.patch.object(
                    cli, "_check_model_baseline", side_effect=RuntimeError("stop")
                ),
                contextlib.redirect_stdout(out),
                self.assertRaisesRegex(RuntimeError, "stop"),
            ):
                cli._run()
        finally:
            os.chdir(cwd)
        self.assertIn("[warn] ML_FT_EPOCHS ignored", out.getvalue())


if __name__ == "__main__":
    unittest.main()
