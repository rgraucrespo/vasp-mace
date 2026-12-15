"""Regression tests for vasprun.xml serialization."""

from __future__ import annotations

import os
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from vasp_mace.io_xml import write_relax_vasprun_xml
from vasp_mace.logging_utils import StepRecord
from vasp_mace.relax import run_relax
from vasp_mace.types_ import IncarConfig


class _SimpleSpringCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("energy", "forces", "stress"),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        pos = self.atoms.get_positions()
        dx = float(pos[1, 0] - pos[0, 0]) - 2.0
        self.results["energy"] = 0.5 * dx * dx
        self.results["forces"] = np.array(
            [[dx, 0.0, 0.0], [-dx, 0.0, 0.0]], dtype=float
        )
        self.results["stress"] = np.zeros(6, dtype=float)


def _parse_varray(elem: ET.Element) -> np.ndarray:
    return np.array(
        [[float(tok) for tok in v.text.split()] for v in elem.findall("v")],
        dtype=float,
    )


class WriteRelaxVasprunXmlTests(unittest.TestCase):
    def test_initialpos_uses_atoms_initial_not_post_step_one(self) -> None:
        atoms_initial = Atoms(
            symbols=["Si", "Si"],
            positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
            cell=np.diag([10.0, 10.0, 10.0]),
            pbc=True,
        )
        atoms_step1 = Atoms(
            symbols=["Si", "Si"],
            positions=[[0.15, 0.0, 0.0], [2.25, 0.0, 0.0]],
            cell=np.diag([10.2, 10.2, 10.2]),
            pbc=True,
        )
        atoms_final = Atoms(
            symbols=["Si", "Si"],
            positions=[[0.20, 0.0, 0.0], [2.20, 0.0, 0.0]],
            cell=np.diag([10.3, 10.3, 10.3]),
            pbc=True,
        )
        steps = [
            StepRecord(
                n=1,
                energy=-1.0,
                dE=0.0,
                fmax=0.2,
                positions=atoms_step1.get_positions(),
                forces=np.zeros((2, 3)),
                stress=np.zeros(6),
                cell=np.array(atoms_step1.get_cell()),
            ),
            StepRecord(
                n=2,
                energy=-1.1,
                dE=-0.1,
                fmax=0.01,
                positions=atoms_final.get_positions(),
                forces=np.zeros((2, 3)),
                stress=np.zeros(6),
                cell=np.array(atoms_final.get_cell()),
            ),
        ]

        with TemporaryDirectory() as td:
            xml_path = Path(td) / "vasprun.xml"
            write_relax_vasprun_xml(
                str(xml_path),
                atoms_initial,
                atoms_final,
                steps,
                incar_raw={"NSW": "10", "EDIFFG": "-0.05"},
            )
            root = ET.parse(xml_path).getroot()

        init_struct = root.find("./structure[@name='initialpos']")
        final_struct = root.find("./structure[@name='finalpos']")
        calcs = root.findall("./calculation")
        self.assertIsNotNone(init_struct)
        self.assertIsNotNone(final_struct)
        self.assertEqual(len(calcs), 2)

        init_basis = _parse_varray(init_struct.find("./crystal/varray[@name='basis']"))
        init_frac = _parse_varray(init_struct.find("./varray[@name='positions']"))
        step1_basis = _parse_varray(
            calcs[0].find("./structure/crystal/varray[@name='basis']")
        )
        step1_frac = _parse_varray(
            calcs[0].find("./structure/varray[@name='positions']")
        )
        final_frac = _parse_varray(final_struct.find("./varray[@name='positions']"))

        np.testing.assert_allclose(init_basis, atoms_initial.get_cell(), atol=1e-7)
        np.testing.assert_allclose(
            init_frac, atoms_initial.get_scaled_positions(), atol=1e-7
        )
        np.testing.assert_allclose(step1_basis, atoms_step1.get_cell(), atol=1e-7)
        np.testing.assert_allclose(
            step1_frac, atoms_step1.get_scaled_positions(), atol=1e-7
        )
        np.testing.assert_allclose(
            final_frac, atoms_final.get_scaled_positions(), atol=1e-7
        )

    def test_relax_flow_preserves_distinct_initial_and_step1_positions(self) -> None:
        atoms = Atoms(
            symbols=["Ar", "Ar"],
            positions=[[4.0, 5.0, 5.0], [6.5, 5.0, 5.0]],
            cell=[15.0, 15.0, 15.0],
            pbc=True,
        )
        atoms_initial = atoms.copy()
        cfg = IncarConfig(
            EDIFFG=-0.01,
            NSW=10,
            ISIF=2,
            PSTRESS=0.0,
            IBRION=2,
            IVDW=0,
            TEBEG=0.0,
            TEEND=-1.0,
            POTIM=0.5,
            NBLOCK=1,
            MDALGO=3,
            ANDERSEN_PROB=0.0,
            LANGEVIN_GAMMA=np.array([10.0]),
            LANGEVIN_GAMMA_L=10.0,
            SMASS=-3.0,
            raw={"IBRION": "2", "NSW": "10", "EDIFFG": "-0.01"},
        )

        cwd = os.getcwd()
        with TemporaryDirectory() as td:
            os.chdir(td)
            try:
                with redirect_stdout(StringIO()):
                    steps, converged = run_relax(
                        atoms, _SimpleSpringCalculator(), cfg
                    )
                xml_path = Path(td) / "vasprun.xml"
                write_relax_vasprun_xml(
                    str(xml_path), atoms_initial, atoms, steps, incar_raw=cfg.raw
                )
                root = ET.parse(xml_path).getroot()
            finally:
                os.chdir(cwd)

        self.assertTrue(converged)
        init_frac = _parse_varray(
            root.find("./structure[@name='initialpos']/varray[@name='positions']")
        )
        step1_frac = _parse_varray(
            root.findall("./calculation")[0].find("./structure/varray[@name='positions']")
        )
        np.testing.assert_allclose(
            init_frac, atoms_initial.get_scaled_positions(), atol=1e-7
        )
        self.assertFalse(np.allclose(init_frac, step1_frac, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
