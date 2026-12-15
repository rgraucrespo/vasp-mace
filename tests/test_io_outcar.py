"""Unit tests for OUTCAR step-block and MD writer formatting."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from vasp_mace.io_outcar import (
    append_md_outcar_step,
    write_md_outcar_header,
    write_outcar,
)
from vasp_mace.logging_utils import StepRecord


class _FixedStressForceCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, energy: float, forces: np.ndarray, stress: np.ndarray) -> None:
        super().__init__()
        self._energy = energy
        self._forces = forces
        self._stress = stress

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("energy", "forces", "stress"),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = self._energy
        self.results["forces"] = self._forces.copy()
        self.results["stress"] = self._stress.copy()


class OutcarWriterTests(unittest.TestCase):
    def test_relax_and_md_outcar_share_step_block_formatting(self) -> None:
        forces = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]], dtype=float)
        stress = np.array([-0.01, -0.02, -0.03, 0.004, -0.005, 0.006], dtype=float)
        atoms = Atoms(
            symbols=["Si", "Si"],
            positions=[[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]],
            cell=np.diag([5.4, 5.4, 5.4]),
            pbc=True,
        )
        atoms.calc = _FixedStressForceCalculator(-10.5, forces, stress)
        incar_raw = {"NSW": "1", "EDIFFG": "-0.01"}

        step = StepRecord(
            n=1,
            energy=-10.5,
            dE=0.0,
            fmax=float(np.max(np.linalg.norm(forces, axis=1))),
            positions=atoms.get_positions().copy(),
            forces=forces.copy(),
            stress=stress.copy(),
            cell=np.array(atoms.get_cell()).copy(),
        )

        with TemporaryDirectory() as td:
            relax_outcar = Path(td) / "OUTCAR.relax"
            md_outcar = Path(td) / "OUTCAR.md"

            write_outcar(
                str(relax_outcar),
                atoms,
                [step],
                incar_raw=incar_raw,
                converged=True,
                elapsed=1.25,
                cpu_time=1.0,
            )
            write_md_outcar_header(str(md_outcar), atoms, incar_raw=incar_raw)
            append_md_outcar_step(
                str(md_outcar),
                atoms,
                n=1,
                energy_pot=-10.5,
                energy_kin=0.25,
                temperature=300.0,
            )

            relax_text = relax_outcar.read_text()
            md_text = md_outcar.read_text()

        # Up through TOTEN/energy(sigma->0), the MD block matches the relax block.
        relax_prefix = relax_text.split("reached required accuracy")[0]
        md_prefix = md_text.split("  kinetic Energy EKIN")[0]
        self.assertEqual(md_prefix, relax_prefix.rsplit(" " + "-" * 102, 1)[0])

        self.assertIn("kinetic Energy EKIN   =               0.25000000 eV", md_text)
        self.assertIn("total energy   ETOTAL =             -10.25000000 eV", md_text)
        self.assertIn("temperature      300.00 K", md_text)
        self.assertIn("reached required accuracy", relax_text)

    def test_append_md_outcar_step_handles_missing_calculator(self) -> None:
        atoms = Atoms("Ar", positions=[[1.0, 2.0, 3.0]], cell=[10.0, 10.0, 10.0])
        with TemporaryDirectory() as td:
            md_outcar = Path(td) / "OUTCAR.md"
            write_md_outcar_header(str(md_outcar), atoms)
            append_md_outcar_step(
                str(md_outcar),
                atoms,
                n=1,
                energy_pot=-1.0,
                energy_kin=0.5,
                temperature=100.0,
            )
            text = md_outcar.read_text()

        self.assertNotIn("FORCE on cell", text)
        self.assertIn("TOTAL-FORCE (eV/Angst)", text)
        self.assertIn("ETOTAL =              -0.50000000 eV", text)


if __name__ == "__main__":
    unittest.main()
