"""Regression tests for structural relaxation convergence (EDIFFG < 0 and EDIFFG > 0)."""

from __future__ import annotations

import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from vasp_mace.relax import run_relax
from vasp_mace.types_ import IncarConfig


class _HarmonicDimerCalculator(Calculator):
    """Smooth harmonic spring along x around equilibrium bond length ``r0``."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, k: float = 0.04, r0: float = 2.0) -> None:
        super().__init__()
        self.k = k
        self.r0 = r0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("energy", "forces", "stress"),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        pos = self.atoms.get_positions()
        dx = float(pos[1, 0] - pos[0, 0]) - self.r0
        dy = float(pos[1, 1] - pos[0, 1])
        dz = float(pos[1, 2] - pos[0, 2])
        energy = 0.5 * self.k * (dx * dx + dy * dy + dz * dz)
        forces = np.array(
            [
                [self.k * dx, self.k * dy, self.k * dz],
                [-self.k * dx, -self.k * dy, -self.k * dz],
            ],
            dtype=float,
        )
        self.results["energy"] = energy
        self.results["forces"] = forces
        self.results["stress"] = np.zeros(6, dtype=float)


def _relax_cfg(ediffg: float, nsw: int = 30, ibrion: int = 2) -> IncarConfig:
    return IncarConfig(
        EDIFFG=ediffg,
        NSW=nsw,
        ISIF=2,
        PSTRESS=0.0,
        IBRION=ibrion,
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
        raw={"IBRION": str(ibrion)},
    )


def _make_dimer(dx: float) -> Atoms:
    return Atoms(
        symbols=["Ar", "Ar"],
        positions=[[5.0, 5.0, 5.0], [5.0 + 2.0 + dx, 5.0, 5.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )


class RunRelaxConvergenceTests(unittest.TestCase):
    def _run_in_tmpdir(self, atoms: Atoms, calc: Calculator, cfg: IncarConfig):
        cwd = os.getcwd()
        with TemporaryDirectory() as td:
            os.chdir(td)
            try:
                with redirect_stdout(StringIO()):
                    return run_relax(atoms, calc, cfg)
            finally:
                os.chdir(cwd)

    def test_positive_ediffg_does_not_stop_on_step_one_below_force_cap(self) -> None:
        # k=0.04, dx=0.8 -> Fmax = 0.032 eV/Å (< 0.05 cap) and E_0 = 0.0128 eV.
        # Previously step 1 stalled inside dyn.run(fmax=0.05) and stopped with
        # rec.dE == 0.0 without relaxing the energy.
        atoms = _make_dimer(dx=0.8)
        calc = _HarmonicDimerCalculator(k=0.04, r0=2.0)
        cfg = _relax_cfg(ediffg=1e-5, nsw=30, ibrion=2)

        steps, converged = self._run_in_tmpdir(atoms, calc, cfg)

        self.assertTrue(converged)
        self.assertGreater(len(steps), 1)
        self.assertLess(steps[-1].energy, 1e-4)

    def test_positive_ediffg_continues_after_forces_drop_below_cap(self) -> None:
        # Start above 0.05 eV/Å (k=0.02, dx=4.0 -> Fmax=0.08 eV/Å, E_0=0.16 eV)
        # using LBFGS; must continue relaxing after Fmax < 0.05 until |dE|/N <= EDIFFG.
        atoms = _make_dimer(dx=4.0)
        calc = _HarmonicDimerCalculator(k=0.02, r0=2.0)
        cfg = _relax_cfg(ediffg=1e-5, nsw=40, ibrion=1)

        steps, converged = self._run_in_tmpdir(atoms, calc, cfg)

        self.assertTrue(converged)
        self.assertLess(steps[-1].energy, 1e-4)
        self.assertLessEqual(steps[-1].fmax, 0.05)

    def test_positive_ediffg_at_exact_equilibrium_converges_in_one_step(self) -> None:
        atoms = _make_dimer(dx=0.0)
        calc = _HarmonicDimerCalculator(k=0.04, r0=2.0)
        cfg = _relax_cfg(ediffg=1e-4, nsw=10, ibrion=2)

        steps, converged = self._run_in_tmpdir(atoms, calc, cfg)

        self.assertTrue(converged)
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(steps[0].energy, 0.0, places=12)

    def test_negative_ediffg_converges_by_force(self) -> None:
        atoms = _make_dimer(dx=0.5)
        calc = _HarmonicDimerCalculator(k=1.0, r0=2.0)
        cfg = _relax_cfg(ediffg=-0.01, nsw=20, ibrion=2)

        steps, converged = self._run_in_tmpdir(atoms, calc, cfg)

        self.assertTrue(converged)
        self.assertLessEqual(steps[-1].fmax, 0.01)


if __name__ == "__main__":
    unittest.main()
