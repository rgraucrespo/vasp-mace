"""Tests for phonon force-constant tensor conventions."""

from __future__ import annotations

import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from vasp_mace.phonons import _force_constants_from_phonopy, run_phonons
from vasp_mace.types_ import IncarConfig


def _phonopy_available() -> bool:
    try:
        import phonopy  # noqa: F401
    except ImportError:
        return False
    return True


class _PbcRecordingHarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, r0: float = 2.0, k: float = 1.0) -> None:
        super().__init__()
        self.r0 = r0
        self.k = k
        self.seen_pbcs: list[tuple[bool, bool, bool]] = []

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("energy", "forces"),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        self.seen_pbcs.append(tuple(bool(x) for x in self.atoms.get_pbc()))
        pos = self.atoms.get_positions()
        # Simple 3D harmonic restoring force around initial z=5, bond along x
        dx = float(pos[1, 0] - pos[0, 0]) - self.r0
        dy = float(pos[1, 1] - pos[0, 1])
        dz = float(pos[1, 2] - pos[0, 2])
        self.results["energy"] = 0.5 * self.k * (dx * dx + dy * dy + dz * dz)
        self.results["forces"] = np.array(
            [
                [self.k * dx, self.k * dy, self.k * dz],
                [-self.k * dx, -self.k * dy, -self.k * dz],
            ],
            dtype=float,
        )


class PhononForceConstantLayoutTests(unittest.TestCase):
    def test_phonopy_force_constants_convert_to_saved_layout(self) -> None:
        phonopy_fc = np.arange(2 * 2 * 3 * 3).reshape(2, 2, 3, 3)

        converted = _force_constants_from_phonopy(phonopy_fc)

        self.assertEqual(converted.shape, (2, 3, 2, 3))
        np.testing.assert_array_equal(converted, phonopy_fc.transpose(0, 2, 1, 3))
        self.assertEqual(converted[1, 2, 0, 1], phonopy_fc[1, 0, 2, 1])

    def test_phonopy_force_constants_reject_wrong_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            _force_constants_from_phonopy(np.zeros((2, 3, 3, 3)))


@unittest.skipUnless(_phonopy_available(), "phonopy not installed")
class PhonopyPbcPreservationTests(unittest.TestCase):
    def test_ibrion6_preserves_non_periodic_pbc_flags(self) -> None:
        atoms = Atoms(
            symbols=["Ar", "Ar"],
            positions=[[4.0, 5.0, 5.0], [6.0, 5.0, 5.0]],
            cell=[15.0, 15.0, 15.0],
            pbc=[True, True, False],
        )
        calc = _PbcRecordingHarmonicCalculator(r0=2.0, k=1.0)
        atoms.calc = calc
        cfg = IncarConfig(
            EDIFFG=-0.05,
            NSW=0,
            ISIF=2,
            PSTRESS=0.0,
            IBRION=6,
            IVDW=0,
            TEBEG=0.0,
            TEEND=-1.0,
            POTIM=0.015,
            NBLOCK=1,
            MDALGO=3,
            ANDERSEN_PROB=0.0,
            LANGEVIN_GAMMA=np.array([10.0]),
            LANGEVIN_GAMMA_L=10.0,
            SMASS=-3.0,
            NFREE=2,
        )

        cwd = os.getcwd()
        with TemporaryDirectory() as td:
            os.chdir(td)
            try:
                with redirect_stdout(StringIO()):
                    run_phonons(atoms, calc, cfg)
            finally:
                os.chdir(cwd)

        self.assertGreater(len(calc.seen_pbcs), 1)
        self.assertTrue(all(p == (True, True, False) for p in calc.seen_pbcs))


if __name__ == "__main__":
    unittest.main()
