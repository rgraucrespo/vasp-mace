"""Tests for elastic-modulus post-processing."""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
import numpy as np

from vasp_mace.elasticity import (
    EV_A3_TO_GPA,
    _append_elastic_outcar,
    _hashin_shtrikman_moduli,
    _modulus_row,
    _print_elastic_summary,
    run_elastic,
)
from vasp_mace.types_ import IncarConfig


class _LinearElasticCalculator(Calculator):
    """Analytical linear-elastic stress calculator for testing ``run_elastic``.

    Computes the infinitesimal strain from ``cell0`` to the deformed ASE cell
    (row-vector convention: ``cell = cell0 @ F.T``) and returns ``C @ eps_voigt``
    in eV/Å³. Also records whether any deformation introduced a rigid rotation.
    """

    implemented_properties = ["stress"]

    def __init__(self, cell0: np.ndarray, pos0: np.ndarray, C_GPa: np.ndarray) -> None:
        super().__init__()
        self.cell0 = np.asarray(cell0, dtype=float)
        self.pos0 = np.asarray(pos0, dtype=float)
        self.C_eVA3 = np.asarray(C_GPa, dtype=float) / EV_A3_TO_GPA
        self.max_rotation_norm = 0.0
        self.max_pos_error = 0.0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("stress",),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        cell = np.asarray(self.atoms.get_cell(), dtype=float)
        # ASE cells store lattice vectors as rows: cell = cell0 @ F.T
        F = np.linalg.solve(self.cell0, cell).T
        rot_part = 0.5 * (F - F.T)
        self.max_rotation_norm = max(
            self.max_rotation_norm, float(np.max(np.abs(rot_part)))
        )

        expected_pos = self.pos0 @ F.T
        pos_err = float(np.max(np.abs(self.atoms.get_positions() - expected_pos)))
        self.max_pos_error = max(self.max_pos_error, pos_err)

        eps = 0.5 * (F + F.T) - np.eye(3)
        eps_voigt = np.array(
            [
                eps[0, 0],
                eps[1, 1],
                eps[2, 2],
                2.0 * eps[1, 2],
                2.0 * eps[0, 2],
                2.0 * eps[0, 1],
            ],
            dtype=float,
        )
        self.results["stress"] = self.C_eVA3 @ eps_voigt


def _dummy_cfg() -> IncarConfig:
    return IncarConfig(
        EDIFFG=-0.05,
        NSW=0,
        ISIF=3,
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
    )


class HashinShtrikmanShearTests(unittest.TestCase):
    def test_isotropic_tensor_has_coincident_hs_shear_values(self) -> None:
        bulk_modulus = 120.0
        shear_modulus = 50.0
        lam = bulk_modulus - 2.0 * shear_modulus / 3.0
        tensor = np.array(
            [
                [lam + 2 * shear_modulus, lam, lam, 0, 0, 0],
                [lam, lam + 2 * shear_modulus, lam, 0, 0, 0],
                [lam, lam, lam + 2 * shear_modulus, 0, 0, 0],
                [0, 0, 0, shear_modulus, 0, 0],
                [0, 0, 0, 0, shear_modulus, 0],
                [0, 0, 0, 0, 0, shear_modulus],
            ]
        )

        lower, upper, midpoint = _hashin_shtrikman_moduli(tensor)

        self.assertAlmostEqual(lower[2], shear_modulus, places=4)
        self.assertAlmostEqual(upper[2], shear_modulus, places=4)
        self.assertAlmostEqual(midpoint[2], shear_modulus, places=4)
        expected_nu = (3 * bulk_modulus - 2 * shear_modulus) / (
            6 * bulk_modulus + 2 * shear_modulus
        )
        self.assertAlmostEqual(lower[4], expected_nu, places=4)
        self.assertAlmostEqual(upper[4], expected_nu, places=4)
        self.assertAlmostEqual(midpoint[4], expected_nu, places=4)

    def test_anisotropic_tensor_returns_ordered_bounds_and_midpoint(self) -> None:
        tensor = np.array(
            [
                [200, 120, 120, 0, 0, 0],
                [120, 200, 120, 0, 0, 0],
                [120, 120, 200, 0, 0, 0],
                [0, 0, 0, 100, 0, 0],
                [0, 0, 0, 0, 100, 0],
                [0, 0, 0, 0, 0, 100],
            ],
            dtype=float,
        )

        lower, upper, midpoint = _hashin_shtrikman_moduli(tensor)

        self.assertLess(lower[2], upper[2])
        self.assertAlmostEqual(midpoint[2], (lower[2] + upper[2]) / 2.0)
        self.assertGreater(lower[4], -1.0)
        self.assertLess(upper[4], 0.5)
        self.assertGreater(midpoint[4], -1.0)
        self.assertLess(midpoint[4], 0.5)

    def test_hs_shear_values_are_written_to_stdout_and_outcar(self) -> None:
        tensor = np.eye(6) * 100.0
        modulus_rows = [
            _modulus_row("Voigt", 80.0, 60.0),
            _modulus_row("Reuss", 70.0, 50.0),
            _modulus_row("Hill", 75.0, 55.0),
            _modulus_row("Hashin-Shtrikman lower", 74.0, 52.0),
            _modulus_row("Hashin-Shtrikman upper", 76.0, 54.0),
            _modulus_row("Hashin-Shtrikman midpoint", 75.0, 53.0),
        ]
        output = StringIO()
        with redirect_stdout(output):
            _print_elastic_summary(tensor, modulus_rows)

        self.assertIn(
            "Approximation                    K (GPa)",
            output.getvalue(),
        )
        self.assertIn("Hashin-Shtrikman lower", output.getvalue())

        with TemporaryDirectory() as directory:
            outcar_path = Path(directory) / "OUTCAR"
            _append_elastic_outcar(str(outcar_path), tensor, modulus_rows)

            self.assertIn(
                "POLYCRYSTALLINE ELASTIC MODULI (GPa)",
                outcar_path.read_text(),
            )
            self.assertIn(
                "Hashin-Shtrikman midpoint",
                outcar_path.read_text(),
            )


class RunElasticStrainTests(unittest.TestCase):
    def _assert_recovers_tensor(
        self, cell: np.ndarray, C_true_GPa: np.ndarray
    ) -> None:
        atoms = Atoms(
            symbols=["Si", "Si"],
            scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
            cell=cell,
            pbc=True,
        )
        pos0 = atoms.get_positions().copy()
        calc = _LinearElasticCalculator(cell, pos0, C_true_GPa)

        with TemporaryDirectory() as directory:
            outcar_path = Path(directory) / "OUTCAR"
            with redirect_stdout(StringIO()):
                C_computed = run_elastic(
                    atoms, calc, _dummy_cfg(), outcar_path=str(outcar_path)
                )
            outcar_text = outcar_path.read_text()

        np.testing.assert_allclose(C_computed, C_true_GPa, atol=1e-9, rtol=1e-9)
        self.assertLess(calc.max_rotation_norm, 1e-12)
        self.assertLess(calc.max_pos_error, 1e-12)
        self.assertIn("TOTAL ELASTIC MODULI (kBar)", outcar_text)

    def test_orthorhombic_cell_recovers_anisotropic_tensor(self) -> None:
        # Distinct lattice lengths (a != b != c) catch left-vs-right strain
        # multiplication in shear components (a/b and b/a scaling error).
        cell = np.diag([4.0, 7.0, 11.0])
        C_true = np.array(
            [
                [180.0, 62.0, 54.0, 0.0, 0.0, 0.0],
                [62.0, 210.0, 71.0, 0.0, 0.0, 0.0],
                [54.0, 71.0, 240.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 48.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 63.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 79.0],
            ],
            dtype=float,
        )
        self._assert_recovers_tensor(cell, C_true)

    def test_triclinic_cell_recovers_coupled_tensor(self) -> None:
        # Non-orthogonal cell catches lattice-vector mixing on both normal and
        # shear strains.
        cell = np.array(
            [
                [5.0, 0.0, 0.0],
                [-2.5, 4.3301270189, 0.0],
                [1.2, 0.8, 8.5],
            ],
            dtype=float,
        )
        C_true = np.array(
            [
                [190.0, 65.0, 58.0, 4.0, -3.0, 6.0],
                [65.0, 205.0, 61.0, -5.0, 2.0, -4.0],
                [58.0, 61.0, 225.0, 3.0, 5.0, -2.0],
                [4.0, -5.0, 3.0, 52.0, 2.5, -1.5],
                [-3.0, 2.0, 5.0, 2.5, 67.0, 3.5],
                [6.0, -4.0, -2.0, -1.5, 3.5, 74.0],
            ],
            dtype=float,
        )
        self._assert_recovers_tensor(cell, C_true)


if __name__ == "__main__":
    unittest.main()
