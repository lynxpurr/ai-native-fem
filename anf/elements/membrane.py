"""Bilinear Q4 plane-stress membrane element on an axis-aligned rectangle.

Nodal DOFs are ``[u, v]`` per node with corners counter-clockwise from the
lower-left corner (LL, LR, UR, UL), matching :mod:`anf.plate`. The 2x2 Gauss
rule is exact on rectangles. Full integration carries a known parasitic-shear
limitation in in-plane bending; that limitation is explicit and is not solved
here (no selective reduced integration, no incompatible modes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..materials import PlaneStressMaterial

# Single adapter for the private anf.plate matrix constructors: the generalized
# bending element below is their only consumer and anf/plate.py is never
# modified, so a plate refactor has exactly one seam to follow.
from ..plate import _SIGNS_X as _PLATE_SIGNS_X
from ..plate import _SIGNS_Y as _PLATE_SIGNS_Y
from ..plate import _curvature_matrix, _mitc4_shear_matrix

__all__ = ["MembraneQ4", "membrane_q4", "plate_centre_curvature", "plate_q4_general"]

_SIGNS_X = np.array([-1.0, 1.0, 1.0, -1.0])
_SIGNS_Y = np.array([-1.0, -1.0, 1.0, 1.0])


def _strain_displacement(width, height, xi, eta):
    """3x8 strain-displacement matrix ``B`` at ``(xi, eta)``."""
    dx = _SIGNS_X * (1.0 + _SIGNS_Y * eta) / (2.0 * width)
    dy = _SIGNS_Y * (1.0 + _SIGNS_X * xi) / (2.0 * height)
    strain_displacement = np.zeros((3, 8))
    strain_displacement[0, 0::2] = dx
    strain_displacement[1, 1::2] = dy
    strain_displacement[2, 0::2] = dy
    strain_displacement[2, 1::2] = dx
    return strain_displacement


def membrane_q4(width, height, thickness, stiffness):
    """8x8 membrane stiffness ``t * integral(B^T Qbar B)`` on a rectangle.

    ``stiffness`` is the field-axis ``Qbar``. Local DOF order is ``[u, v]`` per
    node with corners counter-clockwise from the lower-left corner.
    """
    points, weights = np.polynomial.legendre.leggauss(2)
    element = np.zeros((8, 8))
    for xi, weight_xi in zip(points, weights):
        for eta, weight_eta in zip(points, weights):
            strain_displacement = _strain_displacement(width, height, xi, eta)
            element += (thickness * weight_xi * weight_eta * width * height / 4.0
                        * (strain_displacement.T @ stiffness @ strain_displacement))
    return element


@dataclass(frozen=True, slots=True)
class MembraneQ4:
    """Q4 membrane element with a plane-stress material."""

    width: float
    height: float
    thickness: float
    material: PlaneStressMaterial

    def __post_init__(self):
        for name in ("width", "height", "thickness"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")

    def stiffness(self):
        """8x8 element stiffness in the field axes."""
        return membrane_q4(self.width, self.height, self.thickness,
                           self.material.rotated_stiffness)

    def strain_displacement(self, xi=0.0, eta=0.0):
        """3x8 strain-displacement matrix at ``(xi, eta)``."""
        return _strain_displacement(self.width, self.height, xi, eta)

    def strain(self, displacement, xi=0.0, eta=0.0):
        """Field-axis strain ``[eps_x, eps_y, gamma_xy]`` at ``(xi, eta)``."""
        displacement = np.asarray(displacement, dtype=float)
        if displacement.shape != (8,):
            raise ValueError("displacement must hold eight local DOFs [u, v] per node")
        return _strain_displacement(self.width, self.height, xi, eta) @ displacement

    def stress(self, displacement, xi=0.0, eta=0.0):
        """Field-axis stress ``[sigma_x, sigma_y, tau_xy]`` in Pa at ``(xi, eta)``."""
        return self.material.rotated_stiffness @ self.strain(displacement, xi, eta)

    def membrane_forces(self, displacement, xi=0.0, eta=0.0):
        """Membrane forces ``[Nx, Ny, Nxy] = t * sigma`` in N/m at ``(xi, eta)``."""
        return self.thickness * self.stress(displacement, xi, eta)


def plate_q4_general(width, height, bending, shear_coefficient, formulation):
    """12x12 plate element ``[w, beta_x, beta_y]`` with a general bending matrix.

    ``bending`` is ``Db = t^3 / 12 * Qbar`` and ``shear_coefficient`` is
    ``kappa * g_trans * t``. The curvature and MITC4 shear matrices come from
    :mod:`anf.plate` through the single import above; no matrix formula is
    duplicated here. Returns the element and the unit-pressure load vector.
    """
    points, weights = np.polynomial.legendre.leggauss(2)
    element = np.zeros((12, 12))
    unit_load = np.zeros(12)
    for xi, weight_xi in zip(points, weights):
        for eta, weight_eta in zip(points, weights):
            shape = (1.0 + _PLATE_SIGNS_X * xi) * (1.0 + _PLATE_SIGNS_Y * eta) / 4.0
            dx = _PLATE_SIGNS_X * (1.0 + _PLATE_SIGNS_Y * eta) / (2.0 * width)
            dy = _PLATE_SIGNS_Y * (1.0 + _PLATE_SIGNS_X * xi) / (2.0 * height)
            curvature = _curvature_matrix(dx, dy)
            if formulation == "mitc4_rectangle":
                transverse = _mitc4_shear_matrix(xi, eta, width, height)
            else:
                transverse = np.zeros((2, 12))
                transverse[0, ::3] = dx
                transverse[1, ::3] = dy
                transverse[0, 1::3] = -shape
                transverse[1, 2::3] = -shape
            measure = weight_xi * weight_eta * width * height / 4.0
            element += measure * (curvature.T @ bending @ curvature
                                  + shear_coefficient * transverse.T @ transverse)
            unit_load[::3] += measure * shape
    return element, unit_load


def plate_centre_curvature(width, height):
    """3x12 curvature matrix at the element centre ``xi = eta = 0``."""
    return _curvature_matrix(_PLATE_SIGNS_X / (2.0 * width), _PLATE_SIGNS_Y / (2.0 * height))
