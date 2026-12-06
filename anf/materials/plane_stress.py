"""Orthotropic plane-stress constitutive law and its field-axis rotation.

Voigt order is ``[eps_1, eps_2, gamma_12]`` in the material axes. The reduced
stiffness ``Q`` follows the plane-stress orthotropic compliance (Hooke's law,
"Orthotropic materials") with the reciprocal ``nu21 = nu12 * E2 / E1``. The
field-axis stiffness ``Qbar(theta)`` follows the second-order tensor
transformation ``eps' = A eps A^T`` and ``sigma' = A sigma A^T``, which gives
``Qbar = Ms^-1 Q Me`` in Voigt form. Material axis 1 is rotated by ``theta``
(radians, right-handed about the field normal) from the field e1 axis.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "PlaneStressMaterial",
    "reduced_stiffness",
    "rotated_stiffness",
    "stability_violation",
    "voigt_rotations",
]


def stability_violation(young_modulus_1, young_modulus_2, poisson_ratio_12, shear_modulus_12):
    """Return why a plane-stress material is rejected, or ``None`` when it is stable.

    Acceptance: every modulus is finite and positive, and
    ``abs(nu12) < sqrt(E1 / E2)``. Non-finite inputs are rejected explicitly:
    comparing them with ``>`` alone would accept ``E1 = +inf`` and
    ``G12 = +inf``.
    """
    moduli = (young_modulus_1, young_modulus_2, poisson_ratio_12, shear_modulus_12)
    if not all(math.isfinite(value) for value in moduli):
        return "reject_nonfinite"
    if not (young_modulus_1 > 0 and young_modulus_2 > 0 and shear_modulus_12 > 0):
        return "reject_nonpositive_modulus"
    if not abs(poisson_ratio_12) < math.sqrt(young_modulus_1 / young_modulus_2):
        return "reject_poisson_out_of_bounds"
    return None


def reduced_stiffness(young_modulus_1, young_modulus_2, poisson_ratio_12, shear_modulus_12):
    """Orthotropic plane-stress reduced stiffness ``Q`` in the material axes."""
    nu21 = poisson_ratio_12 * young_modulus_2 / young_modulus_1
    denominator = 1.0 - poisson_ratio_12 * nu21
    stiffness = np.zeros((3, 3))
    stiffness[0, 0] = young_modulus_1 / denominator
    stiffness[1, 1] = young_modulus_2 / denominator
    stiffness[0, 1] = stiffness[1, 0] = poisson_ratio_12 * young_modulus_2 / denominator
    stiffness[2, 2] = shear_modulus_12
    return stiffness


def voigt_rotations(theta):
    """Strain and stress Voigt rotation matrices for axes rotated by ``theta`` about +e3.

    The rows of ``A`` are the new basis vectors in old components, so
    ``eps' = A eps A^T`` and ``sigma' = A sigma A^T``.
    """
    cosine, sine = math.cos(theta), math.sin(theta)
    basis = np.array([[cosine, sine], [-sine, cosine]])
    strain_rotation = np.zeros((3, 3))
    stress_rotation = np.zeros((3, 3))
    for column in range(3):
        strain_voigt = np.zeros(3)
        strain_voigt[column] = 1.0
        strain_tensor = np.array([[strain_voigt[0], strain_voigt[2] / 2.0],
                                  [strain_voigt[2] / 2.0, strain_voigt[1]]])
        rotated_strain = basis @ strain_tensor @ basis.T
        strain_rotation[:, column] = [rotated_strain[0, 0], rotated_strain[1, 1],
                                      2.0 * rotated_strain[0, 1]]
        stress_voigt = np.zeros(3)
        stress_voigt[column] = 1.0
        stress_tensor = np.array([[stress_voigt[0], stress_voigt[2]],
                                  [stress_voigt[2], stress_voigt[1]]])
        rotated_stress = basis @ stress_tensor @ basis.T
        stress_rotation[:, column] = [rotated_stress[0, 0], rotated_stress[1, 1],
                                      rotated_stress[0, 1]]
    return strain_rotation, stress_rotation


def rotated_stiffness(stiffness, theta):
    """Field-axis stiffness ``Qbar(theta)`` from the tensor transformation."""
    strain_rotation, stress_rotation = voigt_rotations(theta)
    return np.linalg.inv(stress_rotation) @ stiffness @ strain_rotation


@dataclass(frozen=True, slots=True)
class PlaneStressMaterial:
    """Homogeneous plane-stress material with an optional material-axis rotation.

    ``axis_angle`` is the right-handed rotation of material axis 1 from the
    field e1 axis about the field normal, in radians. ``transverse_shear_modulus``
    defaults to ``shear_modulus_12``; separating G13 from G23 is out of scope.
    """

    young_modulus_1: float
    young_modulus_2: float
    poisson_ratio_12: float
    shear_modulus_12: float
    axis_angle: float = 0.0
    transverse_shear_modulus: float | None = None

    def __post_init__(self):
        reason = stability_violation(self.young_modulus_1, self.young_modulus_2,
                                     self.poisson_ratio_12, self.shear_modulus_12)
        if reason is not None:
            raise ValueError(f"plane-stress material rejected: {reason}")
        if not math.isfinite(self.axis_angle):
            raise ValueError("plane-stress material rejected: reject_nonfinite_angle")
        if self.transverse_shear_modulus is None:
            object.__setattr__(self, "transverse_shear_modulus", self.shear_modulus_12)
        elif not (math.isfinite(self.transverse_shear_modulus)
                  and self.transverse_shear_modulus > 0):
            raise ValueError("plane-stress material rejected: reject_nonpositive_modulus")

    @classmethod
    def isotropic(cls, young_modulus, poisson_ratio, *, axis_angle=0.0,
                  transverse_shear_modulus=None):
        """Isotropic material with ``G12 = E / (2 (1 + nu))``."""
        if not -1.0 < poisson_ratio < 1.0:
            raise ValueError("plane-stress material rejected: reject_poisson_out_of_bounds")
        return cls(young_modulus, young_modulus, poisson_ratio,
                   young_modulus / (2.0 * (1.0 + poisson_ratio)),
                   axis_angle=axis_angle,
                   transverse_shear_modulus=transverse_shear_modulus)

    @property
    def poisson_ratio_21(self):
        """Reciprocal Poisson ratio ``nu21 = nu12 * E2 / E1``."""
        return self.poisson_ratio_12 * self.young_modulus_2 / self.young_modulus_1

    @property
    def reduced_stiffness(self):
        """``Q`` in the material axes."""
        return reduced_stiffness(self.young_modulus_1, self.young_modulus_2,
                                 self.poisson_ratio_12, self.shear_modulus_12)

    @property
    def rotated_stiffness(self):
        """``Qbar`` in the field axes."""
        return rotated_stiffness(self.reduced_stiffness, self.axis_angle)

    @property
    def compliance(self):
        """``S = Qbar^-1`` in the field axes."""
        return np.linalg.inv(self.rotated_stiffness)
