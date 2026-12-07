"""Laminated plate material layer: ply stacks and the ABD section matrices.

A laminate is a bottom-to-top stack of constant-thickness plies centred on
``z = 0`` (``plies[0]`` is the bottom ply). The kinematics follow the released
plate convention ``gamma = grad(w) - beta``, which fixes ``u = u0 - z*beta_x``
and ``eps(z) = eps0 - z*kappa`` with ``kappa = [beta_x,x, beta_y,y,
beta_x,y + beta_y,x]``. The section resultants are

    N = A eps0 - C kappa                     (membrane forces, N/m)
    M_kappa_conjugate = -C eps0 + D kappa    (reported moments, N*m/m)

where ``C`` is the classical coupling matrix ``B = sum Qbar_k t_k zbar_k``.
``M`` reduces to ``D kappa`` for a symmetric layup, matching the released
schema 1.8 ``element_moments`` semantics; literature values map as
``kappa_ours = -kappa_lit`` and ``M_ours = -M_lit``.

The transverse-shear integral ``A_s`` rotates the pair ``(gamma_13, gamma_23)``
with the same basis rows as the in-plane Voigt rotation. Strain and stress
share that transformation, so the field-axis modulus is
``A^T diag(g13, g23) A`` per ply. The layer holds no shear correction factor:
``kappa`` multiplies the assembled ``A_s`` at the element level.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .materials import PlaneStressMaterial, rotated_stiffness

__all__ = [
    "Laminate",
    "Ply",
    "laminate_abd",
    "ply_transverse_shear",
]

PLY_COUNT_CAP = 64


def _positive_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0.0)


@dataclass(frozen=True, slots=True)
class Ply:
    """One constant-thickness lamina: material, orientation and thickness.

    ``angle_deg`` is the layer orientation relative to the field ``e1`` axis
    (right-handed, counter-clockwise positive) in ``[-180, 180)`` degrees. The
    orientation lives on the ply, not on the material, so one material can
    serve plies at different angles. ``shear13``/``shear23`` default to the
    material's ``G12``.
    """

    material: PlaneStressMaterial
    angle_deg: float
    thickness: float
    shear13: float | None = None
    shear23: float | None = None

    def __post_init__(self):
        if self.shear13 is None:
            object.__setattr__(self, "shear13", self.material.shear_modulus_12)
        if self.shear23 is None:
            object.__setattr__(self, "shear23", self.material.shear_modulus_12)
        for name in ("thickness", "shear13", "shear23"):
            if not _positive_number(getattr(self, name)):
                raise ValueError(f"{name} must be a finite positive number")
        angle = self.angle_deg
        if (isinstance(angle, bool) or not isinstance(angle, (int, float))
                or not math.isfinite(angle)):
            raise ValueError("angle_deg must be a finite number")
        if not -180.0 <= angle < 180.0:
            raise ValueError("angle_deg must lie in [-180, 180) degrees")

    @property
    def angle(self):
        """Layer orientation in radians (right-handed about the field normal)."""
        return math.radians(self.angle_deg)


@dataclass(frozen=True, slots=True)
class Laminate:
    """A bottom-to-top ply stack centred on ``z = 0`` (``plies[0]`` at the bottom)."""

    plies: tuple[Ply, ...]

    def __post_init__(self):
        plies = tuple(self.plies)
        if not 1 <= len(plies) <= PLY_COUNT_CAP:
            raise ValueError(f"layup must hold 1..{PLY_COUNT_CAP} plies")
        object.__setattr__(self, "plies", plies)

    @property
    def thickness(self):
        """Total thickness; the mid-plane sits at ``z = 0``."""
        return sum(ply.thickness for ply in self.plies)

    def levels(self):
        """Yield ``(ply, lower, upper)`` from the bottom surface upward."""
        lower = -self.thickness / 2.0
        for ply in self.plies:
            upper = lower + ply.thickness
            yield ply, lower, upper
            lower = upper

    def rotated(self, ply):
        """Field-axis ``Qbar`` of one ply (public rotation, not mirrored)."""
        return rotated_stiffness(ply.material.reduced_stiffness, ply.angle)

    def abd(self):
        """Return ``(A, C, D, A_s)``; ``C`` is the classical coupling matrix ``B``.

        ``A = sum Qbar t`` (N/m), ``C = sum Qbar t zbar`` (N), ``D = sum Qbar
        (t zbar^2 + t^3/12)`` (N*m) and ``A_s = sum A_k^T diag(g13, g23) A_k t``
        (N/m), each over the plies of this stack.
        """
        membrane = np.zeros((3, 3))
        coupling = np.zeros((3, 3))
        bending = np.zeros((3, 3))
        shear = np.zeros((2, 2))
        for ply, lower, upper in self.levels():
            qbar = self.rotated(ply)
            thickness = upper - lower
            centre = 0.5 * (upper + lower)
            membrane += qbar * thickness
            coupling += qbar * thickness * centre
            bending += qbar * (thickness * centre ** 2 + thickness ** 3 / 12.0)
            shear += ply_transverse_shear(ply) * thickness
        return membrane, coupling, bending, shear

    def abd_cubic(self):
        """Return ``(A, C, D)`` from the interface sums (the source form).

        ``A = sum Qbar (h_k - h_{k-1})``, ``C = 1/2 sum Qbar (h_k^2 -
        h_{k-1}^2)`` and ``D = 1/3 sum Qbar (h_k^3 - h_{k-1}^3)``. Equivalent
        to :meth:`abd` up to rounding; the identity between the two forms is a
        frozen design anchor, so this form stays public for tests.
        """
        membrane = np.zeros((3, 3))
        coupling = np.zeros((3, 3))
        bending = np.zeros((3, 3))
        for ply, lower, upper in self.levels():
            qbar = self.rotated(ply)
            membrane += qbar * (upper - lower)
            coupling += qbar * (upper ** 2 - lower ** 2) / 2.0
            bending += qbar * (upper ** 3 - lower ** 3) / 3.0
        return membrane, coupling, bending


def ply_transverse_shear(ply):
    """2x2 field-axis transverse-shear modulus ``A^T diag(g13, g23) A`` of a ply.

    The shear pair ``(gamma_13, gamma_23)`` transforms with the same basis rows
    ``A = [[c, s], [-s, c]]`` as the in-plane Voigt rotation, and strain and
    stress share the transformation, giving the field-axis modulus above.
    """
    cosine, sine = math.cos(ply.angle), math.sin(ply.angle)
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    return rotation.T @ np.diag([ply.shear13, ply.shear23]) @ rotation


def laminate_abd(layup):
    """Return ``(A, C, D, A_s)`` of a :class:`Laminate` without a shear factor."""
    return layup.abd()
