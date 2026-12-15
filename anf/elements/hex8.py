"""Trilinear 8-node hexahedral solid element with 2x2x2 full integration.

Nodal DOFs are ``[ux, uy, uz]`` per node with corners numbered bottom-face
counter-clockwise seen from +z (nodes 1-4) and the top face carrying the same
``(xi, eta)`` signs (node 5 above node 1). Strains use the engineering Voigt
order ``[eps_x, eps_y, eps_z, gamma_xy, gamma_yz, gamma_xz]``. ``Full`` in
:class:`Hex8Full` refers to the integration rule only: the element formula
carries no stabilization or tunable coefficient, and the locking limitations
of fully integrated hexahedra are explicit rather than corrected.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["ElementGeometryError", "Hex8Full", "MaterialRangeError",
           "hex8_gauss_strain_operators", "hex8_shape", "hex8_stiffness",
           "hex8_strain", "isotropic_d"]

# 8-corner natural coordinates: bottom face counter-clockwise seen from +z,
# then the top face with the same (xi, eta) signs (node 5 above node 1).
_HEX8_CORNERS = np.array([
    [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
])
_GAUSS_POINTS = np.polynomial.legendre.leggauss(2)[0]  # +-1/sqrt(3), weights 1

# Face parametrisation: the two in-plane natural coordinates in cyclic order
# (xi,eta -> +zeta; eta,zeta -> +xi; zeta,xi -> +eta) and the face sign.
_FACE_PARAMS = {
    "z_min": (0, 1, 2, -1.0), "z_max": (0, 1, 2, +1.0),
    "x_min": (1, 2, 0, -1.0), "x_max": (1, 2, 0, +1.0),
    "y_min": (2, 0, 1, -1.0), "y_max": (2, 0, 1, +1.0),
}

# Relative detJ floor: double precision rounds detJ at roughly eps * span^3,
# a healthy element sits near span^3 / 8, so the floor only intercepts
# degeneracy that rounding could mask. The design record fixes the factor.
_JACOBIAN_FLOOR_FACTOR = 1.0e-12


class ElementGeometryError(ValueError):
    """Hex8 coordinates rejected by the geometry rules of this element."""


class MaterialRangeError(ValueError):
    """Material constants outside the positive-definite isotropic range."""


def hex8_shape(xi, eta, zeta):
    """Trilinear shape values (8,) and natural derivatives (8, 3).

    Derivative columns are ``[d/dxi, d/deta, d/dzeta]``.
    """
    corner = _HEX8_CORNERS
    factors = 1.0 + corner * (xi, eta, zeta)          # (8, 3)
    values = 0.125 * factors[:, 0] * factors[:, 1] * factors[:, 2]
    derivs = np.column_stack([
        0.125 * corner[:, 0] * factors[:, 1] * factors[:, 2],
        0.125 * factors[:, 0] * corner[:, 1] * factors[:, 2],
        0.125 * factors[:, 0] * factors[:, 1] * corner[:, 2],
    ])
    return values, derivs


def _check_coordinates(coordinates):
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.shape != (8, 3):
        raise ElementGeometryError(
            f"hex8 coordinates must have shape (8, 3), got {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ElementGeometryError("hex8 coordinates must all be finite")
    for first in range(8):
        for second in range(first + 1, 8):
            if np.array_equal(coordinates[first], coordinates[second]):
                raise ElementGeometryError(
                    f"hex8 nodes {first + 1} and {second + 1} coincide")
    return coordinates


def isotropic_d(young, poisson):
    """6x6 3D isotropic D in Voigt order [ex, ey, ez, gxy, gyz, gxz]."""
    for name, value in (("young_modulus", young), ("poisson_ratio", poisson)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise MaterialRangeError(f"{name} must be a finite real number")
    if young <= 0:
        raise MaterialRangeError("young_modulus must be positive")
    if not -1.0 < poisson < 0.5:
        raise MaterialRangeError("poisson_ratio must satisfy -1 < nu < 0.5")
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    d = np.zeros((6, 6))
    d[:3, :3] = lame
    np.fill_diagonal(d[:3, :3], lame + 2.0 * shear)
    np.fill_diagonal(d[3:, 3:], shear)
    return d


def _jacobian_floor(coordinates):
    spans = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    return _JACOBIAN_FLOOR_FACTOR * float(spans.max()) ** 3


def _gauss_state(coordinates):
    """Yield (values, physical derivatives, determinant) per Gauss point."""
    coordinates = _check_coordinates(coordinates)
    floor = _jacobian_floor(coordinates)
    for xi in _GAUSS_POINTS:
        for eta in _GAUSS_POINTS:
            for zeta in _GAUSS_POINTS:
                values, natural = hex8_shape(xi, eta, zeta)
                jacobian = coordinates.T @ natural          # (3, 3)
                determinant = float(np.linalg.det(jacobian))
                if not math.isfinite(determinant) or determinant <= 0.0 \
                        or determinant < floor:
                    raise ElementGeometryError(
                        "hex8 jacobian determinant must stay above "
                        f"{floor:.3e} at every Gauss point, got {determinant!r}")
                physical = natural @ np.linalg.inv(jacobian)  # (8, 3) dN/dx
                yield values, physical, determinant


def _strain_displacement(physical):
    """6x24 B matrix from physical shape derivatives (8, 3)."""
    b = np.zeros((6, 24))
    for node in range(8):
        col = 3 * node
        dx, dy, dz = physical[node]
        b[0, col] = dx
        b[1, col + 1] = dy
        b[2, col + 2] = dz
        b[3, col] = dy
        b[3, col + 1] = dx
        b[4, col + 1] = dz
        b[4, col + 2] = dy
        b[5, col] = dz
        b[5, col + 2] = dx
    return b


def hex8_stiffness(coordinates, d_matrix):
    """24x24 element stiffness, full 2x2x2 Gauss integration."""
    element = np.zeros((24, 24))
    for _, physical, determinant in _gauss_state(coordinates):
        b = _strain_displacement(physical)
        element += determinant * (b.T @ d_matrix @ b)
    return element


def hex8_gauss_strain_operators(coordinates):
    """Per-Gauss-point ``(B (6,24), detJ)`` pairs in the frozen 2x2x2 order.

    Additive public helper (ANF-019 design record D29-5): the same strain
    operators ``hex8_stiffness`` integrates, exposed so inelastic elements
    share the frozen kinematics without touching the linear path.  The order
    is the lexicographic ``(xi, eta, zeta)`` loop of ``_gauss_state`` and the
    geometry rules (coincidence, finite, detJ floor) run eagerly.
    """
    return [(_strain_displacement(physical), determinant)
            for _, physical, determinant in _gauss_state(coordinates)]


def hex8_strain(coordinates, displacement, xi, eta, zeta):
    """Voigt strain at an arbitrary natural point for 24 local DOFs."""
    displacement = np.asarray(displacement, dtype=float)
    if displacement.shape != (24,):
        raise ValueError("displacement must hold 24 local DOFs [ux, uy, uz] per node")
    _, natural = hex8_shape(xi, eta, zeta)
    jacobian = _check_coordinates(coordinates).T @ natural
    physical = natural @ np.linalg.inv(jacobian)
    return _strain_displacement(physical) @ displacement


def hex8_body_load(coordinates, body):
    """Consistent nodal loads (24,) for a uniform body force (N/m^3)."""
    loads = np.zeros((8, 3))
    for values, _, determinant in _gauss_state(coordinates):
        loads += (determinant * values)[:, None] * np.asarray(body, dtype=float)
    return loads.reshape(24)


def hex8_face_load(coordinates, face, pressure):
    """Consistent nodal loads (24,) for pressure on one natural face.

    Positive pressure acts against the outward normal, so the traction is
    ``-pressure * n_out`` and the surface measure vector is
    ``sign * (dr_u x dr_v)`` with the cyclic parametrisation in _FACE_PARAMS.
    """
    if face not in _FACE_PARAMS:
        raise ValueError(f"unknown hex8 face {face!r}")
    coordinates = _check_coordinates(coordinates)
    axis_u, axis_v, fixed, sign = _FACE_PARAMS[face]
    loads = np.zeros(24)
    for u in _GAUSS_POINTS:
        for v in _GAUSS_POINTS:
            point = [0.0, 0.0, 0.0]
            point[axis_u] = u
            point[axis_v] = v
            point[fixed] = sign
            values, natural = hex8_shape(*point)
            r_u = coordinates.T @ natural[:, axis_u]
            r_v = coordinates.T @ natural[:, axis_v]
            measure = sign * np.cross(r_u, r_v)
            for node in range(8):
                loads[3 * node:3 * node + 3] += (-pressure) * values[node] * measure
    return loads


class Hex8Full:
    """Fully integrated Hex8 solid element with a 3D isotropic material.

    ``coordinates`` is the (8, 3) node positions array in the frozen corner
    order; the geometry rules run eagerly and the material pair through
    :func:`isotropic_d`, so both ValueError families raise on construction.
    """

    def __init__(self, coordinates, young_modulus, poisson_ratio):
        self.coordinates = _check_coordinates(coordinates)
        self._d = isotropic_d(young_modulus, poisson_ratio)

    @property
    def d_matrix(self):
        """The validated 6x6 isotropic constitutive matrix."""
        return self._d

    def stiffness(self):
        """24x24 element stiffness, full 2x2x2 Gauss integration."""
        return hex8_stiffness(self.coordinates, self._d)

    def strain(self, displacement, xi=0.0, eta=0.0, zeta=0.0):
        """Voigt strain at ``(xi, eta, zeta)`` for 24 local DOFs."""
        return hex8_strain(self.coordinates, displacement, xi, eta, zeta)

    def stress(self, displacement, xi=0.0, eta=0.0, zeta=0.0):
        """Voigt stress in Pa at ``(xi, eta, zeta)`` for 24 local DOFs."""
        return self._d @ self.strain(displacement, xi, eta, zeta)

    def body_load(self, body):
        """Consistent nodal loads (24,) for a uniform body force (N/m^3)."""
        return hex8_body_load(self.coordinates, body)

    def face_load(self, face, pressure):
        """Consistent nodal loads (24,) for pressure on one natural face."""
        return hex8_face_load(self.coordinates, face, pressure)
