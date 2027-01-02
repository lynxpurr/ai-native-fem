"""Zig-zag laminated plate: smooth cubic through-thickness plus free hats.

Schema 1.15 ``laminated_plate_zz`` (design record D43): a 4-node quadrilateral
plate whose in-plane displacements expand through the thickness as

    u_x(z) = u0 + u1 z + u2 z^2 + u3 z^3 + sum_m c_m H_m(z)
    u_y(z) = v0 + v1 z + v2 z^2 + v3 z^3 + sum_m d_m H_m(z)
    w      = w0                             (eps_z = 0, plate reduction)

where ``H_m`` is the piecewise-affine hat that equals one at interior
interface ``z_m`` and zero at every other interface node, so the kinks are
free node DOFs (no constraint elimination) and every basis is C0 across the
interfaces by construction.  Cross-ply plies at 0/90 degrees with equal
thicknesses; the transverse shear carries ``ks = 1`` (no correction factor:
the per-layer freedom absorbs it), matching the accepted design record
(D43-2: smooth cubic + free hats beat the kink-only family on the tau
profile).

Nodal DOFs per node are ``[ux0..ux3, cx1..cx_{n-1}, uy0..uy3, cy1..cy_{n-1},
w]`` (``n`` = ply count), i.e. ``n + 3`` basis functions per side plus ``w``,
``2n + 7`` DOFs in all (13 for a three-ply stack).  Element matrices
integrate the weak form exactly: 2x2 Gauss in-plane (bilinear products) and
4-point Gauss per layer through the thickness (the basis products reach
degree six).  The result carries per-ply surface stresses and transverse
shear (constitutive recovery at the element centre); the transverse normal
stress is a separate equilibrium recovery, never a constitutive output:
:func:`recover_zz_field` returns the :class:`ZZField` through-thickness
profiles.  ``verification_status`` stays ``solved_unverified``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import struct
from zipfile import BadZipFile
import zlib

import numpy as np

from ._linear import MAX_RELATIVE_RESIDUAL, relative_residual
from .artifacts import _HEADER_LIMIT, _read_arrays, _read_regular, _require_directory
from .assembly import DenseAssembly
from .fields import _scaled_residual, _stability_checked_solve, _versions
from .laminates import Laminate, _laminate_from, ply_transverse_shear
from .materials import voigt_rotations
from .model import (
    ModelValidationError,
    _zigzag_pattern_fixed,
    canonical_laminated_plate_zz_buckling_input_hash,
    canonical_laminated_plate_zz_input_hash,
    canonical_laminated_plate_zz_modal_input_hash,
    validate_laminated_plate_zz_buckling_model,
    validate_laminated_plate_zz_model,
    validate_laminated_plate_zz_modal_model,
)
from .structures import StructureSolveError
from .verification import _json

__all__ = [
    "ZigZagLayout",
    "PlateZigZagResult",
    "PlateZigZagModalResult",
    "PlateZigZagBucklingResult",
    "ZZField",
    "ZigZagBucklingSolveError",
    "solve_laminated_plate_zigzag",
    "solve_laminated_plate_zigzag_modal",
    "solve_laminated_plate_zigzag_buckling",
    "save_zigzag_modal_result",
    "load_zigzag_modal_result",
    "save_zigzag_buckling_result",
    "load_zigzag_buckling_result",
    "recover_zz_field",
    "transverse_shear_profile",
    "zigzag_element",
]

# Through-thickness basis: global powers 1..z^3 then the interior hats.
_GLOBAL_POWERS = 4
_Z_GAUSS = 4          # z-integration order per layer (exact to degree 7)
_XY_GAUSS = 2         # in-plane integration order (exact to degree 3)
# Corner signs of the Q4 parent element, counter-clockwise from lower-left.
_SIGNS_X = np.array([-1.0, 1.0, 1.0, -1.0])
_SIGNS_Y = np.array([-1.0, -1.0, 1.0, 1.0])


def _poly_eval(coeffs, z):
    """Ascending polynomial evaluated at ``z`` (an absent layer is zero)."""
    total = 0.0
    for power, value in enumerate(coeffs):
        total += value * z ** power
    return total


def _poly_derivative(coeffs):
    """Ascending coefficients of the derivative (constants map to ``[]``)."""
    if len(coeffs) <= 1:
        return np.zeros(0)
    return np.asarray(coeffs[1:], dtype=float) * np.arange(1, len(coeffs))


def zigzag_basis(ply_count, thickness):
    """Per-layer polynomial coefficients of the through-thickness basis.

    Returns ``(basis, levels)`` where ``basis[a]`` is a dict
    ``{layer_index: ascending coefficients}`` (an absent layer means the
    function is identically zero there) and ``levels`` are the interface
    ``z`` values ``z_0..z_n``.  Index ``a`` runs over ``[1, z, z^2, z^3]``
    then the hats of the interior interfaces ``z_1..z_{n-1}``.
    """
    levels = np.linspace(-thickness / 2.0, thickness / 2.0, ply_count + 1)
    step = thickness / ply_count
    basis = [{layer: np.array([0.0] * power + [1.0])
              for layer in range(ply_count)}
             for power in range(_GLOBAL_POWERS)]
    for node in range(1, ply_count):          # hats on layers node-1 and node
        basis.append({node - 1: np.array([-levels[node - 1] / step, 1.0 / step]),
                      node: np.array([levels[node + 1] / step, -1.0 / step])})
    return basis, levels


@dataclass(frozen=True)
class ZigZagLayout:
    """Mesh, through-thickness basis and DOF layout of a zig-zag plate.

    The basis table is derived in ``__post_init__`` and stays private;
    evaluation goes through :meth:`basis_value` and :meth:`basis_slope`.
    """

    lx: float
    ly: float
    nx: int
    ny: int
    thickness: float
    ply_count: int
    origin: tuple
    e1: tuple
    e2: tuple
    e3: tuple

    def __post_init__(self):
        object.__setattr__(self, "_basis",
                           zigzag_basis(self.ply_count, self.thickness)[0])

    @property
    def per_node(self):
        """DOFs per node: two sides of ``n + 3`` basis functions plus ``w``."""
        return 2 * self.side + 1

    @property
    def side(self):
        """Basis functions per side: the four globals plus the interior hats.

        ``4 + (n - 1) = n + 3``: the global powers plus the hats of the
        ``n - 1`` interior interfaces (the two face interfaces carry no hat).
        """
        return self.ply_count + _GLOBAL_POWERS - 1

    @property
    def node_count(self):
        """Number of mesh nodes."""
        return (self.nx + 1) * (self.ny + 1)

    @property
    def element_count(self):
        """Number of rectangular elements."""
        return self.nx * self.ny

    @property
    def dof_count(self):
        """Total field-axis DOF count."""
        return self.per_node * self.node_count

    def dof_names(self):
        """Per-node DOF names ``[ux0..ux3, cx*, uy0..uy3, cy*, w]``."""
        names = [f"ux{a}" for a in range(_GLOBAL_POWERS)]
        names += [f"cx{m}" for m in range(1, self.ply_count)]
        names += [f"uy{a}" for a in range(_GLOBAL_POWERS)]
        names += [f"cy{m}" for m in range(1, self.ply_count)]
        names.append("w")
        assert len(names) == self.per_node
        return tuple(names)

    def dof_labels(self):
        """DOF labels such as ``node3/uy1`` in global DOF order."""
        names = self.dof_names()
        return tuple(f"node{node}/{name}"
                     for node in range(self.node_count) for name in names)

    def coordinates(self):
        """Field-axis node coordinates, shape ``(node_count, 2)``."""
        x = np.arange(self.nx + 1) * self.lx / self.nx
        y = np.arange(self.ny + 1) * self.ly / self.ny
        grid_x, grid_y = np.meshgrid(x, y)
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])

    def global_coordinates(self):
        """Global node coordinates, shape ``(node_count, 3)``."""
        basis = np.asarray([self.e1, self.e2], dtype=float)
        return self.coordinates() @ basis

    def element_nodes(self, i, j):
        """Corner node indices counter-clockwise from the lower-left corner."""
        width = self.nx + 1
        return (j * width + i, j * width + i + 1,
                (j + 1) * width + i + 1, (j + 1) * width + i)

    def elements(self):
        """Element connectivity, shape ``(element_count, 4)``."""
        return np.array([self.element_nodes(i, j)
                         for j in range(self.ny) for i in range(self.nx)])

    def to_global(self, field_vector):
        """Map field-axis components ``(..., 3)`` to global axes."""
        basis = np.asarray([self.e1, self.e2, self.e3], dtype=float)
        return np.asarray(field_vector, dtype=float) @ basis

    def layer_of(self, z):
        """Index of the layer containing ``z`` (0-based from the bottom)."""
        step = self.thickness / self.ply_count
        index = int(math.floor((z + self.thickness / 2.0) / step))
        return min(max(index, 0), self.ply_count - 1)

    def basis_value(self, index, layer, z):
        """``p_index(z)``; both sides share one z basis."""
        return _poly_eval(self._basis[index].get(layer, np.zeros(0)), z)

    def basis_slope(self, index, layer, z):
        """``p_index'(z)``; both sides share one z basis."""
        return _poly_eval(
            _poly_derivative(self._basis[index].get(layer, np.zeros(0))), z)


def zigzag_element(width, height, laminate):
    """Zig-zag element stiffness in :class:`ZigZagLayout`'s interleaved layout.

    ``laminate`` is the :class:`~anf.laminates.Laminate` stack.  The weak form
    integrates the in-plane strain block ``Qbar_k`` together with the
    field-axis transverse shear block of each ply
    (:func:`anf.laminates.ply_transverse_shear`; ``ks = 1``).  The integration is
    exact: 2x2 Gauss in-plane and 4-point Gauss per layer through the
    thickness (the basis products reach degree six).
    """
    ply_count = len(laminate.plies)
    basis = zigzag_basis(ply_count, laminate.thickness)[0]
    per_node = 2 * (ply_count + _GLOBAL_POWERS - 1) + 1
    side = ply_count + _GLOBAL_POWERS - 1
    size = 4 * per_node
    element = np.zeros((size, size))
    xy_points, xy_weights = np.polynomial.legendre.leggauss(_XY_GAUSS)
    z_points, z_weights = np.polynomial.legendre.leggauss(_Z_GAUSS)
    for layer, (ply, lower, upper) in enumerate(laminate.levels()):
        constitutive = np.zeros((5, 5))
        constitutive[:3, :3] = laminate.rotated(ply)
        constitutive[3:, 3:] = ply_transverse_shear(ply)
        span = (upper - lower) / 2.0
        centre = (upper + lower) / 2.0
        for zeta, weight_z in zip(z_points, z_weights):
            z = centre + span * zeta
            for xi, weight_xi in zip(xy_points, xy_weights):
                for eta, weight_eta in zip(xy_points, xy_weights):
                    shape = (1.0 + _SIGNS_X * xi) * (1.0 + _SIGNS_Y * eta) / 4.0
                    d_x = _SIGNS_X * (1.0 + _SIGNS_Y * eta) / (2.0 * width)
                    d_y = _SIGNS_Y * (1.0 + _SIGNS_X * xi) / (2.0 * height)
                    strain = np.zeros((5, size))
                    for node in range(4):
                        x_base = node * per_node
                        y_base = x_base + side
                        w_base = y_base + side
                        for index in range(side):
                            value = _poly_eval(basis[index].get(
                                layer, np.zeros(0)), z)
                            slope = _poly_eval(_poly_derivative(basis[
                                index].get(layer, np.zeros(0))), z)
                            strain[0, x_base + index] = d_x[node] * value
                            strain[2, x_base + index] = d_y[node] * value
                            strain[3, x_base + index] = shape[node] * slope
                            strain[1, y_base + index] = d_y[node] * value
                            strain[2, y_base + index] = d_x[node] * value
                            strain[4, y_base + index] = shape[node] * slope
                        strain[3, w_base] = d_x[node]
                        strain[4, w_base] = d_y[node]
                    measure = (weight_xi * weight_eta * width * height / 4.0
                               * weight_z * span)
                    element += measure * (strain.T @ constitutive @ strain)
    return element


def zigzag_unit_load(width, height):
    """Consistent nodal loads of unit uniform pressure, one ``w`` value per node.

    Every corner shape integrates to a quarter of the element area, so each
    entry equals ``width * height / 4`` in the interleaved layout.
    """
    return np.full(4, width * height / 4.0)


def zigzag_element_mass(width, height, laminate, densities):
    """Consistent mass element, the companion assembly of :func:`zigzag_element`.

    The kinetic energy ``integral of rho_ply (u_x^2 + u_y^2 + w^2) dV``
    puts ``rho * I_3`` on the displacement components — there are no
    ux/uy/w cross terms — and the z-weighted basis products carry the
    rotary inertia of the through-thickness expansion automatically (no
    reduction, no lumping).  ``densities`` is one ``rho_ply`` per layer,
    bottom to top.  The integration follows the stiffness exactly: 2x2
    Gauss in-plane and 4-point Gauss per layer through the thickness on
    the same measure, so the two assemblies share one skeleton.
    """
    ply_count = len(laminate.plies)
    basis = zigzag_basis(ply_count, laminate.thickness)[0]
    per_node = 2 * (ply_count + _GLOBAL_POWERS - 1) + 1
    side = ply_count + _GLOBAL_POWERS - 1
    size = 4 * per_node
    mass = np.zeros((size, size))
    xy_points, xy_weights = np.polynomial.legendre.leggauss(_XY_GAUSS)
    z_points, z_weights = np.polynomial.legendre.leggauss(_Z_GAUSS)
    for layer, (_, lower, upper) in enumerate(laminate.levels()):
        span = (upper - lower) / 2.0
        centre = (upper + lower) / 2.0
        for zeta, weight_z in zip(z_points, z_weights):
            z = centre + span * zeta
            values = np.array([_poly_eval(basis[index].get(layer, np.zeros(0)), z)
                               for index in range(side)])
            products = np.outer(values, values)
            for xi, weight_xi in zip(xy_points, xy_weights):
                for eta, weight_eta in zip(xy_points, xy_weights):
                    shape = (1.0 + _SIGNS_X * xi) * (1.0 + _SIGNS_Y * eta) / 4.0
                    scale = densities[layer] * (
                        weight_xi * weight_eta * width * height / 4.0
                        * weight_z * span)
                    pairs = scale * np.outer(shape, shape)
                    for a in range(4):
                        for b in range(4):
                            block = pairs[a, b]
                            xa, xb = a * per_node, b * per_node
                            # ux and uy blocks share one z basis; the w pair
                            # is constant through the thickness
                            mass[xa:xa + side, xb:xb + side] += block * products
                            mass[xa + side:xa + 2 * side,
                                 xb + side:xb + 2 * side] += block * products
                            mass[xa + 2 * side, xb + 2 * side] += block
    return mass


def transverse_shear_profile(layout, displacement, laminate, x, z_values):
    """Field-axis ``tau_xz(x, z)`` of a solved layout on a ``z`` grid.

    ``x`` is a field-axis coordinate; the element containing ``x`` in row
    ``ny // 2`` supplies the shape functions, evaluated on the centre line
    ``y = ly / 2`` — the centre of that row for an odd ``ny``, its bottom
    edge for an even one (the field is row-discontinuous there; the value
    is the row-above side).  ``tau_xz`` is the constitutive
    ``G_xz,k (d(u_x)/dz + d(w)/dx)`` with the field-axis x-z modulus of the
    layer containing ``z``.
    """
    displacement = np.asarray(displacement, dtype=float)
    per_node = layout.per_node
    side = layout.side
    row = layout.ny // 2
    width = layout.lx / layout.nx
    column = min(max(int(math.floor(x / width)), 0), layout.nx - 1)
    nodes = layout.element_nodes(column, row)
    xi = 2.0 * (x - (column + 0.5) * width) / width
    if layout.ny % 2:
        # the centre line is the centre of row ny // 2
        shape = (1.0 + _SIGNS_X * xi) / 4.0
        d_x = _SIGNS_X / (2.0 * width)
    else:
        # the centre line is the bottom edge of row ny // 2: only the
        # bottom-edge nodes carry weight (the top-edge shape is zero)
        shape = np.where(_SIGNS_Y < 0.0, (1.0 + _SIGNS_X * xi) / 2.0, 0.0)
        d_x = np.where(_SIGNS_Y < 0.0, _SIGNS_X / width, 0.0)
    levels = list(laminate.levels())
    field_gxz = [ply_transverse_shear(ply)[0, 0] for ply, _, _ in levels]
    values = np.empty(len(z_values))
    for position, z in enumerate(z_values):
        layer = layout.layer_of(z)
        gamma = 0.0
        for node in range(4):
            x_base = per_node * nodes[node]
            w_index = x_base + 2 * side
            gamma += d_x[node] * displacement[w_index]
            for index in range(side):
                slope = layout.basis_slope(index, layer, z)
                gamma += shape[node] * displacement[x_base + index] * slope
        values[position] = field_gxz[layer] * gamma
    return values


@dataclass(frozen=True, slots=True)
class ZZField:
    """Through-thickness field profiles of one zig-zag solve.

    ``tau_xz(z)`` is the constitutive field-axis transverse shear and
    ``sigma_x(z)`` the constitutive in-plane stress of the layer containing
    ``z``; ``sigma_z(z)`` is the equilibrium-recovered transverse normal
    stress (integrated from the traction-free top face, never the
    constitutive value).  ``levels`` carries the interface ``z`` values
    bottom-to-top and ``ply_angles_deg`` the orientations of the layers
    between them.
    """

    x: float
    z_values: np.ndarray
    levels: np.ndarray
    ply_angles_deg: tuple
    tau_xz: np.ndarray
    sigma_x: np.ndarray
    sigma_z: np.ndarray


def _inplane_stress_profile(layout, displacement, laminate, x, z_values):
    """Field-axis ``sigma_x(x, y = ly/2, z)`` of the layer containing ``z``.

    Constitutive recovery on the strip centre line: the layer strains go
    through that ply's rotated in-plane stiffness, exactly as the element
    centre recovery of :func:`_element_centre_recovery` does at
    ``xi = eta = 0``.
    """
    displacement = np.asarray(displacement, dtype=float)
    per_node = layout.per_node
    side = layout.side
    row = layout.ny // 2
    width = layout.lx / layout.nx
    height = layout.ly / layout.ny
    column = min(max(int(math.floor(x / width)), 0), layout.nx - 1)
    nodes = layout.element_nodes(column, row)
    xi = 2.0 * (x - (column + 0.5) * width) / width
    if layout.ny % 2:
        # the centre line is the centre of row ny // 2 (see
        # transverse_shear_profile for the even-ny edge evaluation)
        d_x = _SIGNS_X / (2.0 * width)
    else:
        d_x = np.where(_SIGNS_Y < 0.0, _SIGNS_X / width, 0.0)
    d_y = _SIGNS_Y * (1.0 + _SIGNS_X * xi) / (2.0 * height)
    qbars = [laminate.rotated(ply) for ply, _, _ in laminate.levels()]
    values = np.empty(len(z_values))
    for position, z in enumerate(z_values):
        layer = layout.layer_of(z)
        strain = np.zeros(3)
        for node in range(4):
            x_base = per_node * nodes[node]
            y_base = x_base + side
            x_slice = displacement[x_base:x_base + side]
            y_slice = displacement[y_base:y_base + side]
            ux_z = 0.0
            uy_z = 0.0
            for index in range(side):
                value = layout.basis_value(index, layer, z)
                ux_z += x_slice[index] * value
                uy_z += y_slice[index] * value
            strain[0] += d_x[node] * ux_z
            strain[1] += d_y[node] * uy_z
            strain[2] += d_y[node] * ux_z + d_x[node] * uy_z
        values[position] = qbars[layer][0, :] @ strain
    return values


def _transverse_shear_y_profile(layout, displacement, laminate, x, row,
                                z_values):
    """Field-axis ``tau_yz(x, y = (row + 0.5) * height, z)`` of a solved layout.

    The y-side twin of :func:`transverse_shear_profile`: the same
    row-centre evaluation with the y-side DOFs and the field-axis y-z
    modulus of the layer containing ``z``.
    """
    displacement = np.asarray(displacement, dtype=float)
    per_node = layout.per_node
    side = layout.side
    width = layout.lx / layout.nx
    height = layout.ly / layout.ny
    column = min(max(int(math.floor(x / width)), 0), layout.nx - 1)
    nodes = layout.element_nodes(column, row)
    xi = 2.0 * (x - (column + 0.5) * width) / width
    shape = (1.0 + _SIGNS_X * xi) / 4.0
    d_y = _SIGNS_Y * (1.0 + _SIGNS_X * xi) / (2.0 * height)
    field_gyz = [ply_transverse_shear(ply)[1, 1]
                 for ply, _, _ in laminate.levels()]
    values = np.empty(len(z_values))
    for position, z in enumerate(z_values):
        layer = layout.layer_of(z)
        gamma = 0.0
        for node in range(4):
            y_base = per_node * nodes[node] + side
            w_index = y_base + side
            gamma += d_y[node] * displacement[w_index]
            for index in range(side):
                slope = layout.basis_slope(index, layer, z)
                gamma += shape[node] * displacement[y_base + index] * slope
        values[position] = field_gyz[layer] * gamma
    return values


def recover_zz_field(result, *, x, z_values=None):
    """Recover the through-thickness field profiles of a solved zig-zag plate.

    Returns a :class:`ZZField` evaluated at the field-axis coordinate ``x``
    on the centre line ``y = ly / 2`` — the calibre and restriction of
    :func:`transverse_shear_profile`, which this recovery builds on.
    ``tau_xz(z)`` and ``sigma_x(z)`` are constitutive; ``sigma_z(z)`` is the
    equilibrium recovery (the accepted design record cites the thin-limit
    blow-up of the constitutive ``sigma_z``): it integrates the transverse
    shear divergence from the traction-free top face,

        ``sigma_z(z) = integral from z to z_top of
        (d(tau_xz)/dx + d(tau_yz)/dy) dz'``

    — both terms of the two-dimensional z-equilibrium.  ``d(tau_xz)/dx`` is
    the symmetric difference across the two neighbouring element centres
    ``x +- width/2`` of the centre row: a within-element difference would
    lose the curvature term entirely (bilinear ``w`` has ``d^2 w/dx^2 = 0``
    inside one element).  ``d(tau_yz)/dy`` is the same idea across the two
    element rows straddling the centre line (an odd ``ny`` takes the rows
    one above and below, spacing ``2 * height``; an even ``ny`` takes the
    two adjacent rows, spacing ``height``); a one-element-wide strip
    (``ny = 1``) has no second row and carries the term as exactly zero —
    the y-invariant calibre the battery validates.  ``x`` must therefore be
    an interior field coordinate, with ``x +- width/2`` inside ``[0, lx]``.
    The pressure convention of the schema 1.15 envelope loads the opposite
    (bottom) face along ``+e3``: the uniform-pressure closure check reads
    ``sigma_z(z_bottom) ~ -p``.

    ``z_values`` defaults to 201 uniform points across the thickness; any
    one-dimensional grid of at least two points is accepted and integrated
    segment-wise in the given order.
    """
    layout = result.mesh
    laminate = result.laminate
    if z_values is None:
        z_values = np.linspace(-laminate.thickness / 2.0,
                               laminate.thickness / 2.0, 201)
    z_values = np.asarray(z_values, dtype=float)
    if z_values.ndim != 1 or len(z_values) < 2:
        raise ValueError(
            "z_values must be a one-dimensional grid of at least two points")
    tau_xz = transverse_shear_profile(layout, result.displacement, laminate,
                                      x, z_values)
    width = layout.lx / layout.nx
    tau_plus = transverse_shear_profile(layout, result.displacement, laminate,
                                        x + width / 2.0, z_values)
    tau_minus = transverse_shear_profile(layout, result.displacement,
                                         laminate, x - width / 2.0, z_values)
    dtau = (tau_plus - tau_minus) / width
    if layout.ny == 1:
        # y-invariant strip calibre: the y-derivative term is exactly zero.
        dtau_yz = np.zeros_like(dtau)
    else:
        if layout.ny % 2:
            row_lo, row_hi = layout.ny // 2 - 1, layout.ny // 2 + 1
        else:
            row_lo, row_hi = layout.ny // 2 - 1, layout.ny // 2
        height = layout.ly / layout.ny
        y_lo = (row_lo + 0.5) * height
        y_hi = (row_hi + 0.5) * height
        tau_lo = _transverse_shear_y_profile(layout, result.displacement,
                                            laminate, x, row_lo, z_values)
        tau_hi = _transverse_shear_y_profile(layout, result.displacement,
                                            laminate, x, row_hi, z_values)
        dtau_yz = (tau_hi - tau_lo) / (y_hi - y_lo)
    dtau = dtau + dtau_yz
    segments = 0.5 * (dtau[1:] + dtau[:-1]) * np.diff(z_values)
    # sigma_z(z_i) = integral from z_i to the top face: reverse cumulative sum.
    sigma_z = np.concatenate((np.cumsum(segments[::-1])[::-1], [0.0]))
    sigma_x = _inplane_stress_profile(layout, result.displacement, laminate,
                                      x, z_values)
    levels = np.linspace(-laminate.thickness / 2.0, laminate.thickness / 2.0,
                         layout.ply_count + 1)
    return ZZField(x=float(x), z_values=z_values, levels=levels,
                   ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
                   tau_xz=tau_xz, sigma_x=sigma_x, sigma_z=sigma_z)


@dataclass(frozen=True, slots=True)
class PlateZigZagResult:
    """In-memory result of a zig-zag laminated plate static analysis.

    ``element_ply_stresses`` holds the in-plane field-axis stress
    ``Qbar_k (eps_x, eps_y, gamma_xy)`` per ply surface (constitutive
    recovery at the element centre) and
    ``element_ply_stresses_material_axes`` the same in each ply's material
    axes; ``element_ply_transverse_shear`` holds ``(tau_xz, tau_yz)`` per
    ply surface.  The transverse normal stress is not a constitutive
    output: :func:`recover_zz_field` returns the equilibrium-recovered
    :class:`ZZField` profiles of a solve.  ``verification_status`` stays
    ``solved_unverified``.
    """

    mesh: ZigZagLayout
    displacement: np.ndarray
    reactions: np.ndarray
    element_centres: np.ndarray
    element_ply_stresses: np.ndarray
    element_ply_stresses_material_axes: np.ndarray
    element_ply_transverse_shear: np.ndarray
    ply_angles_deg: tuple
    laminate: Laminate
    strain_energy: float
    relative_residual: float
    backward_error: float
    scaled_residual: float
    dof_labels: tuple
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def _element_centre_recovery(layout, displacement, laminate, nodes):
    """Per-ply surface recovery at one element centre (``xi = eta = 0``)."""
    per_node = layout.per_node
    side = layout.side
    width = layout.lx / layout.nx
    height = layout.ly / layout.ny
    shape = np.full(4, 0.25)
    d_x = _SIGNS_X / (2.0 * width)
    d_y = _SIGNS_Y / (2.0 * height)
    ply_count = layout.ply_count
    stresses = np.zeros((ply_count, 2, 3))
    stresses_material = np.zeros((ply_count, 2, 3))
    transverse = np.zeros((ply_count, 2, 2))
    for layer, (ply, lower, upper) in enumerate(laminate.levels()):
        stiffness = laminate.rotated(ply)
        shear = ply_transverse_shear(ply)
        material_rotation = voigt_rotations(ply.angle)[1]
        for surface, z in enumerate((lower, upper)):
            strain = np.zeros(5)
            for node in range(4):
                x_base = per_node * nodes[node]
                y_base = x_base + side
                w_index = y_base + side
                x_slice = displacement[x_base:x_base + side]
                y_slice = displacement[y_base:y_base + side]
                w_value = displacement[w_index]
                for index in range(side):
                    value = layout.basis_value(index, layer, z)
                    slope = layout.basis_slope(index, layer, z)
                    strain[0] += d_x[node] * x_slice[index] * value
                    strain[1] += d_y[node] * y_slice[index] * value
                    strain[2] += (d_y[node] * x_slice[index]
                                  + d_x[node] * y_slice[index]) * value
                    strain[3] += shape[node] * x_slice[index] * slope
                    strain[4] += shape[node] * y_slice[index] * slope
                strain[3] += d_x[node] * w_value
                strain[4] += d_y[node] * w_value
            stress = stiffness @ strain[:3]
            stresses[layer, surface] = stress
            stresses_material[layer, surface] = material_rotation @ stress
            transverse[layer, surface] = shear @ np.array([strain[3], strain[4]])
    return stresses, stresses_material, transverse


def solve_laminated_plate_zigzag(model, *, sparse=None):
    """Solve a schema 1.15 zig-zag laminated plate declaration.

    ``model`` is a validated declaration or a raw schema 1.15 document.  Pass
    a :class:`anf.backends.scipy.SparseSolve` as ``sparse`` to use the sparse
    direct path; no iterative solver is used.
    """
    spec = validate_laminated_plate_zz_model(model)
    return _solve_zigzag(spec.model, spec.supports, spec.loads, sparse=sparse,
                         input_hash=canonical_laminated_plate_zz_input_hash(spec))


def _zigzag_orientation(parameters):
    """The field basis quadruple of a normalized orientation (or identity)."""
    orientation = parameters["orientation"]
    if orientation is None:
        return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    return (tuple(orientation["origin"]), tuple(orientation["e1"]),
            tuple(orientation["e2"]), tuple(orientation["e3"]))


def _zigzag_fixed(layout, bending, mount):
    """Node and DOF names fixed by the support pattern (model-level rule).

    The pattern itself lives in :func:`anf.model._zigzag_pattern_fixed` and is
    validated against the prescribed block there; this wrapper adapts it to
    the layout.
    """
    return _zigzag_pattern_fixed(layout.nx, layout.ny, bending, mount,
                                 layout.ply_count)


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _normalized_hash(parameters, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.15 projection."""
    payload = {
        "problem_type": "laminated_plate_zz",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "static"},
        "projection": "anf.laminated_plate_zz.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _solve_zigzag(parameters, supports, loads, *, sparse=None, input_hash=None):
    """Solve normalized zig-zag inputs; the public entry validates first.

    Element-level fixtures that the schema 1.15 envelope rejects (a strip with
    one element row, the sinusoidal cylindrical-bending battery loads) reach
    the solver through this entry with hand-built normalized inputs, exactly
    as the schema 1.8/1.9 fixtures do.
    """
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    width, height = lx / nx, ly / ny
    laminate = _laminate_from(parameters["material"])
    origin, e1, e2, e3 = _zigzag_orientation(parameters)
    layout = ZigZagLayout(lx=lx, ly=ly, nx=nx, ny=ny,
                           thickness=laminate.thickness,
                           ply_count=len(laminate.plies),
                           origin=origin, e1=e1, e2=e2, e3=e3)
    element = zigzag_element(width, height, laminate)
    per_node = layout.per_node
    side = layout.side
    w_local = 2 * side
    size = layout.dof_count
    assembly = (DenseAssembly(size) if sparse is None
                else sparse.assembly(size, layout.element_count * element.size))
    unit_load = zigzag_unit_load(width, height)
    force = np.zeros(size)
    elements = layout.elements()
    for nodes in elements:
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        assembly.add(dofs, element)
        if loads["pressure"]:
            force[dofs[w_local::per_node]] += loads["pressure"] * unit_load
    field_basis = np.asarray([layout.e1, layout.e2, layout.e3], dtype=float)
    for key, vector in loads["nodal"].items():
        node = int(key)
        components = field_basis @ np.asarray(vector, dtype=float)
        force[per_node * node] += components[0]
        force[per_node * node + side] += components[1]
        force[per_node * node + w_local] += components[2]

    names = layout.dof_names()
    fixed_pairs = ({} if supports.get("bending") is None else
                   _zigzag_fixed(layout, supports["bending"],
                                 supports["inplane_mount"]))
    values = {per_node * node + names.index(name): 0.0
              for node, name in fixed_pairs}
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            dof = per_node * node + names.index(name)
            if dof in values and values[dof] != value:
                raise ModelValidationError("/supports/prescribed", "invalid_value",
                                           "conflicting prescribed values for one DOF")
            values[dof] = value
    fixed = np.array(sorted(values), dtype=int)
    free = np.setdiff1d(np.arange(size), fixed)
    prescribed = np.zeros(size)
    prescribed[fixed] = [values[dof] for dof in fixed]

    stiffness = assembly.finish() if sparse is None else sparse.assembled(assembly)
    if sparse is None:
        matrix = stiffness[np.ix_(free, free)]
        coupling = stiffness[np.ix_(free, fixed)]
    else:
        matrix = stiffness[free, :][:, free]
        coupling = stiffness[free, :][:, fixed]
    rhs = force[free] - coupling @ prescribed[fixed]
    solution = (_stability_checked_solve(matrix, rhs) if sparse is None
                else sparse.solve(matrix, rhs, structural=True))
    displacement = np.zeros(size)
    displacement[free] = solution
    displacement[fixed] = prescribed[fixed]
    internal = stiffness @ displacement
    imbalance = internal - force
    if not np.isfinite(displacement).all() or not np.isfinite(imbalance).all():
        raise StructureSolveError("non_finite_result",
                                  "non-finite displacement or force balance")
    reactions = np.zeros(size)
    reactions[fixed] = imbalance[fixed]
    gap = imbalance[free]
    residual = relative_residual(gap, rhs)
    if not math.isfinite(residual) or residual > MAX_RELATIVE_RESIDUAL:
        raise StructureSolveError("relative_residual_exceeded",
                                  "free-DOF relative residual exceeds 1e-8")
    frobenius = (float(np.linalg.norm(matrix, "fro")) if sparse is None
                 else float(np.sqrt((matrix.data ** 2).sum())))
    denominator = (frobenius * float(np.linalg.norm(displacement[free]))
                   + float(np.linalg.norm(rhs)))
    backward = float(np.linalg.norm(gap) / denominator) if denominator else 0.0
    scaled = _scaled_residual(matrix, displacement[free], rhs,
                              np.zeros(len(free), dtype=bool), max(lx, ly))
    energy = float(displacement @ internal / 2.0)

    count = layout.element_count
    ply_count = layout.ply_count
    element_stresses = np.zeros((count, ply_count, 2, 3))
    element_stresses_material = np.zeros((count, ply_count, 2, 3))
    element_transverse = np.zeros((count, ply_count, 2, 2))
    for index, nodes in enumerate(elements):
        stresses, stresses_material, transverse = _element_centre_recovery(
            layout, displacement, laminate, nodes)
        element_stresses[index] = stresses
        element_stresses_material[index] = stresses_material
        element_transverse[index] = transverse
    centres = layout.coordinates()[elements].mean(axis=1)

    return PlateZigZagResult(
        mesh=layout,
        displacement=displacement,
        reactions=reactions,
        element_centres=centres,
        element_ply_stresses=element_stresses,
        element_ply_stresses_material_axes=element_stresses_material,
        element_ply_transverse_shear=element_transverse,
        ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
        laminate=laminate,
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        dof_labels=layout.dof_labels(),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(parameters, supports, loads),
    )


class ZigZagModalSolveError(ArithmeticError):
    """A stable machine diagnostic for a failed zig-zag modal solve.

    The code vocabulary follows the schema 1.4 ``ModalSolveError`` family:
    ``backend_unavailable``, ``modal_no_free_dofs``, ``modal_not_converged``
    and ``unstable_or_ill_conditioned``.
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class PlateZigZagModalResult:
    """Free-vibration result of a zig-zag laminated plate (schema 1.16).

    ``modes`` holds mass-normalized mode shapes (``phi^T M phi = 1`` on the
    free DOFs, zero rows on the constrained DOFs), one column per returned
    physical mode with the sign convention of the 1.4 family (the largest
    component in magnitude is positive).  ``dof_labels`` are the full-layout
    :meth:`ZigZagLayout.dof_labels` strings, so every row of ``modes`` has a
    label.  ``spurious_mode_count`` is the leading ghost prefix of the
    ascending spectrum — membrane modes whose mass-weighted ``w`` kinetic
    energy share is below 0.05, counted before the first returned physical
    mode (a physical mode's share exceeds 0.9); intermediate shares are
    neither returned nor counted.  ``truncated`` is defined on the physical
    modes: True when fewer than the requested count were available.
    ``residuals`` carries the per-mode generalized eigenpair residual
    ``||K phi - lambda M phi|| / (||K phi|| + lambda ||M phi||)``.
    ``model`` is the validated declaration of the public entry (None on
    internal-entry fixtures, which carry hand-built normalized inputs);
    :func:`save_zigzag_modal_result` requires it.  ``verification_status``
    stays ``solved_unverified``.
    """

    mesh: ZigZagLayout
    laminate: Laminate
    ply_angles_deg: tuple
    eigenvalues: np.ndarray
    omega_rad_s: np.ndarray
    frequencies_hz: np.ndarray
    modes: np.ndarray
    dof_labels: tuple
    residuals: np.ndarray
    spurious_mode_count: int
    truncated: bool
    diagnostics: tuple
    versions: dict
    input_hash: str
    model: object = None
    verification_status: str = "solved_unverified"

    @property
    def mode_count(self):
        """Number of returned physical modes."""
        return len(self.eigenvalues)

    def __post_init__(self):
        count = len(self.eigenvalues)
        if self.modes.shape != (len(self.dof_labels), count):
            raise ValueError("mode shape dimensions do not match the DOF labels")
        if not all(len(values) == count for values in
                   (self.omega_rad_s, self.frequencies_hz, self.residuals)):
            raise ValueError("modal result arrays must have the same length")
        if not all(np.isfinite(values).all() for values in
                   (self.eigenvalues, self.omega_rad_s, self.frequencies_hz,
                    self.modes, self.residuals)):
            raise ValueError("modal result values must be finite")


# Mass-weighted w kinetic energy share thresholds of the ghost classifier
# (design record D45-4): a physical mode exceeds 0.9, the leading ghost
# prefix sits below 0.05.
_PHYSICAL_SHARE = 0.9
_GHOST_SHARE = 0.05
# Eigenpair residual gate (010 exact form).  Thin strips pencil-condition
# the spectrum (lambda spans ~1e6); the battery measures <= 4.9e-8.
_MODAL_RESIDUAL_LIMIT = 2e-7
_MODAL_ORTHOGONALITY_LIMIT = 1e-8


def solve_laminated_plate_zigzag_modal(model, count=None):
    """Solve a schema 1.16 zig-zag laminated plate free-vibration declaration.

    ``model`` is a validated declaration or a raw schema 1.16 document.
    ``count`` (an integer from 1 to 20, default the declaration's ``modes``
    value) is the number of physical modes returned.  The analysis is a
    dense generalized eigenproblem on the constrained free DOFs; no
    iterative solver is used.
    """
    spec = validate_laminated_plate_zz_modal_model(model)
    result = _solve_zigzag_modal(
        spec.model, spec.supports, spec.modes if count is None else count,
        input_hash=canonical_laminated_plate_zz_modal_input_hash(spec))
    object.__setattr__(result, "model", spec)
    return result


def _normalized_modal_hash(parameters, supports):
    """SHA-256 of normalized inputs under the schema 1.16 projection."""
    payload = {
        "problem_type": "laminated_plate_zz",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "analysis": {"type": "modal"},
        "projection": "anf.laminated_plate_zz_modal.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _solve_zigzag_modal(parameters, supports, count, *, input_hash=None):
    """Solve normalized zig-zag modal inputs; the public entry validates first.

    Element-level fixtures that the schema 1.16 envelope rejects (a strip
    with one element row on the corner mounts of the battery) reach the
    solver through this entry with hand-built normalized inputs, exactly as
    the schema 1.15 fixtures do.
    """
    if type(count) is not int or not 1 <= count <= 20:
        raise ModelValidationError("/count", "invalid_value",
                                   "expected an integer from 1 to 20")
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    width, height = lx / nx, ly / ny
    laminate = _laminate_from(parameters["material"])
    densities = tuple(ply["density"] for ply in parameters["material"]["plies"])
    origin, e1, e2, e3 = _zigzag_orientation(parameters)
    layout = ZigZagLayout(lx=lx, ly=ly, nx=nx, ny=ny,
                          thickness=laminate.thickness,
                          ply_count=len(laminate.plies),
                          origin=origin, e1=e1, e2=e2, e3=e3)
    element = zigzag_element(width, height, laminate)
    mass_element = zigzag_element_mass(width, height, laminate, densities)
    per_node = layout.per_node
    side = layout.side
    w_local = 2 * side
    size = layout.dof_count
    stiffness_assembly = DenseAssembly(size)
    mass_assembly = DenseAssembly(size)
    elements = layout.elements()
    for nodes in elements:
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        stiffness_assembly.add(dofs, element)
        mass_assembly.add(dofs, mass_element)
    stiffness = stiffness_assembly.finish()
    mass = mass_assembly.finish()

    names = layout.dof_names()
    fixed_pairs = ({} if supports.get("bending") is None else
                   _zigzag_fixed(layout, supports["bending"],
                                 supports["inplane_mount"]))
    values = {per_node * node + names.index(name): 0.0
              for node, name in fixed_pairs}
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            if value != 0.0:
                raise ModelValidationError(
                    f"/supports/prescribed/{key}/{name}", "unsupported_constraint",
                    "modal supports must be zero displacements")
            values[per_node * node + names.index(name)] = 0.0
    fixed = np.array(sorted(values), dtype=int)
    free = np.setdiff1d(np.arange(size), fixed)

    try:
        from scipy.linalg import eigh
    except (ImportError, ModuleNotFoundError) as error:
        raise ZigZagModalSolveError(
            "backend_unavailable",
            "zig-zag modal analysis requires the ai-native-fem[sparse] extra (SciPy)",
        ) from error
    if not free.size:
        raise ZigZagModalSolveError("modal_no_free_dofs",
                                    "the model has no free degrees of freedom")
    stiffness_free = stiffness[np.ix_(free, free)]
    mass_free = mass[np.ix_(free, free)]
    try:
        eigenvalues, vectors = eigh(stiffness_free, mass_free)
    except np.linalg.LinAlgError as error:
        raise ZigZagModalSolveError("modal_not_converged",
                                    "generalized eigenproblem did not converge") from error
    eigenvalues = np.real(eigenvalues)
    vectors = np.real(vectors)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    vectors = vectors[:, order]

    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    rigid_limit = 1e-10 * scale
    if np.any(eigenvalues < -rigid_limit):
        raise ZigZagModalSolveError("unstable_or_ill_conditioned",
                                    "the generalized stiffness has a negative eigenvalue")
    if np.any(np.abs(eigenvalues) <= rigid_limit):
        raise ZigZagModalSolveError("unstable_or_ill_conditioned",
                                    "a supported model has a zero-energy mode")

    # Ghost classification on the mass-weighted w kinetic energy share
    # phi^T M_ww phi / phi^T M phi: the leading < 0.05 prefix before the
    # first physical mode counts into spurious_mode_count; the returned
    # modes are the first `count` with a share above 0.9.
    w_mask = np.array([int(dof % per_node == w_local) for dof in free],
                      dtype=bool)
    mass_ww = mass_free * np.outer(w_mask, w_mask)
    spurious = 0
    physical = []
    for index in range(eigenvalues.size):
        column = vectors[:, index]
        share = float(column @ mass_ww @ column) / float(column @ mass_free @ column)
        if share > _PHYSICAL_SHARE:
            physical.append(index)
            if len(physical) == count:
                break
        elif share < _GHOST_SHARE and not physical:
            spurious += 1
    truncated = len(physical) < count
    eigenvalues = eigenvalues[physical]
    vectors = vectors[:, physical]

    residuals = []
    for index in range(len(eigenvalues)):
        stiffness_mode = stiffness_free @ vectors[:, index]
        mass_mode = mass_free @ vectors[:, index]
        denominator = (float(np.linalg.norm(stiffness_mode))
                       + eigenvalues[index] * float(np.linalg.norm(mass_mode)))
        residual = (float(np.linalg.norm(
            stiffness_mode - eigenvalues[index] * mass_mode)) / denominator
            if denominator else 0.0)
        residuals.append(residual)
        if residual > _MODAL_RESIDUAL_LIMIT:
            raise ZigZagModalSolveError(
                "modal_not_converged",
                "one or more eigenpairs exceed the relative residual gate")
    residuals = np.asarray(residuals)
    for index in range(len(eigenvalues)):
        largest = int(np.argmax(np.abs(vectors[:, index])))
        if vectors[largest, index] < 0:
            vectors[:, index] *= -1
    orthogonality = vectors.T @ mass_free @ vectors - np.eye(len(eigenvalues))
    if eigenvalues.size and np.max(np.abs(orthogonality)) > _MODAL_ORTHOGONALITY_LIMIT:
        raise ZigZagModalSolveError("modal_not_converged",
                                    "mode shapes are not mass-normalized")

    omega = np.sqrt(np.maximum(eigenvalues, 0.0))
    modes = np.zeros((size, len(eigenvalues)))
    modes[free, :] = vectors
    for array in (eigenvalues, omega, modes, residuals):
        array.setflags(write=False)

    return PlateZigZagModalResult(
        mesh=layout,
        laminate=laminate,
        ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
        eigenvalues=eigenvalues,
        omega_rad_s=omega,
        frequencies_hz=omega / (2.0 * math.pi),
        modes=modes,
        dof_labels=layout.dof_labels(),
        residuals=residuals,
        spurious_mode_count=spurious,
        truncated=truncated,
        diagnostics=("modal_truncated",) if truncated else (),
        versions=_versions(),
        input_hash=input_hash or _normalized_modal_hash(parameters, supports),
    )


# --- versioned modal result artifacts (schema 1.16, kind modal_result) ------
#
# The serialization follows the schema 1.4 modal artifact contract (the
# family-module placement is the D45 round-3 pin: the artifact code rides
# with anf/zigzag.py, not the top-level anf/artifacts.py): a directory of
# manifest.json (published last) and arrays.npz, the manifest carrying the
# twelve frozen fields with the zig-zag full-layout DOF labels as single
# ``"node3/uy1"`` strings, the reader pinning schema_version "1.16".

_ZIGZAG_MODAL_JSON_LIMIT = 1024 * 1024
_ZIGZAG_MODAL_ARRAY_LIMIT = 1024 * 1024
_ZIGZAG_MODAL_MANIFEST = "manifest.json"
_ZIGZAG_MODAL_ARRAYS = "arrays.npz"
_ZIGZAG_MODAL_FIELDS = ("eigenvalues", "omega_rad_s", "frequencies_hz",
                        "modes", "residuals")


class ZigZagModalArtifactError(ValueError):
    """Invalid or incomplete zig-zag modal artifact."""


def _zigzag_modal_envelope(spec):
    """The revalidatable envelope projection of a validated declaration.

    Normalization adds computed fields the envelope rejects (the
    ply-summed ``thickness``, the defaulted loads block), so the manifest
    stores the projection that revalidates through
    :func:`validate_laminated_plate_zz_modal_model` and re-normalizes to
    the identical declaration — the input hash is stable across the
    round trip.
    """
    model = _plain({key: value for key, value in spec.model.items()
                    if key != "thickness"})
    return {
        "schema_version": "1.16",
        "problem_type": "laminated_plate_zz",
        "units": spec.to_dict()["units"],
        "model": model,
        "supports": _plain(spec.supports),
        "loads": {},
        "analysis": {"type": "modal", "modes": spec.modes},
    }


def _zigzag_modal_payload(result):
    """(manifest, arrays bytes) of one solved declaration."""
    if result.model is None:
        raise ZigZagModalArtifactError(
            "the result does not carry a validated declaration "
            "(internal-entry fixtures cannot be published)")
    arrays = {
        "eigenvalues": np.asarray(result.eigenvalues, dtype=float),
        "omega_rad_s": np.asarray(result.omega_rad_s, dtype=float),
        "frequencies_hz": np.asarray(result.frequencies_hz, dtype=float),
        "modes": np.asarray(result.modes, dtype=float),
        "residuals": np.asarray(result.residuals, dtype=float),
    }
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    manifest = {
        "schema_version": "1.16",
        "kind": "modal_result",
        "model": _zigzag_modal_envelope(result.model),
        "input_hash": result.input_hash,
        "mode_count": result.mode_count,
        "spurious_mode_count": result.spurious_mode_count,
        "truncated": result.truncated,
        "diagnostics": list(result.diagnostics),
        "versions": dict(result.versions),
        "dof_labels": list(result.dof_labels),
        "arrays": {
            name: {"shape": list(array.shape), "dtype": str(array.dtype)}
            for name, array in arrays.items()
        },
        "arrays_sha256": sha256(data).hexdigest(),
    }
    return manifest, data


def save_zigzag_modal_result(result, root, name):
    """Create ``root/name`` and publish the zig-zag modal manifest last."""
    if not isinstance(result, PlateZigZagModalResult):
        raise TypeError("expected a PlateZigZagModalResult")
    if (not isinstance(name, str) or not name or name in (".", "..")
            or "/" in name or "\\" in name):
        raise ZigZagModalArtifactError("invalid artifact name")
    try:
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ZigZagModalArtifactError("artifact root must be a directory")
        directory = root / name
        directory.mkdir(mode=0o700)
        manifest, data = _zigzag_modal_payload(result)
        (directory / _ZIGZAG_MODAL_ARRAYS).write_bytes(data)
        text = (json.dumps(manifest, allow_nan=False, indent=2)
                + "\n").encode("utf-8")
        if len(text) > _ZIGZAG_MODAL_JSON_LIMIT:
            raise ZigZagModalArtifactError(
                "zig-zag modal manifest exceeds 1 MiB")
        (directory / _ZIGZAG_MODAL_MANIFEST).write_bytes(text)
        return directory
    except ZigZagModalArtifactError:
        raise
    except (OSError, ValueError) as error:
        raise ZigZagModalArtifactError(
            f"could not save zig-zag modal result: {error}") from error


def _zigzag_modal_manifest(directory):
    data = _read_regular(directory / _ZIGZAG_MODAL_MANIFEST,
                         _ZIGZAG_MODAL_JSON_LIMIT)
    try:
        manifest = json.loads(
            data.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite constant {value}")))
    except (UnicodeError, ValueError) as error:
        raise ZigZagModalArtifactError(
            "invalid zig-zag modal manifest") from error
    if (not isinstance(manifest, dict)
            or manifest.get("schema_version") != "1.16"):
        raise ZigZagModalArtifactError("unsupported zig-zag modal result schema")
    required = ("schema_version", "kind", "model", "input_hash", "mode_count",
                "spurious_mode_count", "truncated", "diagnostics", "versions",
                "dof_labels", "arrays", "arrays_sha256")
    if set(manifest) != set(required) or manifest.get("kind") != "modal_result":
        raise ZigZagModalArtifactError("incomplete zig-zag modal manifest")
    return manifest


def _zigzag_modal_arrays(directory, manifest, labels):
    count = manifest["mode_count"]
    if type(count) is not int or not 0 <= count <= min(len(labels), 20):
        raise ZigZagModalArtifactError("invalid mode count")
    layout = {name: ((count,), "mode", "") for name in _ZIGZAG_MODAL_FIELDS}
    layout["modes"] = ((len(labels), count), "dof", "")
    expected = {name: {"shape": list(shape), "dtype": "float64"}
                for name, (shape, _, _) in layout.items()}
    if manifest["arrays"] != expected:
        raise ZigZagModalArtifactError(
            "zig-zag modal metadata does not match model-derived array shapes")
    data = _read_regular(directory / _ZIGZAG_MODAL_ARRAYS,
                         _ZIGZAG_MODAL_ARRAY_LIMIT)
    if sha256(data).hexdigest() != manifest["arrays_sha256"]:
        raise ZigZagModalArtifactError(
            "array digest does not match the manifest")
    budget = (len(labels) + 4) * count * 8 + len(layout) * (
        10 + _HEADER_LIMIT)
    arrays, _ = _read_arrays(data, layout, budget,
                             allow_fortran=True, allow_big_endian=True)
    if any(np.any(arrays[name] < 0)
           for name in ("eigenvalues", "omega_rad_s", "frequencies_hz",
                        "residuals")):
        raise ZigZagModalArtifactError(
            "modal eigenvalues, frequencies and residuals must be nonnegative")
    return {name: array.astype(float, copy=False)
            for name, array in arrays.items()}


def load_zigzag_modal_result(directory):
    """Load and validate a complete zig-zag modal artifact."""
    directory = Path(directory)
    try:
        _require_directory(directory)
        if any(entry.name not in {_ZIGZAG_MODAL_MANIFEST, _ZIGZAG_MODAL_ARRAYS}
               for entry in directory.iterdir()):
            raise ZigZagModalArtifactError(
                "unexpected zig-zag modal artifact entries")
        manifest = _zigzag_modal_manifest(directory)
        spec = validate_laminated_plate_zz_modal_model(manifest["model"])
        if manifest["input_hash"] != canonical_laminated_plate_zz_modal_input_hash(spec):
            raise ZigZagModalArtifactError(
                "input hash does not match the model")
        parameters = spec.model
        origin, e1, e2, e3 = _zigzag_orientation(parameters)
        laminate = _laminate_from(parameters["material"])
        layout = ZigZagLayout(lx=parameters["lx"], ly=parameters["ly"],
                              nx=parameters["nx"], ny=parameters["ny"],
                              thickness=laminate.thickness,
                              ply_count=len(laminate.plies),
                              origin=origin, e1=e1, e2=e2, e3=e3)
        labels = layout.dof_labels()
        if manifest["dof_labels"] != list(labels):
            raise ZigZagModalArtifactError(
                "DOF label order does not match the declared mesh")
        arrays = _zigzag_modal_arrays(directory, manifest, labels)
        versions = manifest["versions"]
        if (not isinstance(versions, dict) or not versions
                or not all(isinstance(key, str) and isinstance(value, str)
                           for key, value in versions.items())):
            raise ZigZagModalArtifactError("invalid version record")
        diagnostics = manifest["diagnostics"]
        if not isinstance(diagnostics, list) or not all(
                isinstance(item, str) for item in diagnostics):
            raise ZigZagModalArtifactError("invalid diagnostics")
        if not isinstance(manifest["truncated"], bool):
            raise ZigZagModalArtifactError("invalid truncation flag")
        spurious = manifest["spurious_mode_count"]
        if type(spurious) is not int or not 0 <= spurious <= layout.dof_count:
            raise ZigZagModalArtifactError("invalid spurious-mode count")
        result = PlateZigZagModalResult(
            mesh=layout,
            laminate=laminate,
            ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
            eigenvalues=arrays["eigenvalues"],
            omega_rad_s=arrays["omega_rad_s"],
            frequencies_hz=arrays["frequencies_hz"],
            modes=arrays["modes"],
            dof_labels=labels,
            residuals=arrays["residuals"],
            spurious_mode_count=spurious,
            truncated=manifest["truncated"],
            diagnostics=tuple(diagnostics),
            versions=dict(versions),
            input_hash=manifest["input_hash"],
            model=spec,
        )
        return result
    except ZigZagModalArtifactError:
        raise
    except (OSError, ValueError, SyntaxError, TypeError, KeyError,
            RuntimeError, EOFError, BadZipFile, struct.error,
            zlib.error) as error:
        raise ZigZagModalArtifactError(
            f"invalid zig-zag modal result artifact: {error}") from error


# --- ANF-033 (D47): linear buckling of the zig-zag plate, schema 1.17 --------
#
# The buckling surface carries the geometric-stiffness companion assembly
# of :func:`zigzag_element` and the force-controlled pre-buckling path.
# The pre-buckling idealization of the schema 1.17 caliber is the
# y-symmetric uniform membrane state: the consistent end-line loads of the
# declared compression are applied with uy == 0 (the plane-strain strip of
# the reference, v = 0), the recovered per-ply sigma_x0 rebuilds K_G, and
# the buckling eigenproblem K phi = lambda (-K_G) phi runs on the
# *declared* supports with uy free -- the u_y,x geometric term is a
# general-plate physics path (design record D47-4).  The error family
# follows the schema 1.6 chassis (:mod:`anf.stability`) codes; the
# classifier (ghost filter, y symmetry, half-wave count) maps the
# ascending buckling spectrum onto the m = 1..modes of the battery.  The
# classifier is the strip calibre: it reads the j = 0 and j = ny w rows,
# which every schema bending rule pins, so a declaration returns the
# honest empty-truncated result (``buckling_unclassifiable_modes`` when
# bending-dominated modes are present) and the classified capability is
# the battery's, through the internal entry.


# Classifier thresholds of the buckling battery (design record D47-4): the
# thickness-normalized w share of a classified mode exceeds 0.2 (the
# membrane ghosts stay below), the bottom/top-row w(x) correlation of a
# y-symmetric mode exceeds 0.8, and the half-wave count thresholds |w|
# below 0.05 of max|w|.
_BUCKLING_GHOST_SHARE = 0.2
_BUCKLING_SYMMETRY_CORRELATION = 0.8
_BUCKLING_HALF_WAVE_FRACTION = 0.05
# Modes below this geometric-energy level of the free spectrum carry no
# compressive geometric work and cannot buckle (the zero geometric tail
# of eigh(G, K); the private round-1/2 machine used the same floor).
_BUCKLING_MU_FLOOR = 1e-14
# Generalized eigenpair residual gate (010 exact form): the thin strips
# pencil-condition the buckling system like the modal one; the battery
# measures <= 4.9e-8 against this limit.
_BUCKLING_RESIDUAL_LIMIT = 2e-7


def zigzag_element_geometric(width, height, laminate, layer_sigmas):
    """Geometric-stiffness element ``K_G = int sigma_x0(z) G^T G dV``.

    ``G`` collects the three x-gradients of the zig-zag kinematics
    ``(u_x,x; u_y,x; w,x)``: the membrane x-gradients of the ux and uy
    through-thickness bases (their values, not their slopes) and the
    in-plane x-gradient of ``w``.  ``layer_sigmas`` is one pre-buckling
    ``sigma_x0`` per ply; its profile is constant within a ply and the
    sign convention is stress-like (compression negative, so ``K_G`` is
    negative semidefinite under compression).  The integration follows
    :func:`zigzag_element` exactly (2x2 Gauss in-plane and 4-point Gauss
    per layer on the same measure) -- the companion-assembly convention
    of :func:`zigzag_element_mass` with the weight swapped for sigma_x0.
    """
    ply_count = len(laminate.plies)
    basis = zigzag_basis(ply_count, laminate.thickness)[0]
    per_node = 2 * (ply_count + _GLOBAL_POWERS - 1) + 1
    side = ply_count + _GLOBAL_POWERS - 1
    size = 4 * per_node
    element = np.zeros((size, size))
    xy_points, xy_weights = np.polynomial.legendre.leggauss(_XY_GAUSS)
    z_points, z_weights = np.polynomial.legendre.leggauss(_Z_GAUSS)
    for layer, (_, lower, upper) in enumerate(laminate.levels()):
        sigma = layer_sigmas[layer]
        span = (upper - lower) / 2.0
        centre = (upper + lower) / 2.0
        for zeta, weight_z in zip(z_points, z_weights):
            z = centre + span * zeta
            values = np.array([_poly_eval(basis[index].get(
                layer, np.zeros(0)), z) for index in range(side)])
            for xi, weight_xi in zip(xy_points, xy_weights):
                for eta, weight_eta in zip(xy_points, xy_weights):
                    d_x = _SIGNS_X * (1.0 + _SIGNS_Y * eta) / (2.0 * width)
                    gradient = np.zeros((3, size))
                    for node in range(4):
                        x_base = node * per_node
                        y_base = x_base + side
                        w_base = y_base + side
                        gradient[0, x_base:x_base + side] = d_x[node] * values
                        gradient[1, y_base:y_base + side] = d_x[node] * values
                        gradient[2, w_base] = d_x[node]
                    measure = (weight_xi * weight_eta * width * height / 4.0
                               * weight_z * span)
                    element += measure * sigma * (gradient.T @ gradient)
    return element


class ZigZagBucklingSolveError(ArithmeticError):
    """A stable machine diagnostic for a failed zig-zag buckling solve.

    The code vocabulary follows the schema 1.6 ``BucklingError`` family
    (:mod:`anf.stability`, the chassis semantics): ``backend_unavailable``,
    ``buckling_no_free_dofs``, ``unstable_preload_model`` (the pre-buckling
    solve failed), ``non_finite_geometric`` / ``asymmetric_geometric`` (the
    geometric stiffness guards), ``buckling_mechanism`` (the free stiffness
    is singular or not positive definite -- a supported model with a
    zero-energy mode trips here, the 032 §13 path), ``buckling_not_converged``
    (the eigenpair residual gate) and ``buckling_no_positive_factor`` (no
    mode of the spectrum carries geometric work).
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class PlateZigZagBucklingResult:
    """Linear buckling result of a zig-zag laminated plate (schema 1.17).

    ``critical_loads`` holds the critical compressive line load ``N_cr``
    per classified mode (the declared ``compression_nx`` times the
    positive load factor; a declared ``1.0`` returns the load directly),
    ``half_waves`` the ``m`` of each (the bottom-row ``w(x)`` half-wave
    count under the ``0.05 * max|w|`` threshold convention) and ``modes``
    the mode shapes in the full-layout DOF order with the family sign
    convention (the largest component in magnitude is positive).
    ``spurious_mode_count`` is the leading membrane-ghost prefix of the
    ascending buckling spectrum (thickness-normalized w share below 0.2,
    counted before the first classified mode -- the buckling form of the
    032 prefix semantics); ``truncated`` is True when not every
    ``m = 1..modes`` was classified.  ``diagnostics`` carries
    ``buckling_truncated`` then, when modes above the ghost share were
    skipped because the classifier's ``j = 0`` / ``j = ny`` rows carry no
    free w (every schema 1.17 bending rule pins the boundary w ring, so a
    declaration never classifies), ``buckling_unclassifiable_modes``.
    ``residuals`` carries the per-mode
    generalized eigenpair residual
    ``||K phi - lambda G phi|| / (||K phi|| + lambda ||G phi||)``.
    ``prebuckling_ply_stresses`` is the per-element per-ply ``sigma_x0``
    recovered from the pre-buckling solve and ``preload_residual`` the
    relative residual of that solve.  ``model`` is the validated
    declaration of the public entry (None on internal-entry fixtures,
    which carry hand-built normalized inputs);
    :func:`save_zigzag_buckling_result` requires it.  ``verification_status``
    stays ``solved_unverified``.
    """

    mesh: ZigZagLayout
    laminate: Laminate
    ply_angles_deg: tuple
    half_waves: tuple
    critical_loads: np.ndarray
    modes: np.ndarray
    dof_labels: tuple
    residuals: np.ndarray
    spurious_mode_count: int
    truncated: bool
    preload_residual: float
    prebuckling_ply_stresses: np.ndarray
    diagnostics: tuple
    versions: dict
    input_hash: str
    model: object = None
    verification_status: str = "solved_unverified"

    @property
    def mode_count(self):
        """Number of classified modes returned."""
        return len(self.critical_loads)

    def __post_init__(self):
        count = len(self.critical_loads)
        if self.modes.shape != (len(self.dof_labels), count):
            raise ValueError("mode dimensions do not match the DOF labels")
        if not all(len(values) == count for values in
                   (self.half_waves, self.residuals)):
            raise ValueError("buckling result arrays must have the same length")
        if not all(np.isfinite(values).all() for values in
                   (self.critical_loads, self.modes, self.residuals)):
            raise ValueError("buckling result values must be finite")
        if not (self.critical_loads > 0.0).all():
            raise ValueError("buckling critical loads must be positive")
        if not np.all(np.diff(self.half_waves) > 0):
            raise ValueError("half-wave numbers must be ascending")
        if not (math.isfinite(self.preload_residual)
                and self.preload_residual >= 0.0):
            raise ValueError("the preload residual must be finite and non-negative")


def _zigzag_half_waves(profile):
    """Half-wave count of one ``w(x)`` row profile.

    Signs below ``0.05 * max|w|`` are dropped as noise; the count is one
    plus the sign changes of the surviving sequence.
    """
    signs = np.sign(profile)
    signs[np.abs(profile)
          < _BUCKLING_HALF_WAVE_FRACTION * np.max(np.abs(profile))] = 0.0
    signs = signs[signs != 0.0]
    return 1 + int(np.sum(signs[1:] * signs[:-1] < 0.0))


def _zigzag_end_loads(layout, laminate, compression):
    """Consistent end-line loads of the declared uniform compression.

    The pre-buckling idealization of schema 1.17 is the y-symmetric uniform
    membrane state: the per-ply traction ``sigma_0(k) = Qbar_11(k) eps_0``
    with ``eps_0 = -compression / sum_k Qbar_11(k) h_k`` (the exact
    pre-buckling membrane state of the palindromic cross-ply stacks, no
    membrane-bending coupling).  The consistent nodal loads weight every ux
    basis function of the end-line nodes by the through-thickness integral
    ``int sigma_0(z) p_a(z) dz`` (4-point Gauss per layer, the
    :func:`zigzag_element` z skeleton) times the y-extent share of the
    node (half an element at the y edge rows, one element at interior
    rows); the ``x = 0`` face carries the ``-e_x`` normal and the ``x = lx``
    face ``+e_x`` -- the end-face normal sign pair.
    """
    basis = zigzag_basis(layout.ply_count, laminate.thickness)[0]
    side = layout.side
    per_node = layout.per_node
    z_points, z_weights = np.polynomial.legendre.leggauss(_Z_GAUSS)
    strain = -compression / sum(laminate.rotated(ply)[0, 0] * (upper - lower)
                                for ply, lower, upper in laminate.levels())
    amplitude = np.zeros(side)
    for layer, (ply, lower, upper) in enumerate(laminate.levels()):
        sigma = laminate.rotated(ply)[0, 0] * strain
        span, centre = (upper - lower) / 2.0, (upper + lower) / 2.0
        for zeta, weight_z in zip(z_points, z_weights):
            z = centre + span * zeta
            for index in range(side):
                amplitude[index] += (sigma * _poly_eval(
                    basis[index].get(layer, np.zeros(0)), z)
                    * weight_z * span)
    load = np.zeros(layout.dof_count)
    height = layout.ly / layout.ny
    width_nodes = layout.nx + 1
    for row in range(layout.ny + 1):
        share = height / 2.0 if row in (0, layout.ny) else height
        for column, sign in ((0, -1.0), (layout.nx, +1.0)):
            node = row * width_nodes + column
            load[per_node * node:per_node * node + side] += sign * amplitude * share
    return load


def _zigzag_prebuckling_stresses(layout, laminate, displacement):
    """Per-element per-ply ``sigma_x0`` of the pre-buckling field.

    The recovery evaluates ``eps_x = du_x/dx`` at every element centre
    (``xi = eta = 0``: the shape-function x-derivatives of the four corner
    nodes) at the centre of each ply, and returns
    ``sigma_0 = Qbar_11 eps_x`` per ply -- the pre-buckling field the
    geometric stiffness is re-assembled from.  The uniform membrane state
    is recovered exactly (the battery measures deviations below 1e-11);
    the calibre matches the field-axis constitutive recovery of
    :func:`_element_centre_recovery` at the element centre.
    """
    basis = zigzag_basis(layout.ply_count, laminate.thickness)[0]
    per_node, side = layout.per_node, layout.side
    d_x = _SIGNS_X / (2.0 * (layout.lx / layout.nx))
    stresses = np.zeros((layout.element_count, layout.ply_count))
    for index, nodes in enumerate(layout.elements()):
        for layer, (ply, lower, upper) in enumerate(laminate.levels()):
            z = 0.5 * (lower + upper)
            values = np.array([_poly_eval(basis[a].get(layer, np.zeros(0)), z)
                                for a in range(side)])
            strain_x = 0.0
            for node in range(4):
                ux = float(values @ displacement[per_node * nodes[node]:
                                                per_node * nodes[node] + side])
                strain_x += d_x[node] * ux
            stresses[index, layer] = laminate.rotated(ply)[0, 0] * strain_x
    return stresses


def solve_laminated_plate_zigzag_buckling(model, modes=None):
    """Solve a schema 1.17 zig-zag laminated plate buckling declaration.

    ``model`` is a validated declaration or a raw schema 1.17 document.
    ``modes`` (an integer from 1 to 20, default the declaration's ``modes``
    value) is how many half-wave modes ``m = 1..modes`` the classifier
    collects.  The analysis is a dense generalized eigenproblem on the
    constrained free DOFs; no iterative solver is used.
    """
    spec = validate_laminated_plate_zz_buckling_model(model)
    result = _solve_zigzag_buckling(
        spec.model, spec.supports, spec.loads,
        spec.modes if modes is None else modes,
        input_hash=canonical_laminated_plate_zz_buckling_input_hash(spec))
    object.__setattr__(result, "model", spec)
    return result


def _normalized_buckling_hash(parameters, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.17 projection."""
    payload = {
        "problem_type": "laminated_plate_zz",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "buckling"},
        "projection": "anf.laminated_plate_zz_buckling.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _solve_zigzag_buckling(parameters, supports, loads, modes,
                           *, input_hash=None):
    """Solve normalized zig-zag buckling inputs; the public entry validates first.

    Element-level fixtures that the schema 1.17 envelope rejects (a strip
    with one element row on the corner mounts of the battery) reach the
    solver through this entry with hand-built normalized inputs, exactly
    as the schema 1.15/1.16 fixtures do.
    """
    if type(modes) is not int or not 1 <= modes <= 20:
        raise ModelValidationError("/modes", "invalid_value",
                                   "expected an integer from 1 to 20")
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    width, height = lx / nx, ly / ny
    laminate = _laminate_from(parameters["material"])
    origin, e1, e2, e3 = _zigzag_orientation(parameters)
    layout = ZigZagLayout(lx=lx, ly=ly, nx=nx, ny=ny,
                         thickness=laminate.thickness,
                         ply_count=len(laminate.plies),
                         origin=origin, e1=e1, e2=e2, e3=e3)
    element = zigzag_element(width, height, laminate)
    per_node = layout.per_node
    side = layout.side
    w_local = 2 * side
    size = layout.dof_count
    stiffness_assembly = DenseAssembly(size)
    elements = layout.elements()
    for nodes in elements:
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        stiffness_assembly.add(dofs, element)
    stiffness = stiffness_assembly.finish()

    names = layout.dof_names()
    fixed_pairs = ({} if supports.get("bending") is None else
                   _zigzag_fixed(layout, supports["bending"],
                                 supports["inplane_mount"]))
    values = {per_node * node + names.index(name): 0.0
              for node, name in fixed_pairs}
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            if value != 0.0:
                raise ModelValidationError(
                    f"/supports/prescribed/{key}/{name}", "unsupported_constraint",
                    "buckling supports must be zero displacements")
            values[per_node * node + names.index(name)] = 0.0
    fixed = np.array(sorted(values), dtype=int)
    free = np.setdiff1d(np.arange(size), fixed)

    try:
        from scipy.linalg import eigh
    except (ImportError, ModuleNotFoundError) as error:
        raise ZigZagBucklingSolveError(
            "backend_unavailable",
            "zig-zag buckling requires the ai-native-fem[sparse] extra (SciPy)",
        ) from error
    if not free.size:
        raise ZigZagBucklingSolveError("buckling_no_free_dofs",
                                      "the model has no free degrees of freedom")

    # --- the pre-buckling path: force-controlled, uy == 0 caliber -----------
    # The schema 1.17 pre-buckling idealization is the y-symmetric uniform
    # membrane state: the consistent end-line loads of the declared
    # compression with every uy DOF constrained (the reference's v = 0
    # plane-strain strip; free y edges would relax sigma_0 by ~2e-3).
    # The buckling eigenproblem below keeps the declared supports with uy
    # free -- the u_y,x geometric term is a general-plate physics path.
    uy_dofs = np.sort(np.concatenate(
        [per_node * node + np.arange(side, 2 * side)
         for node in range(layout.node_count)]))
    preload_free = np.setdiff1d(np.arange(size), np.union1d(fixed, uy_dofs))
    end_load = _zigzag_end_loads(layout, laminate, loads["compression_nx"])
    matrix_pre = stiffness[np.ix_(preload_free, preload_free)]
    try:
        solution = _stability_checked_solve(matrix_pre, end_load[preload_free])
    except StructureSolveError as error:
        raise ZigZagBucklingSolveError(
            "unstable_preload_model",
            f"the pre-buckling solve failed: {error.code}") from error
    displacement = np.zeros(size)
    displacement[preload_free] = solution
    imbalance = stiffness @ displacement - end_load
    if (not np.isfinite(displacement).all()
            or not np.isfinite(imbalance).all()):
        raise ZigZagBucklingSolveError(
            "unstable_preload_model",
            "non-finite pre-buckling displacement or force balance")
    preload_residual = relative_residual(imbalance[preload_free],
                                         end_load[preload_free])
    if (not math.isfinite(preload_residual)
            or preload_residual > MAX_RELATIVE_RESIDUAL):
        raise ZigZagBucklingSolveError(
            "unstable_preload_model",
            "the pre-buckling free-DOF relative residual exceeds 1e-8")

    # --- recover sigma_x0 per element and ply, re-assemble K_G --------------
    prebuckling = _zigzag_prebuckling_stresses(layout, laminate, displacement)
    geometric_assembly = DenseAssembly(size)
    for index, nodes in enumerate(elements):
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        geometric_assembly.add(dofs, zigzag_element_geometric(
            width, height, laminate, prebuckling[index]))
    geometric = geometric_assembly.finish()
    if not np.isfinite(geometric).all():
        raise ZigZagBucklingSolveError(
            "non_finite_geometric", "the geometric stiffness is not finite")
    scale = max(float(np.max(np.abs(geometric))), 1.0)
    if not np.allclose(geometric, geometric.T, rtol=1e-12, atol=1e-12 * scale):
        raise ZigZagBucklingSolveError(
            "asymmetric_geometric", "the geometric stiffness is symmetric")
    geometric = (geometric + geometric.T) / 2.0

    # --- the buckling eigenproblem on the declared supports -----------------
    # K_G is negative semidefinite under compression and cannot serve as the
    # B matrix; the buckling system is K phi = lambda G phi with G = -K_G
    # and lambda = 1/mu of eigh(G, K), so the smallest buckling load is the
    # largest mu (K positive definite on the supported free set).
    stiffness_free = stiffness[np.ix_(free, free)]
    geometric_free = -geometric[np.ix_(free, free)]
    try:
        eigenvalues, vectors = eigh(geometric_free, stiffness_free)
    except np.linalg.LinAlgError as error:
        raise ZigZagBucklingSolveError(
            "buckling_mechanism",
            "the free stiffness is singular or not positive definite "
            "(a supported model with a zero-energy mode)") from error
    if not np.isfinite(eigenvalues).all() or not np.isfinite(vectors).all():
        raise ZigZagBucklingSolveError("buckling_not_converged",
                                      "the eigenpairs are not finite")
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.real(eigenvalues[order])
    vectors = np.real(vectors[:, order])
    if not eigenvalues.size or float(eigenvalues[0]) <= _BUCKLING_MU_FLOOR:
        raise ZigZagBucklingSolveError(
            "buckling_no_positive_factor",
            "no mode of the spectrum carries geometric work")

    # --- the classifier: ghost filter, y symmetry, half-wave count ----------
    # Ghosts are the leading prefix below the thickness-normalized w share
    # 0.2 (the buckling form of the 032 prefix semantics); the y symmetry
    # compares the bottom and top node rows of w(x); the half-wave count of
    # the bottom row assigns m.  The first mode classified for one m is its
    # smallest load (the spectrum is scanned by descending mu = ascending
    # load).  Modes below the mu floor carry no geometric work and stop
    # the scan.  The classifier is the strip calibre: it reads the j = 0
    # and j = ny rows, and a row without free w (every schema bending rule
    # pins the boundary w ring) or a uniform row has neither a correlation
    # nor a half-wave structure -- such a mode is skipped and counted, never
    # labelled from a zero profile (whose half-wave count is one by default).
    # The share is evaluated on thickness-normalized coefficients: ux_k and
    # uy_k multiply z^k, so their Euclidean weight follows the length unit
    # (in SI units at a real plate thickness every mode would read as a
    # ghost), while w and the interface hats are lengths; z measured in the
    # total thickness is the battery's unit system (h = 1, weights one).
    def _share_weight(dof):
        local = dof % per_node
        if local < 4 or side <= local < side + 4:
            return laminate.thickness ** (local % side)
        return 1.0

    weights = np.array([_share_weight(dof) for dof in free])
    w_mask = np.array([dof % per_node == w_local for dof in free], dtype=bool)
    bottom = np.array([per_node * node + w_local
                       for node in range(nx + 1)], dtype=int)
    top = np.array([per_node * (ny * (nx + 1) + node) + w_local
                    for node in range(nx + 1)], dtype=int)
    spurious = 0
    unclassifiable = 0
    classified = {}
    for index in range(eigenvalues.size):
        mu = float(eigenvalues[index])
        if mu <= _BUCKLING_MU_FLOOR:
            break
        column = vectors[:, index]
        scaled = weights * column
        share = (float(scaled[w_mask] @ scaled[w_mask])
                 / float(scaled @ scaled))
        if share < _BUCKLING_GHOST_SHARE:
            if not classified:
                spurious += 1
            continue
        vector = np.zeros(size)
        vector[free] = column
        bottom_profile = vector[bottom]
        top_profile = vector[top]
        if (float(np.ptp(bottom_profile)) == 0.0
                or float(np.ptp(top_profile)) == 0.0):
            unclassifiable += 1
            continue
        correlation = np.corrcoef(bottom_profile, top_profile)[0, 1]
        if correlation < _BUCKLING_SYMMETRY_CORRELATION:
            continue
        half_waves = _zigzag_half_waves(bottom_profile)
        if half_waves not in classified:
            classified[half_waves] = (mu, column)
        if len(classified) >= modes and all(
                m in classified for m in range(1, modes + 1)):
            break
    truncated = not all(m in classified for m in range(1, modes + 1))
    diagnostics = ["buckling_truncated"] if truncated else []
    if unclassifiable:
        diagnostics.append("buckling_unclassifiable_modes")
    ordered = sorted(classified)
    critical = np.array([loads["compression_nx"] / classified[m][0]
                         for m in ordered])
    residuals = []
    for m in ordered:
        mu, column = classified[m]
        stiffness_mode = stiffness_free @ column
        geometric_mode = geometric_free @ column
        denominator = (float(np.linalg.norm(stiffness_mode))
                       + float(np.linalg.norm(geometric_mode)) / mu)
        residual = (float(np.linalg.norm(
            stiffness_mode - geometric_mode / mu)) / denominator
            if denominator else 0.0)
        residuals.append(residual)
        if not math.isfinite(residual) or residual > _BUCKLING_RESIDUAL_LIMIT:
            raise ZigZagBucklingSolveError(
                "buckling_not_converged",
                "one or more eigenpairs exceed the relative residual gate")
    residuals = np.asarray(residuals)
    mode_shapes = np.zeros((size, len(ordered)))
    for position, m in enumerate(ordered):
        mu, column = classified[m]
        largest = int(np.argmax(np.abs(column)))
        if column[largest] < 0.0:
            column = -column
        mode_shapes[free, position] = column
    for array in (critical, mode_shapes, residuals):
        array.setflags(write=False)

    return PlateZigZagBucklingResult(
        mesh=layout,
        laminate=laminate,
        ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
        half_waves=tuple(ordered),
        critical_loads=critical,
        modes=mode_shapes,
        dof_labels=layout.dof_labels(),
        residuals=residuals,
        spurious_mode_count=spurious,
        truncated=truncated,
        preload_residual=preload_residual,
        prebuckling_ply_stresses=prebuckling,
        diagnostics=tuple(diagnostics),
        versions=_versions(),
        input_hash=input_hash or _normalized_buckling_hash(
            parameters, supports, loads),
    )


# --- versioned buckling result artifacts (schema 1.17, kind buckling_result)
#
# The serialization follows the schema 1.16 zig-zag modal artifact contract
# (the family-module placement of D45 round 3): a directory of manifest.json
# (published last) and arrays.npz, the manifest carrying the revalidatable
# declaration envelope -- loads included, the declared compression_nx is the
# load the critical loads scale -- with the reader pinning schema_version
# "1.17".  The pattern-mounted declaration face returns mode_count 0 (the
# strip-calibre classifier reads rows that the bending rule pins), so the
# empty mode arrays are the common artifact and round-trip as zero-size
# float64 members.

_ZIGZAG_BUCKLING_JSON_LIMIT = 1024 * 1024
_ZIGZAG_BUCKLING_ARRAY_LIMIT = 1024 * 1024
_ZIGZAG_BUCKLING_MANIFEST = "manifest.json"
_ZIGZAG_BUCKLING_ARRAYS = "arrays.npz"
_ZIGZAG_BUCKLING_FIELDS = ("critical_loads", "modes", "residuals",
                           "prebuckling_ply_stresses")
_ZIGZAG_BUCKLING_DIAGNOSTICS = ("buckling_truncated",
                                "buckling_unclassifiable_modes")


class ZigZagBucklingArtifactError(ValueError):
    """Invalid or incomplete zig-zag buckling artifact."""


def _zigzag_buckling_envelope(spec):
    """The revalidatable envelope projection of a validated declaration.

    Normalization adds the ply-summed ``thickness`` the envelope rejects, so
    the manifest stores the projection that revalidates through
    :func:`validate_laminated_plate_zz_buckling_model` and re-normalizes to
    the identical declaration -- the input hash is stable across the round
    trip.
    """
    model = _plain({key: value for key, value in spec.model.items()
                    if key != "thickness"})
    return {
        "schema_version": "1.17",
        "problem_type": "laminated_plate_zz",
        "units": spec.to_dict()["units"],
        "model": model,
        "supports": _plain(spec.supports),
        "loads": {"compression_nx": spec.loads["compression_nx"]},
        "analysis": {"type": "buckling", "modes": spec.modes},
    }


def _zigzag_buckling_payload(result):
    """(manifest, arrays bytes) of one solved declaration."""
    if result.model is None:
        raise ZigZagBucklingArtifactError(
            "the result does not carry a validated declaration "
            "(internal-entry fixtures cannot be published)")
    arrays = {
        "critical_loads": np.asarray(result.critical_loads, dtype=float),
        "modes": np.asarray(result.modes, dtype=float),
        "residuals": np.asarray(result.residuals, dtype=float),
        "prebuckling_ply_stresses": np.asarray(
            result.prebuckling_ply_stresses, dtype=float),
    }
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    manifest = {
        "schema_version": "1.17",
        "kind": "buckling_result",
        "model": _zigzag_buckling_envelope(result.model),
        "input_hash": result.input_hash,
        "mode_count": result.mode_count,
        "half_waves": list(result.half_waves),
        "spurious_mode_count": result.spurious_mode_count,
        "truncated": result.truncated,
        "preload_residual": float(result.preload_residual),
        "diagnostics": list(result.diagnostics),
        "versions": dict(result.versions),
        "dof_labels": list(result.dof_labels),
        "arrays": {
            name: {"shape": list(array.shape), "dtype": str(array.dtype)}
            for name, array in arrays.items()
        },
        "arrays_sha256": sha256(data).hexdigest(),
    }
    return manifest, data


def save_zigzag_buckling_result(result, root, name):
    """Create ``root/name`` and publish the zig-zag buckling manifest last."""
    if not isinstance(result, PlateZigZagBucklingResult):
        raise TypeError("expected a PlateZigZagBucklingResult")
    if (not isinstance(name, str) or not name or name in (".", "..")
            or "/" in name or "\\" in name):
        raise ZigZagBucklingArtifactError("invalid artifact name")
    try:
        # the payload first: a result that cannot be published leaves no
        # directory behind
        manifest, data = _zigzag_buckling_payload(result)
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ZigZagBucklingArtifactError("artifact root must be a directory")
        directory = root / name
        directory.mkdir(mode=0o700)
        (directory / _ZIGZAG_BUCKLING_ARRAYS).write_bytes(data)
        text = (json.dumps(manifest, allow_nan=False, indent=2)
                + "\n").encode("utf-8")
        if len(text) > _ZIGZAG_BUCKLING_JSON_LIMIT:
            raise ZigZagBucklingArtifactError(
                "zig-zag buckling manifest exceeds 1 MiB")
        (directory / _ZIGZAG_BUCKLING_MANIFEST).write_bytes(text)
        return directory
    except ZigZagBucklingArtifactError:
        raise
    except (OSError, ValueError) as error:
        raise ZigZagBucklingArtifactError(
            f"could not save zig-zag buckling result: {error}") from error


def _zigzag_buckling_manifest(directory):
    data = _read_regular(directory / _ZIGZAG_BUCKLING_MANIFEST,
                         _ZIGZAG_BUCKLING_JSON_LIMIT)
    try:
        manifest = json.loads(
            data.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite constant {value}")))
    except (UnicodeError, ValueError) as error:
        raise ZigZagBucklingArtifactError(
            "invalid zig-zag buckling manifest") from error
    if (not isinstance(manifest, dict)
            or manifest.get("schema_version") != "1.17"):
        raise ZigZagBucklingArtifactError(
            "unsupported zig-zag buckling result schema")
    required = ("schema_version", "kind", "model", "input_hash", "mode_count",
                "half_waves", "spurious_mode_count", "truncated",
                "preload_residual", "diagnostics", "versions", "dof_labels",
                "arrays", "arrays_sha256")
    if (set(manifest) != set(required)
            or manifest.get("kind") != "buckling_result"):
        raise ZigZagBucklingArtifactError(
            "incomplete zig-zag buckling manifest")
    return manifest


def _zigzag_buckling_arrays(directory, manifest, labels, elements, plies):
    """The four arrays, checked against the model-derived shapes and digest."""
    count = manifest["mode_count"]
    if type(count) is not int or not 0 <= count <= min(len(labels), 20):
        raise ZigZagBucklingArtifactError("invalid mode count")
    layout = {"critical_loads": ((count,), "mode", ""),
              "modes": ((len(labels), count), "dof", "mode"),
              "residuals": ((count,), "mode", ""),
              "prebuckling_ply_stresses": ((elements, plies), "element", "ply")}
    expected = {name: {"shape": list(shape), "dtype": "float64"}
                for name, (shape, _, _) in layout.items()}
    if manifest["arrays"] != expected:
        raise ZigZagBucklingArtifactError(
            "zig-zag buckling metadata does not match model-derived "
            "array shapes")
    data = _read_regular(directory / _ZIGZAG_BUCKLING_ARRAYS,
                         _ZIGZAG_BUCKLING_ARRAY_LIMIT)
    if sha256(data).hexdigest() != manifest["arrays_sha256"]:
        raise ZigZagBucklingArtifactError(
            "array digest does not match the manifest")
    budget = ((len(labels) + 2) * count * 8 + elements * plies * 8
              + len(layout) * (10 + _HEADER_LIMIT))
    arrays, _ = _read_arrays(data, layout, budget,
                             allow_fortran=True, allow_big_endian=True)
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ZigZagBucklingArtifactError(
            "zig-zag buckling arrays must be finite")
    if np.any(arrays["residuals"] < 0):
        raise ZigZagBucklingArtifactError(
            "eigenpair residuals must be nonnegative")
    if np.any(arrays["critical_loads"] <= 0):
        raise ZigZagBucklingArtifactError(
            "critical loads must be positive (compression)")
    if np.any(arrays["prebuckling_ply_stresses"] >= 0):
        raise ZigZagBucklingArtifactError(
            "pre-buckling stresses must be compressive (sigma_x0 < 0)")
    for name in ("critical_loads", "modes", "residuals"):
        # the solver hands out these three frozen; a restored result does too
        arrays[name].setflags(write=False)
    return {name: array.astype(float, copy=False)
            for name, array in arrays.items()}


def load_zigzag_buckling_result(directory):
    """Load and validate a complete zig-zag buckling artifact."""
    directory = Path(directory)
    try:
        _require_directory(directory)
        if any(entry.name not in {_ZIGZAG_BUCKLING_MANIFEST,
                                  _ZIGZAG_BUCKLING_ARRAYS}
               for entry in directory.iterdir()):
            raise ZigZagBucklingArtifactError(
                "unexpected zig-zag buckling artifact entries")
        manifest = _zigzag_buckling_manifest(directory)
        spec = validate_laminated_plate_zz_buckling_model(manifest["model"])
        if manifest["input_hash"] != canonical_laminated_plate_zz_buckling_input_hash(spec):
            raise ZigZagBucklingArtifactError(
                "input hash does not match the model")
        parameters = spec.model
        origin, e1, e2, e3 = _zigzag_orientation(parameters)
        laminate = _laminate_from(parameters["material"])
        layout = ZigZagLayout(lx=parameters["lx"], ly=parameters["ly"],
                              nx=parameters["nx"], ny=parameters["ny"],
                              thickness=laminate.thickness,
                              ply_count=len(laminate.plies),
                              origin=origin, e1=e1, e2=e2, e3=e3)
        labels = layout.dof_labels()
        if manifest["dof_labels"] != list(labels):
            raise ZigZagBucklingArtifactError(
                "DOF label order does not match the declared mesh")
        arrays = _zigzag_buckling_arrays(directory, manifest, labels,
                                         layout.element_count,
                                         layout.ply_count)
        versions = manifest["versions"]
        if (not isinstance(versions, dict) or not versions
                or not all(isinstance(key, str) and isinstance(value, str)
                           for key, value in versions.items())):
            raise ZigZagBucklingArtifactError("invalid version record")
        diagnostics = manifest["diagnostics"]
        if (not isinstance(diagnostics, list) or not all(
                isinstance(item, str) for item in diagnostics)
                or not set(diagnostics) <= set(_ZIGZAG_BUCKLING_DIAGNOSTICS)):
            raise ZigZagBucklingArtifactError("invalid diagnostics")
        if not isinstance(manifest["truncated"], bool):
            raise ZigZagBucklingArtifactError("invalid truncation flag")
        spurious = manifest["spurious_mode_count"]
        if type(spurious) is not int or not 0 <= spurious <= layout.dof_count:
            raise ZigZagBucklingArtifactError("invalid spurious-mode count")
        half_waves = manifest["half_waves"]
        if (not isinstance(half_waves, list)
                or len(half_waves) != manifest["mode_count"]
                or not all(type(item) is int and item >= 1
                           for item in half_waves)):
            raise ZigZagBucklingArtifactError("invalid half-wave numbers")
        preload = manifest["preload_residual"]
        if (type(preload) not in (int, float) or not math.isfinite(preload)
                or preload < 0.0):
            raise ZigZagBucklingArtifactError("invalid preload residual")
        return PlateZigZagBucklingResult(
            mesh=layout,
            laminate=laminate,
            ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
            half_waves=tuple(half_waves),
            critical_loads=arrays["critical_loads"],
            modes=arrays["modes"],
            dof_labels=labels,
            residuals=arrays["residuals"],
            spurious_mode_count=spurious,
            truncated=manifest["truncated"],
            preload_residual=float(preload),
            prebuckling_ply_stresses=arrays["prebuckling_ply_stresses"],
            diagnostics=tuple(diagnostics),
            versions=dict(versions),
            input_hash=manifest["input_hash"],
            model=spec,
        )
    except ZigZagBucklingArtifactError:
        raise
    except (OSError, ValueError, SyntaxError, TypeError, KeyError,
            RuntimeError, EOFError, BadZipFile, struct.error,
            zlib.error) as error:
        raise ZigZagBucklingArtifactError(
            f"invalid zig-zag buckling result artifact: {error}") from error
