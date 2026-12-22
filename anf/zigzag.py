"""Zig-zag laminated plate: smooth cubic through-thickness plus free hats.

Schema 1.12 ``laminated_plate_zz`` (design record D43): a 4-node quadrilateral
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
stress is NOT part of this contract — the accepted design assigns the
equilibrium-integrated ``sigma_z`` to a separate field interface — and
``verification_status`` stays ``solved_unverified``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from ._linear import MAX_RELATIVE_RESIDUAL, relative_residual
from .assembly import DenseAssembly
from .fields import _scaled_residual, _stability_checked_solve, _versions
from .laminates import Laminate, _laminate_from, ply_transverse_shear
from .materials import voigt_rotations
from .model import (
    ModelValidationError,
    _zigzag_pattern_fixed,
    canonical_laminated_plate_zz_input_hash,
    validate_laminated_plate_zz_model,
)
from .structures import StructureSolveError
from .verification import _json

__all__ = [
    "ZigZagLayout",
    "PlateZigZagResult",
    "solve_laminated_plate_zigzag",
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


def transverse_shear_profile(layout, displacement, laminate, x, z_values):
    """Field-axis ``tau_xz(x, z)`` of a solved layout on a ``z`` grid.

    ``x`` is a field-axis coordinate; the element containing ``x`` on the
    centre line ``y = ly / 2`` supplies the shape functions — this first
    version evaluates the strip centre line (the battery calibre) and the
    docstring states that restriction.  ``tau_xz`` is the constitutive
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
    shape = (1.0 + _SIGNS_X * xi) / 4.0
    d_x = _SIGNS_X / (2.0 * width)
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
class PlateZigZagResult:
    """In-memory result of a zig-zag laminated plate static analysis.

    ``element_ply_stresses`` holds the in-plane field-axis stress
    ``Qbar_k (eps_x, eps_y, gamma_xy)`` per ply surface (constitutive
    recovery at the element centre) and
    ``element_ply_stresses_material_axes`` the same in each ply's material
    axes; ``element_ply_transverse_shear`` holds ``(tau_xz, tau_yz)`` per
    ply surface.  The transverse normal stress is NOT part of this
    contract: the accepted design assigns the equilibrium-integrated
    ``sigma_z`` to a separate field interface, and ``verification_status``
    stays ``solved_unverified``.
    """

    mesh: ZigZagLayout
    displacement: np.ndarray
    reactions: np.ndarray
    element_centres: np.ndarray
    element_ply_stresses: np.ndarray
    element_ply_stresses_material_axes: np.ndarray
    element_ply_transverse_shear: np.ndarray
    ply_angles_deg: tuple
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
    """Solve a schema 1.12 zig-zag laminated plate declaration.

    ``model`` is a validated declaration or a raw schema 1.12 document.  Pass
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
    """SHA-256 of normalized inputs under the schema 1.12 projection."""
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

    Element-level fixtures that the schema 1.12 envelope rejects (a strip with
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
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        dof_labels=layout.dof_labels(),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(parameters, supports, loads),
    )