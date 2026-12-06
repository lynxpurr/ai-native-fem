"""Flat composite field: a Q4 membrane and the plate bending block on one rectangle.

Nodal DOFs are ``[u, v, w, beta_x, beta_y]`` in the field axes, with node
``j * (nx + 1) + i`` and element corners counter-clockwise from the lower-left
corner. The membrane block comes from :mod:`anf.elements.membrane` and the
bending block from the same module's generalized plate element, which reaches
the private ``anf.plate`` constructors through one adapter. With ``B = 0`` the
two blocks share no element coupling; the composite action comes from the
shared nodal displacements.

The result is an in-memory object only: no artifact, CLI or MCP surface is
wired for schema 1.8, and the result never claims verification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import math
import platform

import numpy as np

from ._linear import MAX_RELATIVE_RESIDUAL, relative_residual
from .assembly import DenseAssembly
from .elements.membrane import (
    MembraneQ4,
    membrane_q4,
    plate_centre_curvature,
    plate_q4_general,
)
from .materials import PlaneStressMaterial, voigt_rotations
from .model import _flat_field_fixed, canonical_flat_field_input_hash, validate_flat_field_model
from .structures import StructureSolveError
from .verification import _json

__all__ = ["FieldLayout", "FlatPlateFields", "solve_flat_field"]

DOFS = ("u", "v", "w", "beta_x", "beta_y")
DOFS_PER_NODE = len(DOFS)
MEMBRANE_DOFS = (0, 1)
PLATE_DOFS = (2, 3, 4)
ROTATIONAL_DOFS = (3, 4)


@dataclass(frozen=True, slots=True)
class FieldLayout:
    """Mesh, field basis and DOF layout of a flat composite field."""

    lx: float
    ly: float
    nx: int
    ny: int
    thickness: float
    origin: tuple
    e1: tuple
    e2: tuple
    e3: tuple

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
        """Number of field-axis DOFs."""
        return DOFS_PER_NODE * self.node_count

    def coordinates(self):
        """Field-axis node coordinates, shape ``(node_count, 2)``."""
        x = np.arange(self.nx + 1) * self.lx / self.nx
        y = np.arange(self.ny + 1) * self.ly / self.ny
        grid_x, grid_y = np.meshgrid(x, y)
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])

    def global_coordinates(self):
        """Global node coordinates, shape ``(node_count, 3)``."""
        basis = np.asarray([self.e1, self.e2], dtype=float)
        return np.asarray(self.origin, dtype=float) + self.coordinates() @ basis

    def element_nodes(self, i, j):
        """Corner node indices counter-clockwise from the lower-left corner."""
        width = self.nx + 1
        return (j * width + i, j * width + i + 1, (j + 1) * width + i + 1, (j + 1) * width + i)

    def elements(self):
        """Element connectivity, shape ``(element_count, 4)``."""
        return np.array([self.element_nodes(i, j)
                         for j in range(self.ny) for i in range(self.nx)])

    def dof_labels(self):
        """DOF labels such as ``node3/u`` in global DOF order."""
        return tuple(f"node{node}/{name}"
                     for node in range(self.node_count) for name in DOFS)

    def to_global(self, field_vector):
        """Map field-axis components ``(..., 3)`` to global axes."""
        basis = np.asarray([self.e1, self.e2, self.e3], dtype=float)
        return np.asarray(field_vector, dtype=float) @ basis


@dataclass(frozen=True, slots=True)
class FlatPlateFields:
    """In-memory result of a flat composite field static analysis.

    ``element_membrane_forces`` (N/m) and ``element_moments`` (N*m/m) are
    separate labels and are never merged. ``verification_status`` stays
    ``solved_unverified``: the residual gate is a numerical check, not a
    verification against an independent reference.
    """

    mesh: FieldLayout
    displacement: np.ndarray
    reactions: np.ndarray
    element_centres: np.ndarray
    element_membrane_forces: np.ndarray
    element_moments: np.ndarray
    element_strain_stress: tuple
    element_stress_material_axes: np.ndarray
    material_axis_angle: float
    strain_energy: float
    relative_residual: float
    backward_error: float
    scaled_residual: float
    dof_labels: tuple
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def _material(row):
    """Build the plane-stress material from a validated material block."""
    return PlaneStressMaterial(
        row["young_modulus_1"], row["young_modulus_2"], row["poisson_ratio_12"],
        row["shear_modulus_12"], axis_angle=math.radians(row["axis_angle_deg"]),
        transverse_shear_modulus=row["transverse_shear_modulus"],
    )


def _layout(parameters):
    orientation = parameters["orientation"]
    if orientation is None:
        origin, e1, e2, e3 = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    else:
        origin = tuple(orientation["origin"])
        e1, e2, e3 = (tuple(orientation[name]) for name in ("e1", "e2", "e3"))
    return FieldLayout(lx=parameters["lx"], ly=parameters["ly"], nx=parameters["nx"],
                       ny=parameters["ny"], thickness=parameters["thickness"],
                       origin=origin, e1=e1, e2=e2, e3=e3)


def _versions():
    try:
        anf_version = version("ai-native-fem")
    except PackageNotFoundError:  # running from a source tree without metadata
        anf_version = "unknown"
    return {"anf": anf_version, "python": platform.python_version(), "numpy": np.__version__}


def _normalized_hash(parameters, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.8 projection."""
    payload = {
        "problem_type": "flat_plate_field",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "static"},
        "projection": "anf.flat_plate_field.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _stability_checked_solve(matrix, rhs):
    """Dense solve behind the scaled-eigenvalue stability gate."""
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        raise StructureSolveError("non_finite_result",
                                  "non-finite free stiffness or effective load")
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0):
        raise StructureSolveError("unstable_or_ill_conditioned",
                                  "non-positive free stiffness diagonal")
    scales = 1 / np.sqrt(diagonal)
    symmetric = (scales[:, None] * matrix) * scales
    try:
        eigenvalues = np.linalg.eigvalsh(symmetric)
    except np.linalg.LinAlgError as error:
        raise StructureSolveError("unstable_or_ill_conditioned",
                                  "free stiffness factorization failed") from error
    if not np.isfinite(eigenvalues).all():
        raise StructureSolveError("non_finite_result",
                                  "non-finite equilibrated stiffness spectrum")
    limit = 64 * np.finfo(float).eps * len(rhs) * eigenvalues[-1]
    if eigenvalues[0] <= limit:
        raise StructureSolveError(
            "unstable_or_ill_conditioned",
            f"smallest scaled stiffness eigenvalue {eigenvalues[0]:.6g} "
            f"is at or below {limit:.6g}")
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as error:
        raise StructureSolveError("unstable_or_ill_conditioned",
                                  "free stiffness factorization failed") from error


def _scaled_residual(matrix, displacement, rhs, rotational, length):
    """Residual with the beta rows divided by a characteristic length."""
    gap = matrix @ displacement - rhs
    if not np.isfinite(gap).all():
        raise StructureSolveError("non_finite_result", "non-finite free force balance")
    if not np.any(rhs):
        return 0.0 if not np.any(gap) else math.inf
    length_fraction, length_exponent = math.frexp(length)
    scaled = []
    for vector in (gap, rhs):
        fraction, exponent = np.frexp(vector)
        fraction[rotational] /= length_fraction
        exponent[rotational] -= length_exponent
        scaled.append((fraction, exponent))
    power = max(int(np.max(exponent[fraction != 0])) for fraction, exponent in scaled
                if np.any(fraction))
    norms = [np.linalg.norm(np.ldexp(fraction, exponent - power))
             for fraction, exponent in scaled]
    return float(norms[0] / norms[1]) if norms[1] else math.inf


def _blocks(parameters, material):
    """Element matrices and geometry of a flat field declaration."""
    nx, ny, thickness = parameters["nx"], parameters["ny"], parameters["thickness"]
    width, height = parameters["lx"] / nx, parameters["ly"] / ny
    stiffness_field = material.rotated_stiffness
    membrane = membrane_q4(width, height, thickness, stiffness_field)
    bending = thickness ** 3 / 12.0 * stiffness_field
    shear_coefficient = (parameters["shear_factor"] * material.transverse_shear_modulus
                         * thickness)
    plate, unit_load = plate_q4_general(width, height, bending, shear_coefficient,
                                        parameters["formulation"])
    return width, height, stiffness_field, bending, membrane, plate, unit_load


def solve_flat_field(model, *, sparse=None):
    """Solve a schema 1.8 flat composite field declaration.

    ``model`` is a validated declaration or a raw schema 1.8 document. Pass a
    :class:`anf.backends.scipy.SparseSolve` as ``sparse`` to use the sparse
    direct path; no iterative solver is used.
    """
    spec = validate_flat_field_model(model)
    return _solve_flat_field(spec.model, spec.supports, spec.loads, sparse=sparse,
                             input_hash=canonical_flat_field_input_hash(spec))


def _solve_flat_field(parameters, supports, loads, *, sparse=None, input_hash=None):
    """Solve normalized flat field inputs; the public entry validates first.

    Element-level fixtures that the schema 1.8 envelope rejects (a 1x1 field,
    the A6 refinement study) reach the solver through this entry with
    hand-built normalized inputs, exactly as the design record requires.
    """
    nx, ny, thickness = parameters["nx"], parameters["ny"], parameters["thickness"]
    lx, ly = parameters["lx"], parameters["ly"]
    material = _material(parameters["material"])
    layout = _layout(parameters)
    width, height, stiffness_field, bending, membrane, plate, unit_load = _blocks(
        parameters, material)
    size = layout.dof_count
    assembly = (DenseAssembly(size) if sparse is None
                else sparse.assembly(size, layout.element_count * (8 ** 2 + 12 ** 2)))
    force = np.zeros(size)
    elements = layout.elements()
    for nodes in elements:
        membrane_dofs = np.array([DOFS_PER_NODE * node + k
                                  for node in nodes for k in MEMBRANE_DOFS])
        plate_dofs = np.array([DOFS_PER_NODE * node + k
                               for node in nodes for k in PLATE_DOFS])
        assembly.add(membrane_dofs, membrane)
        assembly.add(plate_dofs, plate)
        if loads["pressure"]:
            force[plate_dofs[::3]] += loads["pressure"] * unit_load[::3]
    basis = np.asarray([layout.e1, layout.e2, layout.e3], dtype=float)
    for key, vector in loads["nodal"].items():
        node = int(key)
        force[DOFS_PER_NODE * node:DOFS_PER_NODE * node + 3] += basis @ np.asarray(
            vector, dtype=float)

    values = {DOFS_PER_NODE * node + DOFS.index(name): 0.0
              for node, name in _flat_field_fixed(nx, ny, supports["bending"],
                                                  supports["inplane_mount"])}
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            values[DOFS_PER_NODE * node + DOFS.index(name)] = value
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
    rotational = np.isin(free % DOFS_PER_NODE, ROTATIONAL_DOFS)
    scaled = _scaled_residual(matrix, displacement[free], rhs, rotational, max(lx, ly))
    energy = float(displacement @ internal / 2.0)

    element = MembraneQ4(width, height, thickness, material)
    curvature = plate_centre_curvature(width, height)
    count = layout.element_count
    strains = np.zeros((count, 3))
    stresses = np.zeros((count, 3))
    membrane_forces = np.zeros((count, 3))
    moments = np.zeros((count, 3))
    for index, nodes in enumerate(elements):
        local_membrane = np.array([displacement[DOFS_PER_NODE * node + k]
                                   for node in nodes for k in MEMBRANE_DOFS])
        local_plate = np.array([displacement[DOFS_PER_NODE * node + k]
                                for node in nodes for k in PLATE_DOFS])
        strains[index] = element.strain(local_membrane)
        stresses[index] = stiffness_field @ strains[index]
        membrane_forces[index] = thickness * stresses[index]
        moments[index] = bending @ (curvature @ local_plate)
    _, stress_rotation = voigt_rotations(material.axis_angle)
    centres = layout.coordinates()[elements].mean(axis=1)

    return FlatPlateFields(
        mesh=layout,
        displacement=displacement,
        reactions=reactions,
        element_centres=centres,
        element_membrane_forces=membrane_forces,
        element_moments=moments,
        element_strain_stress=(strains, stresses),
        element_stress_material_axes=stresses @ stress_rotation.T,
        material_axis_angle=material.axis_angle,
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        dof_labels=layout.dof_labels(),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(parameters, supports, loads),
    )
