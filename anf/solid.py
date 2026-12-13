"""Solid block: fully integrated Hex8 elements on a structured axis-aligned block.

The mesh is one axis-aligned block at the origin with uniform segment counts;
node ``k * (nx+1)(ny+1) + j * (nx+1) + i`` and element corners in the frozen
Hex8 natural order. The solve semantics inherit schema 1.8 verbatim: the
Jacobi-scaled spectral stability gate, an unscaled dense solve, the 1e-8
free-DOF relative residual gate, reactions from the fixed rows of ``K u - f``
and the energy bracket order of :mod:`anf.fields` — the stability gate and
the scaled-residual measurement are the very functions that module uses, so a
zero-pressure solid degenerates bit-for-bit like the flat field. The sparse
path takes a :class:`anf.backends.scipy.SparseSolve` and applies its
structural gate; an unstable system can therefore surface as
``relative_residual_exceeded`` on the sparse path where the dense path stops
at ``unstable_or_ill_conditioned``.

Fully integrated hexahedra lock in bending-dominated slender and
near-incompressible regimes; that limitation is explicit and uncorrected.
The result is an in-memory object only: no artifact, CLI or MCP surface is
wired for schema 1.11, and the result never claims verification.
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
from .elements.hex8 import hex8_body_load, hex8_face_load, hex8_stiffness, isotropic_d
from .fields import _scaled_residual, _stability_checked_solve
from .model import canonical_solid_input_hash, validate_solid_model
from .structures import StructureSolveError
from .verification import _json

__all__ = ["SolidBox", "SolidField", "SolidResult", "recover_solid_field",
           "solve_solid"]

DOFS = ("ux", "uy", "uz")
DOFS_PER_NODE = 3


@dataclass(frozen=True, slots=True)
class SolidBox:
    """Axis-aligned structured hexahedral block fixed at the origin."""

    lx: float
    ly: float
    lz: float
    nx: int
    ny: int
    nz: int

    @property
    def node_count(self):
        """Number of mesh nodes."""
        return (self.nx + 1) * (self.ny + 1) * (self.nz + 1)

    @property
    def dof_count(self):
        """Number of translational DOFs."""
        return DOFS_PER_NODE * self.node_count

    @property
    def element_count(self):
        """Number of hexahedral elements."""
        return self.nx * self.ny * self.nz

    def node_id(self, i, j, k):
        """Zero-based internal node index."""
        return i + j * (self.nx + 1) + k * (self.nx + 1) * (self.ny + 1)

    def element_index(self, i, j, k):
        """Zero-based element index in the connectivity order."""
        return k * self.nx * self.ny + j * self.nx + i

    def coordinates(self):
        """Node coordinates in node_id order (k outer, i inner)."""
        points = []
        for k in range(self.nz + 1):
            for j in range(self.ny + 1):
                for i in range(self.nx + 1):
                    points.append((i * self.lx / self.nx, j * self.ly / self.ny,
                                   k * self.lz / self.nz))
        return np.array(points, dtype=float)

    def elements(self):
        """Connectivity (element_count, 8) in the frozen corner order."""
        cells = []
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    cells.append([
                        self.node_id(i, j, k), self.node_id(i + 1, j, k),
                        self.node_id(i + 1, j + 1, k), self.node_id(i, j + 1, k),
                        self.node_id(i, j, k + 1), self.node_id(i + 1, j, k + 1),
                        self.node_id(i + 1, j + 1, k + 1), self.node_id(i, j + 1, k + 1),
                    ])
        return np.array(cells)

    def face_elements(self, face):
        """Element indices owning element faces on one block face.

        Element (i, j, k) touches node planes ``i/i+1`` etc., so the layer
        adjacent to a ``_max`` face carries the ``count - 1`` index.
        """
        axis = {"x": 0, "y": 1, "z": 2}[face[0]]
        outer = {"x_min": 0, "x_max": self.nx - 1, "y_min": 0,
                 "y_max": self.ny - 1, "z_min": 0, "z_max": self.nz - 1}[face]
        indices = []
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    if (i, j, k)[axis] == outer:
                        indices.append(self.element_index(i, j, k))
        return indices

    def face_nodes(self, face):
        """Zero-based node ids on one block face (node planes carry the count)."""
        axis = {"x": 0, "y": 1, "z": 2}[face[0]]
        index = {"x_min": 0, "x_max": self.nx, "y_min": 0,
                 "y_max": self.ny, "z_min": 0, "z_max": self.nz}[face]
        ids = []
        for k in range(self.nz + 1):
            for j in range(self.ny + 1):
                for i in range(self.nx + 1):
                    if (i, j, k)[axis] == index:
                        ids.append(self.node_id(i, j, k))
        return ids

    def dof_labels(self):
        """DOF labels such as ``node3/ux`` in global DOF order."""
        return tuple(f"node{node}/{name}"
                     for node in range(self.node_count) for name in DOFS)


def _element_dofs(nodes):
    """Interleaved global DOF ids of one element, 3 per node."""
    return (3 * nodes[:, None] + np.arange(3)).reshape(-1)


def _versions():
    try:
        anf_version = version("ai-native-fem")
    except PackageNotFoundError:  # running from a source tree without metadata
        anf_version = "unknown"
    return {"anf": anf_version, "python": platform.python_version(), "numpy": np.__version__}


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _normalized_hash(model, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.11 projection."""
    payload = {
        "problem_type": "solid_block",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(model),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "static"},
        "projection": "anf.solid_block.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SolidResult:
    """In-memory static result of a solid block solve.

    ``reactions`` carries ``(K u - f)`` on fixed rows and zero on free rows.
    ``material`` is the validated isotropic block so stress recovery stays
    self-contained. ``verification_status`` stays ``solved_unverified``: the
    residual gates are numerical checks, not verification against an
    independent reference.
    """

    mesh: SolidBox
    displacement: np.ndarray
    reactions: np.ndarray
    strain_energy: float
    relative_residual: float
    backward_error: float
    scaled_residual: float
    dof_labels: tuple
    elements: np.ndarray
    material: dict
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def solve_solid(model, *, sparse=None):
    """Solve a schema 1.11 solid block declaration.

    ``model`` is a validated declaration or a raw schema 1.11 document. Pass a
    :class:`anf.backends.scipy.SparseSolve` as ``sparse`` to use the sparse
    direct path; no iterative solver is used.
    """
    spec = validate_solid_model(model)
    return _solve_solid(spec.model, spec.supports, spec.loads, sparse=sparse,
                        input_hash=canonical_solid_input_hash(spec))


def _solve_solid(model, supports, loads, *, sparse=None, input_hash=None):
    """Solve normalized solid block inputs; the public entry validates first.

    Design-time fixtures the schema envelope rejects (the 3861-DOF scale
    anchor, the trigonometric manufactured family) reach the solver through
    this entry with hand-built normalized inputs, exactly as the design
    record requires; the input hash comes from the same projection function
    as the public path.
    """
    box = SolidBox(model["lx"], model["ly"], model["lz"],
                   model["nx"], model["ny"], model["nz"])
    d_matrix = isotropic_d(model["material"]["young_modulus"],
                           model["material"]["poisson_ratio"])
    coordinates = box.coordinates()
    cells = box.elements()
    size = box.dof_count
    assembly = (DenseAssembly(size) if sparse is None
                else sparse.assembly(size, cells.shape[0] * (3 * 8) ** 2))
    force = np.zeros(size)
    for nodes in cells:
        dofs = _element_dofs(nodes)
        assembly.add(dofs, hex8_stiffness(coordinates[nodes], d_matrix))
    for entry in loads["pressure"]:
        for index in box.face_elements(entry["face"]):
            dofs = _element_dofs(cells[index])
            force[dofs] += hex8_face_load(coordinates[cells[index]],
                                          entry["face"], entry["value"])
    body = loads["body"]
    if body:
        body = np.asarray(body, dtype=float)
        for nodes in cells:
            force[_element_dofs(nodes)] += hex8_body_load(coordinates[nodes], body)
    for key, entry in loads["nodal"].items():
        node = int(key)
        force[3 * node:3 * node + 3] += np.asarray(entry["force"], dtype=float)

    values = {}
    for entry in supports["faces"]:
        for node in box.face_nodes(entry["face"]):
            for name in entry["components"]:
                values[(node, DOFS.index(name))] = 0.0
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            values[(node, DOFS.index(name))] = value
    fixed = np.array(sorted(3 * node + dof for (node, dof) in values), dtype=int)
    free = np.setdiff1d(np.arange(size), fixed)
    prescribed = np.zeros(size)
    prescribed[fixed] = [values[(dof // 3, dof % 3)] for dof in fixed]

    stiffness = assembly.finish() if sparse is None else sparse.assembled(assembly)
    if sparse is None:
        matrix = stiffness[np.ix_(free, free)]
        coupling = stiffness[np.ix_(free, fixed)]
    else:
        matrix = stiffness[free, :][:, free]
        coupling = stiffness[free, :][:, fixed]
    rhs = force[free] - coupling @ prescribed[fixed]
    solution = np.zeros(0)
    if free.size:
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
                              np.zeros(free.size, dtype=bool),
                              max(model["lx"], model["ly"], model["lz"]))
    energy = float(displacement @ internal / 2.0)

    return SolidResult(
        mesh=box,
        displacement=displacement,
        reactions=reactions,
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        dof_labels=box.dof_labels(),
        elements=cells,
        material=_plain(model["material"]),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(model, supports, loads),
    )


@dataclass(frozen=True, slots=True)
class SolidField:
    """Recovered stress field of a solid solve, one row per evaluation point.

    Both blocks are element-major with eight points per element, so row ``i``
    carries the label ``(element i // 8, point i % 8, positions[i])``. Stresses
    are Voigt ``[sx, sy, sz, txy, tyz, txz]`` in Pa. The corner values are
    evaluated directly inside each element and are never averaged across
    elements: a shared mesh node legitimately carries different corner values
    from each adjacent element, and the result contract offers no undefined
    "nodal stress".
    """

    gauss_positions: np.ndarray
    gauss_stress: np.ndarray
    gauss_von_mises: np.ndarray
    corner_positions: np.ndarray
    corner_stress: np.ndarray
    element_count: int
    points_per_element: int = 8


def recover_solid_field(result):
    """Recover per-element Gauss-point and corner stresses from a solve.

    Gauss points carry the von Mises scalar; corners carry labels
    ``(element, corner, global position)`` with no cross-element averaging.
    """
    from .elements.hex8 import _GAUSS_POINTS, _HEX8_CORNERS, hex8_shape, hex8_strain

    d_matrix = isotropic_d(result.material["young_modulus"],
                           result.material["poisson_ratio"])
    coordinates = result.mesh.coordinates()
    gauss_positions, gauss_stress = [], []
    corner_positions, corner_stress = [], []
    for nodes in result.elements:
        local = result.displacement[_element_dofs(nodes)]
        element_coordinates = coordinates[nodes]
        for xi in _GAUSS_POINTS:
            for eta in _GAUSS_POINTS:
                for zeta in _GAUSS_POINTS:
                    values, _ = hex8_shape(xi, eta, zeta)
                    strain = hex8_strain(element_coordinates, local, xi, eta, zeta)
                    gauss_positions.append(values @ element_coordinates)
                    gauss_stress.append(d_matrix @ strain)
        for corner, natural in enumerate(_HEX8_CORNERS):
            strain = hex8_strain(element_coordinates, local, *natural)
            corner_positions.append(element_coordinates[corner])
            corner_stress.append(d_matrix @ strain)
    gauss_stress = np.array(gauss_stress)
    corner_stress = np.array(corner_stress)
    von_mises = np.sqrt(0.5 * (
        (gauss_stress[:, 0] - gauss_stress[:, 1]) ** 2
        + (gauss_stress[:, 1] - gauss_stress[:, 2]) ** 2
        + (gauss_stress[:, 2] - gauss_stress[:, 0]) ** 2
        + 6.0 * (gauss_stress[:, 3] ** 2 + gauss_stress[:, 4] ** 2
                 + gauss_stress[:, 5] ** 2)))
    return SolidField(
        gauss_positions=np.array(gauss_positions),
        gauss_stress=gauss_stress,
        gauss_von_mises=von_mises,
        corner_positions=np.array(corner_positions),
        corner_stress=corner_stress,
        element_count=len(result.elements),
    )
