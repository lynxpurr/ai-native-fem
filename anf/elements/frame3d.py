"""Three-dimensional Euler-Bernoulli members in a right-handed local basis."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
import math
import platform
from types import MappingProxyType

import numpy as np

from .._linear import (MAX_RELATIVE_RESIDUAL, checked_arithmetic, positive,
                       strain_energy)
from ..assembly import DenseAssembly
from ..sections import Section

DOF = ("ux", "uy", "uz", "rx", "ry", "rz")
FORCES = ("fx", "fy", "fz", "mx", "my", "mz")
REFERENCE_TOLERANCE = 1e-8
_REFERENCE_CANDIDATES = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
_SIGN_FLIP = np.diag([1.0, -1.0, 1.0, -1.0])


def _point(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have three finite components")
    return array


def local_basis(start, end, reference=(0.0, 0.0, 1.0),
                tolerance=REFERENCE_TOLERANCE):
    """Return rows ``[ex, ey, ez]`` and the local-axis diagnostic.

    ``ex`` joins ``start`` to ``end``.  ``ey`` is the unit reference
    direction projected perpendicular to ``ex``; ``ez = ex x ey``.  When the
    reference is (nearly) parallel to the member it is replaced
    deterministically by ``+Z``, ``+Y`` then ``+X``; the diagnostic records
    the original and the actual reference, both angles and the determinant.
    """
    start, end = _point(start, "start"), _point(end, "end")
    tolerance = positive(tolerance, "tolerance")
    delta = end - start
    length = float(np.linalg.norm(delta))
    if not math.isfinite(length) or length == 0.0:
        raise ValueError("member length must be finite and positive")
    ex = delta / length

    reference = _point(reference, "reference vector")
    norm = float(np.linalg.norm(reference))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("reference vector must be finite and nonzero")
    reference = reference / norm
    original = reference.copy()

    projected = reference - float(reference @ ex) * ex
    fallback = False
    if float(np.linalg.norm(projected)) < tolerance:
        fallback = True
        for candidate in _REFERENCE_CANDIDATES:
            candidate = np.asarray(candidate)
            projected = candidate - float(candidate @ ex) * ex
            if float(np.linalg.norm(projected)) >= tolerance:
                reference = candidate
                break
        else:
            raise ValueError("no stable reference direction")

    ey = projected / float(np.linalg.norm(projected))
    ez = np.cross(ex, ey)
    ez = ez / float(np.linalg.norm(ez))
    ey = np.cross(ez, ex)
    ey = ey / float(np.linalg.norm(ey))
    axes = np.vstack((ex, ey, ez))
    diagnostic = {
        "fallback": fallback,
        "original_reference": [float(value) for value in original],
        "actual_reference": [float(value) for value in reference],
        "angle_to_original_deg": math.degrees(
            math.acos(min(1.0, max(-1.0, float(ex @ original))))),
        "angle_to_actual_deg": math.degrees(
            math.acos(min(1.0, max(-1.0, float(ex @ reference))))),
        "determinant": float(np.linalg.det(axes)),
    }
    return axes, diagnostic


def _bending_block(rigidity, length, shear=None):
    """4x4 [w, theta] block with theta = +dw/dx.

    ``shear`` is Phi = 12 EI / (kappa G A L^2); None means Euler-Bernoulli.
    """
    if shear is None:
        return rigidity / length**3 * np.array([
            [12.0, 6.0 * length, -12.0, 6.0 * length],
            [6.0 * length, 4.0 * length**2, -6.0 * length, 2.0 * length**2],
            [-12.0, -6.0 * length, 12.0, -6.0 * length],
            [6.0 * length, 2.0 * length**2, -6.0 * length, 4.0 * length**2],
        ])
    denominator = (1.0 + shear) * length**3
    return rigidity / denominator * np.array([
        [12.0, 6.0 * length, -12.0, 6.0 * length],
        [6.0 * length, (4.0 + shear) * length**2, -6.0 * length,
         (2.0 - shear) * length**2],
        [-12.0, -6.0 * length, 12.0, -6.0 * length],
        [6.0 * length, (2.0 - shear) * length**2, -6.0 * length,
         (4.0 + shear) * length**2],
    ])


@checked_arithmetic
def frame3d_local(young_modulus, shear_modulus, area, iy, iz, torsion, length, *,
                  theory="euler", shear_correction=5.0 / 6.0):
    """12x12 local stiffness for ``[u, v, w, rx, ry, rz]`` at each end.

    ``torsion`` is the St. Venant constant ``J``; the mass polar moment
    ``ip`` is not accepted here (it belongs to :func:`frame3d_mass`).
    ``theory="timoshenko"`` uses the exact interpolated block with
    ``Phi = 12 EI / (kappa G A L^2)``; ``shear_correction`` defaults to 5/6.
    """
    young_modulus = positive(young_modulus, "young_modulus")
    shear_modulus = positive(shear_modulus, "shear_modulus")
    area = positive(area, "area")
    iy = positive(iy, "iy")
    iz = positive(iz, "iz")
    torsion = positive(torsion, "torsion")
    length = positive(length, "length")
    if theory not in ("euler", "timoshenko"):
        raise ValueError("unknown theory")
    if theory == "timoshenko":
        shear_correction = positive(shear_correction, "shear_correction")

    stiffness = np.zeros((12, 12))
    axial = young_modulus * area / length
    twist = shear_modulus * torsion / length
    stiffness[0, 0] = stiffness[6, 6] = axial
    stiffness[0, 6] = stiffness[6, 0] = -axial
    stiffness[3, 3] = stiffness[9, 9] = twist
    stiffness[3, 9] = stiffness[9, 3] = -twist

    if theory == "euler":
        phi_z = phi_y = None
    else:
        effective_area = shear_correction * area
        phi_z = 12.0 * young_modulus * iz / (
            shear_modulus * effective_area * length**2)
        phi_y = 12.0 * young_modulus * iy / (
            shear_modulus * effective_area * length**2)
    bend_z = _bending_block(young_modulus * iz, length, phi_z)
    bend_y = _SIGN_FLIP @ _bending_block(young_modulus * iy, length, phi_y) @ _SIGN_FLIP
    for block, dofs in ((bend_z, (1, 5, 7, 11)), (bend_y, (2, 4, 8, 10))):
        stiffness[np.ix_(dofs, dofs)] += block
    if not np.isfinite(stiffness).all():
        raise ArithmeticError("non-finite frame stiffness")
    return stiffness


@checked_arithmetic
def frame3d_mass(density, area, length, polar):
    """12x12 consistent mass; ``polar`` is the mass polar second moment.

    The St. Venant constant ``J`` is not accepted here: it belongs to the
    stiffness only.
    """
    density = positive(density, "density")
    area = positive(area, "area")
    length = positive(length, "length")
    polar = positive(polar, "polar")

    mass = np.zeros((12, 12))
    axial = density * area * length
    mass[0, 0] = mass[6, 6] = 2.0 * axial / 6.0
    mass[0, 6] = mass[6, 0] = axial / 6.0
    twist = density * polar * length
    mass[3, 3] = mass[9, 9] = 2.0 * twist / 6.0
    mass[3, 9] = mass[9, 3] = twist / 6.0
    bend = density * area * length / 420.0 * np.array([
        [156.0, 22.0 * length, 54.0, -13.0 * length],
        [22.0 * length, 4.0 * length**2, 13.0 * length, -3.0 * length**2],
        [54.0, 13.0 * length, 156.0, -22.0 * length],
        [-13.0 * length, -3.0 * length**2, -22.0 * length, 4.0 * length**2],
    ])
    bend_y = _SIGN_FLIP @ bend @ _SIGN_FLIP
    for block, dofs in ((bend, (1, 5, 7, 11)), (bend_y, (2, 4, 8, 10))):
        mass[np.ix_(dofs, dofs)] += block
    if not np.isfinite(mass).all():
        raise ArithmeticError("non-finite frame mass")
    return mass


_COMPONENT_LOCAL = {"rx": 3, "ry": 4, "rz": 5}


def _connection_set(member, step):
    """Return local rod-end DOFs and springs active on one segment."""
    connections = member.get("end_connections", {})
    indices = []
    springs = []
    if step == 0:
        for name, entry in connections.get("i", {}).items():
            indices.append(_COMPONENT_LOCAL[name])
            springs.append(0.0 if entry["kind"] == "release"
                           else entry["stiffness"])
    if step == member["elements"] - 1:
        for name, entry in connections.get("j", {}).items():
            indices.append(6 + _COMPONENT_LOCAL[name])
            springs.append(0.0 if entry["kind"] == "release"
                           else entry["stiffness"])
    return tuple(indices), tuple(springs)


def _condense_local(stiffness, connected, springs, member_force=None,
                    node_force=None):
    """Schur-condense rotational end connections out of a 12x12 local matrix.

    ``connected`` lists rod-end local DOFs with a release (spring 0) or a
    linear spring to the matching node DOF; ``node_force`` has one entry per
    connected DOF.  The returned matrix and load use the natural local order;
    with no connections the matrix is returned unchanged.
    """
    connected = tuple(sorted(connected))
    connected_list = list(connected)
    force = (np.zeros(12) if member_force is None
             else np.asarray(member_force, dtype=float))
    if not connected:
        return np.array(stiffness, dtype=float, copy=True), force.copy()
    rigid = [index for index in range(12) if index not in connected]
    spring = np.diag(springs) if len(springs) else np.zeros((0, 0))
    system = stiffness[np.ix_(connected, connected)] + spring
    coupling = np.vstack((stiffness[np.ix_(rigid, connected)], -spring))
    retained = np.zeros((len(rigid) + len(connected),
                         len(rigid) + len(connected)))
    retained[:len(rigid), :len(rigid)] = stiffness[np.ix_(rigid, rigid)]
    retained[len(rigid):, len(rigid):] = spring
    condensed = retained - coupling @ np.linalg.solve(system, coupling.T)
    local_force = np.zeros(len(rigid) + len(connected))
    local_force[:len(rigid)] = force[rigid]
    if node_force is not None:
        local_force[len(rigid):] = node_force
    local_force -= coupling @ np.linalg.solve(system, force[connected_list])
    natural = np.zeros((12, 12))
    order = list(rigid) + list(connected)
    natural[np.ix_(order, order)] = condensed
    natural_force = np.zeros(12)
    natural_force[order] = local_force
    return natural, natural_force


def _rod_displacement(stiffness, connected, springs, node_local,
                      member_force=None):
    """Recover rod-end local rotations and spring slip after condensation."""
    connected = tuple(sorted(connected))
    connected_list = list(connected)
    if not connected:
        return (np.asarray(node_local, dtype=float).copy(),
                np.zeros(0), np.zeros(0))
    rigid = [index for index in range(12) if index not in connected]
    spring = np.diag(springs) if len(springs) else np.zeros((0, 0))
    force = (np.zeros(12) if member_force is None
             else np.asarray(member_force, dtype=float))
    system = stiffness[np.ix_(connected, connected)] + spring
    recovered = np.linalg.solve(
        system,
        force[connected_list]
        - stiffness[np.ix_(connected, rigid)] @ node_local[rigid]
        + spring @ node_local[connected_list])
    rod = np.asarray(node_local, dtype=float).copy()
    rod[connected_list] = recovered
    slip = node_local[connected_list] - recovered
    return rod, slip, spring @ slip


@dataclass(frozen=True, slots=True)
class Frame3D:
    """Euler-Bernoulli member with ``[ux, uy, uz, rx, ry, rz]`` at each end.

    ``axes`` holds the local basis rows ``[ex, ey, ez]`` expressed in global
    coordinates.  Build a member from node coordinates with
    :meth:`from_nodes`, which also returns the local-axis diagnostic.
    """

    length: float
    young_modulus: float
    poisson_ratio: float
    section: Section
    axes: tuple
    theory: str = "euler"
    shear_correction: float = 5.0 / 6.0

    def __post_init__(self):
        object.__setattr__(self, "length", positive(self.length, "length"))
        object.__setattr__(self, "young_modulus",
                           positive(self.young_modulus, "young_modulus"))
        poisson = float(self.poisson_ratio)
        if not math.isfinite(poisson) or not 0.0 <= poisson < 0.5:
            raise ValueError("poisson_ratio must satisfy 0 <= nu < 0.5")
        object.__setattr__(self, "poisson_ratio", poisson)
        if self.theory not in ("euler", "timoshenko"):
            raise ValueError("unknown theory")
        object.__setattr__(self, "shear_correction",
                           positive(self.shear_correction, "shear_correction"))
        if not isinstance(self.section, Section):
            raise TypeError("section must be a Section")
        axes = np.asarray(self.axes, dtype=float)
        if axes.shape != (3, 3) or not np.isfinite(axes).all():
            raise ValueError("axes must be a finite 3x3 matrix")
        if float(np.max(np.abs(axes @ axes.T - np.eye(3)))) > 1e-12:
            raise ValueError("axes must be orthonormal")
        if abs(float(np.linalg.det(axes)) - 1.0) > 1e-12:
            raise ValueError("axes must be right-handed")
        object.__setattr__(self, "axes",
                           tuple(tuple(float(value) for value in row) for row in axes))

    @classmethod
    def from_nodes(cls, start, end, *, young_modulus, poisson_ratio, section,
                   reference=(0.0, 0.0, 1.0), theory="euler",
                   shear_correction=5.0 / 6.0):
        """Build a member and return ``(member, local_axis_diagnostic)``."""
        start, end = _point(start, "start"), _point(end, "end")
        length = float(np.linalg.norm(end - start))
        axes, diagnostic = local_basis(start, end, reference)
        member = cls(length, young_modulus, poisson_ratio, section,
                     tuple(tuple(float(value) for value in row) for row in axes),
                     theory, shear_correction)
        return member, diagnostic

    @property
    def shear_modulus(self):
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def axes_array(self):
        return np.asarray(self.axes, dtype=float)

    def transformation(self):
        """Map global ``[u, v, w, rx, ry, rz]`` pairs to the local basis."""
        return np.kron(np.eye(4), self.axes_array)

    @checked_arithmetic
    def local_stiffness(self):
        section = self.section
        return frame3d_local(self.young_modulus, self.shear_modulus,
                             section.area, section.iy, section.iz, section.j,
                             self.length, theory=self.theory,
                             shear_correction=self.shear_correction)

    @checked_arithmetic
    def stiffness(self):
        transform = self.transformation()
        return transform.T @ self.local_stiffness() @ transform

    @checked_arithmetic
    def local_mass(self, density):
        return frame3d_mass(density, self.section.area, self.length,
                            self.section.ip)

    @checked_arithmetic
    def mass(self, density):
        transform = self.transformation()
        return transform.T @ self.local_mass(density) @ transform


@dataclass(frozen=True, slots=True)
class Frame3DMesh:
    """Deterministic node, member, segment and DOF order for a frame."""

    node_order: tuple
    member_order: tuple
    coordinates: tuple
    node_dofs: tuple
    segments: tuple
    longest_member: float
    dof_count: int


@dataclass(frozen=True)
class Frame3DResult:
    """In-memory result of a linear three-dimensional frame solve."""

    mesh: Frame3DMesh
    displacement: np.ndarray
    reactions: np.ndarray
    member_end_actions: np.ndarray
    member_end_rotations: np.ndarray
    local_axes: tuple
    diagnostics: tuple
    strain_energy: float
    relative_residual: float
    backward_error: float
    dof_labels: tuple
    versions: dict
    input_hash: str


def _mesh(model):
    from ..structures import StructureSolveError

    nodes = model.model["nodes"]
    members = model.model["members"]
    node_order = [("input", name) for name in nodes]
    coordinates = [tuple(float(value) for value in nodes[name]) for name in nodes]
    node_index = {name: index for index, name in enumerate(nodes)}
    member_order = tuple(members)
    segments = []
    axes = {}
    longest = 0.0
    for name in member_order:
        member = members[name]
        start = np.asarray(nodes[member["i"]], dtype=float)
        end = np.asarray(nodes[member["j"]], dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if not math.isfinite(length) or length == 0.0:
            raise StructureSolveError("unrepresentable_geometry",
                                      "member length is not finite and positive")
        longest = max(longest, length)
        basis, diagnostic = local_basis(start, end, member["reference_vector"])
        axes[name] = (tuple(tuple(float(value) for value in row) for row in basis),
                      dict(diagnostic))
        count = member["elements"]
        indices = [node_index[member["i"]]]
        for step in range(1, count):
            fraction = step / count
            indices.append(len(coordinates))
            coordinates.append(tuple(float(left + fraction * (right - left))
                                     for left, right in zip(start, end, strict=True)))
            node_order.append(("generated", name, step))
        indices.append(node_index[member["j"]])
        for step, (left, right) in enumerate(pairwise(indices)):
            segments.append((name, step, left, right, length / count))
    width = len(DOF)
    dof_count = width * len(coordinates)
    node_dofs = tuple(tuple(range(width * index, width * index + width))
                      for index in range(len(coordinates)))
    return Frame3DMesh(tuple(node_order), member_order, tuple(coordinates),
                       node_dofs, tuple(segments), longest, dof_count), axes


def _element(member, length, axes):
    return Frame3D(length, member["young_modulus"], member["poisson_ratio"],
                   Section(**member["section"]), axes,
                   member.get("theory", "euler"),
                   member.get("shear_correction", 5.0 / 6.0))


def _assemble(model, mesh, axes, sparse=None):
    assembly = (DenseAssembly(mesh.dof_count) if sparse is None else
                sparse.assembly(mesh.dof_count, 144 * len(mesh.segments)))
    for name, step, left, right, length in mesh.segments:
        member = model.model["members"][name]
        element = _element(member, length, axes[name][0])
        local = element.local_stiffness()
        connected, springs = _connection_set(member, step)
        if connected:
            local, _ = _condense_local(local, connected, springs)
        transform = np.kron(np.eye(4), np.asarray(axes[name][0]))
        assembly.add((*mesh.node_dofs[left], *mesh.node_dofs[right]),
                     transform.T @ local @ transform)
    return assembly.finish() if sparse is None else sparse.assembled(assembly)


def _assemble_mass(model, mesh, axes):
    """Assemble the consistent mass matrix (requires member densities)."""
    assembly = DenseAssembly(mesh.dof_count)
    for name, _, left, right, length in mesh.segments:
        member = model.model["members"][name]
        density = member.get("density")
        if density is None:
            raise ValueError("member density is required for mass assembly")
        element = _element(member, length, axes[name][0])
        assembly.add((*mesh.node_dofs[left], *mesh.node_dofs[right]),
                     element.mass(density))
    return assembly.finish()


def _nodal_force(model, mesh):
    force = np.zeros(mesh.dof_count)
    node_index = {key[1]: index for index, key in enumerate(mesh.node_order)
                  if key[0] == "input"}
    for name, row in model.loads["nodal"].items():
        for component, value in row.items():
            force[mesh.node_dofs[node_index[name]][FORCES.index(component)]] += value
    return force


def _backward_error(matrix, displacement, rhs, *, sparse):
    gap = matrix @ displacement - rhs
    if not np.isfinite(gap).all():
        raise ArithmeticError("non-finite free force balance")
    if sparse:
        row_norm = float(np.asarray(abs(matrix).sum(axis=1)).max())
    else:
        row_norm = float(np.max(np.abs(matrix).sum(axis=1)))
    scale = (row_norm * float(np.max(np.abs(displacement), initial=0.0))
             + float(np.max(np.abs(rhs), initial=0.0)))
    if scale == 0.0:
        return 0.0 if not np.any(gap) else math.inf
    return float(np.max(np.abs(gap)) / scale)


def _dof_labels(mesh):
    labels = []
    for key in mesh.node_order:
        labels.extend((*key, component) for component in DOF)
    return tuple(labels)


def _versions():
    try:
        package = version("ai-native-fem")
    except PackageNotFoundError:
        package = "uninstalled"
    try:
        import scipy
    except ImportError:  # pragma: no cover - the sparse backend imports it first
        scipy_version = "uninstalled"
    else:
        scipy_version = scipy.__version__
    return {"anf": package, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy_version}


def solve_frame3d(model):
    """Solve a validated schema 1.7 spatial-structure declaration (dense)."""
    return _solve_frame3d(model)


def _solve_frame3d(model, *, sparse=None, nodal_force=None):
    """Solve a schema 1.7 declaration with the dense or SciPy backend.

    ``nodal_force`` is a private test hook for a complete global 6N force
    vector; only the declaration's nodal loads are part of the public schema.
    """
    from ..model import canonical_frame3d_input_hash
    from ..structures import StructureSolveError, _equilibrate, _residual

    if getattr(model, "schema_version", None) != "1.7":
        raise ValueError("solve_frame3d requires a schema 1.7 spatial-structure declaration")
    mesh, axes = _mesh(model)
    stiffness = _assemble(model, mesh, axes, sparse)
    if nodal_force is None:
        force = _nodal_force(model, mesh)
    else:
        force = np.asarray(nodal_force, dtype=float)
        if force.shape != (mesh.dof_count,) or not np.isfinite(force).all():
            raise ValueError("nodal_force must be a finite vector of 6N components")

    node_index = {key[1]: index for index, key in enumerate(mesh.node_order)
                  if key[0] == "input"}
    displacement = np.zeros(mesh.dof_count)
    fixed = []
    for name, row in model.model["supports"].items():
        for component, value in row.items():
            dof = mesh.node_dofs[node_index[name]][DOF.index(component)]
            displacement[dof] = value
            fixed.append(dof)
    fixed = np.asarray(sorted(set(fixed)), dtype=int)
    free = np.setdiff1d(np.arange(mesh.dof_count), fixed)
    residual = 0.0
    backward = 0.0
    if free.size:
        if sparse is None:
            matrix = stiffness[np.ix_(free, free)]
            rhs = force[free] - stiffness[np.ix_(free, fixed)] @ displacement[fixed]
            displacement[free] = _equilibrate(matrix, rhs)
        else:
            matrix = stiffness[free, :][:, free]
            rhs = force[free] - stiffness[free, :][:, fixed] @ displacement[fixed]
            displacement[free] = sparse.solve(matrix, rhs, structural=True)
        rotational = np.isin(free % len(DOF), (3, 4, 5))
        residual = _residual(matrix, displacement[free], rhs, rotational,
                             mesh.longest_member)
        if not math.isfinite(residual) or residual > MAX_RELATIVE_RESIDUAL:
            raise StructureSolveError(
                "relative_residual_exceeded",
                "free-DOF relative residual exceeds 1e-8")
        backward = _backward_error(matrix, displacement[free], rhs,
                                   sparse=sparse is not None)

    internal = stiffness @ displacement
    reactions = np.zeros_like(force)
    reactions[fixed] = (internal - force)[fixed]
    diagnostics = []
    for name in mesh.member_order:
        for end, rows in model.model["members"][name].get(
                "end_connections", {}).items():
            for component, entry in rows.items():
                if entry["kind"] == "release":
                    diagnostics.append(f"released_dof:{name}:{end}:{component}")
    end_actions = np.zeros((len(mesh.member_order), 2, len(DOF)))
    end_rotations = np.zeros((len(mesh.member_order), 2, 3))
    member_index = {name: index for index, name in enumerate(mesh.member_order)}
    for name, step, left, right, length in mesh.segments:
        member = model.model["members"][name]
        element = _element(member, length, axes[name][0])
        dofs = np.array([*mesh.node_dofs[left], *mesh.node_dofs[right]])
        local_node = element.transformation() @ displacement[dofs]
        connected, springs = _connection_set(member, step)
        rod = local_node
        if connected:
            rod, _, _ = _rod_displacement(element.local_stiffness(), connected,
                                          springs, local_node)
        actions = (element.local_stiffness() @ rod).reshape(2, len(DOF))
        index = member_index[name]
        if step == 0:
            end_actions[index, 0] = actions[0]
            end_rotations[index, 0] = rod[3:6]
        if step == member["elements"] - 1:
            end_actions[index, 1] = actions[1]
            end_rotations[index, 1] = rod[9:12]

    if sparse is None:
        energy = strain_energy(stiffness, displacement)
    else:
        energy = 0.5 * float(displacement @ internal)
    if not all(np.isfinite(array).all() for array in
               (displacement, reactions, end_actions, end_rotations)):
        raise ArithmeticError("non-finite frame result")
    if not math.isfinite(energy):
        raise ArithmeticError("non-finite frame strain energy")
    local_axes = tuple((name, axes[name][0], MappingProxyType(axes[name][1]))
                       for name in mesh.member_order)
    return Frame3DResult(mesh, displacement, reactions, end_actions,
                         end_rotations, local_axes, tuple(diagnostics), energy,
                         residual, backward, _dof_labels(mesh), _versions(),
                         canonical_frame3d_input_hash(model))
