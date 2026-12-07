"""Laminated plate: ply stacks, the ABD section matrices and the FSDT solve.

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

The element matrices come from the additive generalized constructor in
:mod:`anf.elements.membrane` (the single adapter seam of the private
``anf.plate`` constructors); the solver structure, residual gates and result
helpers are reused from :mod:`anf.fields` unchanged (schema 1.8 口径).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from ._linear import MAX_RELATIVE_RESIDUAL, relative_residual
from .assembly import DenseAssembly
from .elements.membrane import (
    COUPLED_MEMBRANE_ROWS,
    COUPLED_PLATE_ROWS,
    coupled_field_element,
    membrane_centre_strain,
    plate_centre_curvature,
    plate_centre_shear,
)
from .fields import (
    DOFS,
    DOFS_PER_NODE,
    ROTATIONAL_DOFS,
    FieldLayout,
    _layout,
    _scaled_residual,
    _stability_checked_solve,
    _versions,
)
from .materials import PlaneStressMaterial, rotated_stiffness, voigt_rotations
from .model import (
    ModelValidationError,
    _flat_field_fixed,
    canonical_laminated_plate_input_hash,
    validate_laminated_plate_model,
)
from .structures import StructureSolveError
from .verification import _json

__all__ = [
    "Laminate",
    "LaminatedPlate",
    "Ply",
    "laminate_abd",
    "ply_transverse_shear",
    "solve_laminated_plate",
]

PLY_COUNT_CAP = 64

# Scatter map from the per-node interleaved layout [u, v, w, beta_x, beta_y]
# to the coupled element's block layout [u, v] x 4 ++ [w, beta_x, beta_y] x 4.
INTERLEAVED_TO_BLOCK = np.array(
    [2 * n + k if k < 2 else 8 + 3 * n + (k - 2) for n in range(4) for k in range(5)])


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


@dataclass(frozen=True, slots=True)
class LaminatedPlate:
    """In-memory result of a laminated plate static analysis.

    ``element_section_strains`` holds ``(eps0, kappa)`` per element centre as
    separate labelled 3-vectors. ``element_membrane_forces`` (``N = A eps0 -
    C kappa``, N/m) and ``element_moments`` (the kappa-conjugate ``M = -C eps0
    + D kappa``, N*m/m) are separate labels and both carry the coupling
    contribution of an unsymmetric layup. ``element_shear_forces`` is
    ``shear_factor * A_s gamma`` at the element centre (N/m). Per-ply stresses
    are a constitutive recovery at the lower/upper ply surfaces
    (``sigma = Qbar_k (eps0 - z kappa)``), field axes first; the material-axis
    view carries each ply's own rotation. Interlaminar three-dimensional
    equilibrium is not claimed, and ``verification_status`` stays
    ``solved_unverified``.
    """

    mesh: FieldLayout
    displacement: np.ndarray
    reactions: np.ndarray
    element_centres: np.ndarray
    element_section_strains: tuple
    element_membrane_forces: np.ndarray
    element_moments: np.ndarray
    element_shear_forces: np.ndarray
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


def _normalized_hash(parameters, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.9 projection."""
    payload = {
        "problem_type": "laminated_plate",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "static"},
        "projection": "anf.laminated_plate.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _laminate_from(material_block):
    """Build the :class:`Laminate` of a validated material block."""
    plies = []
    for row in material_block["plies"]:
        inner = row["material"]
        material = PlaneStressMaterial(
            inner["young_modulus_1"], inner["young_modulus_2"],
            inner["poisson_ratio_12"], inner["shear_modulus_12"])
        plies.append(Ply(material, row["angle_deg"], row["thickness"],
                         shear13=row.get("transverse_shear_13"),
                         shear23=row.get("transverse_shear_23")))
    return Laminate(plies)


def solve_laminated_plate(model, *, sparse=None):
    """Solve a schema 1.9 laminated plate declaration.

    ``model`` is a validated declaration or a raw schema 1.9 document. Pass a
    :class:`anf.backends.scipy.SparseSolve` as ``sparse`` to use the sparse
    direct path; no iterative solver is used.
    """
    spec = validate_laminated_plate_model(model)
    return _solve_laminated(spec.model, spec.supports, spec.loads, sparse=sparse,
                            input_hash=canonical_laminated_plate_input_hash(spec))


def _solve_laminated(parameters, supports, loads, *, sparse=None, input_hash=None):
    """Solve normalized laminated inputs; the public entry validates first.

    Element-level fixtures that the schema 1.9 envelope rejects (a single
    element's zero-energy modes, the constant-curvature coupling patch whose
    boundary prescriptions necessarily overlap the bending support patterns)
    reach the solver through this entry with hand-built normalized inputs,
    exactly as the design record requires. A fixture passes
    ``supports["bending"] = None`` to skip the support pattern entirely so the
    prescribed block is the only source of fixed DOFs.
    """
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    width, height = lx / nx, ly / ny
    laminate = _laminate_from(parameters["material"])
    formulation = parameters.get("formulation", "q4_full")
    shear_factor = parameters.get("shear_factor", 5.0 / 6.0)
    layout = _layout(parameters)
    element, unit_load = coupled_field_element(
        width, height, *laminate.abd(), shear_factor, formulation)
    interleaved = element[np.ix_(INTERLEAVED_TO_BLOCK, INTERLEAVED_TO_BLOCK)]
    interleaved_load = np.zeros(20)
    interleaved_load[2::5] = unit_load[COUPLED_PLATE_ROWS[::3]]

    size = layout.dof_count
    assembly = (DenseAssembly(size) if sparse is None
                else sparse.assembly(size, layout.element_count * 20 ** 2))
    force = np.zeros(size)
    elements = layout.elements()
    for nodes in elements:
        dofs = np.array([DOFS_PER_NODE * node + k
                         for node in nodes for k in range(DOFS_PER_NODE)])
        assembly.add(dofs, interleaved)
        if loads["pressure"]:
            force[dofs[2::5]] += loads["pressure"] * interleaved_load[2::5]
    basis = np.asarray([layout.e1, layout.e2, layout.e3], dtype=float)
    for key, vector in loads["nodal"].items():
        node = int(key)
        force[DOFS_PER_NODE * node:DOFS_PER_NODE * node + 3] += basis @ np.asarray(
            vector, dtype=float)

    fixed_pairs = ({} if supports.get("bending") is None else
                   _flat_field_fixed(nx, ny, supports["bending"],
                                     supports["inplane_mount"]))
    values = {DOFS_PER_NODE * node + DOFS.index(name): 0.0
              for node, name in fixed_pairs}
    for key, row in supports["prescribed"].items():
        node = int(key)
        for name, value in row.items():
            dof = DOFS_PER_NODE * node + DOFS.index(name)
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
    rotational = np.isin(free % DOFS_PER_NODE, ROTATIONAL_DOFS)
    scaled = _scaled_residual(matrix, displacement[free], rhs, rotational, max(lx, ly))
    energy = float(displacement @ internal / 2.0)

    membrane_a, coupling_c, bending_d, shear_s = laminate.abd()
    curvature = plate_centre_curvature(width, height)
    transverse = plate_centre_shear(width, height, formulation)
    count = layout.element_count
    ply_count = len(laminate.plies)
    strains = np.zeros((count, 3))
    curvatures = np.zeros((count, 3))
    membrane_forces = np.zeros((count, 3))
    moments = np.zeros((count, 3))
    shear_forces = np.zeros((count, 2))
    ply_stresses = np.zeros((count, ply_count, 2, 3))
    ply_stress_rotations = [voigt_rotations(ply.angle)[1] for ply in laminate.plies]
    ply_stresses_material = np.zeros((count, ply_count, 2, 3))
    ply_transverse = np.zeros((count, ply_count, 2))
    for index, nodes in enumerate(elements):
        local_membrane = np.array([displacement[DOFS_PER_NODE * node + k]
                                   for node in nodes for k in (0, 1)])
        local_plate = np.array([displacement[DOFS_PER_NODE * node + k]
                                for node in nodes for k in (2, 3, 4)])
        strain0 = membrane_centre_strain(width, height, local_membrane)
        kappa = curvature @ local_plate
        strains[index] = strain0
        curvatures[index] = kappa
        membrane_forces[index] = membrane_a @ strain0 - coupling_c @ kappa
        moments[index] = -coupling_c @ strain0 + bending_d @ kappa
        gamma = transverse @ local_plate
        shear_forces[index] = shear_factor * shear_s @ gamma
        for ply_index, (ply, lower, upper) in enumerate(laminate.levels()):
            qbar = laminate.rotated(ply)
            for surface, z in enumerate((lower, upper)):
                stress = qbar @ (strain0 - z * kappa)
                ply_stresses[index, ply_index, surface] = stress
                ply_stresses_material[index, ply_index, surface] = (
                    ply_stress_rotations[ply_index] @ stress)
            ply_transverse[index, ply_index] = ply_transverse_shear(ply) @ gamma
    centres = layout.coordinates()[elements].mean(axis=1)

    return LaminatedPlate(
        mesh=layout,
        displacement=displacement,
        reactions=reactions,
        element_centres=centres,
        element_section_strains=(strains, curvatures),
        element_membrane_forces=membrane_forces,
        element_moments=moments,
        element_shear_forces=shear_forces,
        element_ply_stresses=ply_stresses,
        element_ply_stresses_material_axes=ply_stresses_material,
        element_ply_transverse_shear=ply_transverse,
        ply_angles_deg=tuple(ply.angle_deg for ply in laminate.plies),
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        dof_labels=layout.dof_labels(),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(parameters, supports, loads),
    )
