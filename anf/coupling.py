"""Coupled stiffened plates: eccentric beam ribs condensed into a plate field.

A stiffened plate is the schema 1.8 flat composite field of one rectangle plus
1..16 stiffener lines of a single direction. Each rib is a frame3d beam line
whose nodes coincide with plate mesh nodes at height ``z = e`` along the
field normal; the interface is the exact
:class:`~anf.constraints.RigidOffset` tie. All beam DOFs are slaves: the
coupled system is assembled by exact elimination,
``K_cond = K_plate + T^T K_beam T``, never by penalty factors and never by a
Lagrange saddle point (the multiplier form doubles the system and carries a
zero diagonal block; it is kept only as a design-time cross-check test).

The plate side follows the released 1.8 field path exactly: a model with no
rib is bit-identical to :func:`anf.fields.solve_flat_field` at the same mesh,
supports and loads (the zero-rib degeneration anchor), and each rib adds one
master-basis block to that assembly. Schema 1.10 is an identity-field-basis
declaration: the tie, the member coordinates and the recovery all work in
the field axes and no orientation block exists.

The rib theory defaults to timoshenko: the independent (v, theta) pair
absorbs the plate line shear ``w,x - beta_x``, which is the only convergent
tie; an euler rib is accepted explicitly and records its deviation (its
internal ``theta = v'`` constraint manufactures curvature of order
gamma13/dx at fine meshes). The recovery is per rib
(:class:`InterfaceReport`): the beam displacement reconstructed exactly from
the masters, the end actions of every member and the tie force rows of the
assembled beam matrix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from ._linear import MAX_RELATIVE_RESIDUAL, relative_residual
from .assembly import DenseAssembly
from .constraints import BEAM_DOFS_PER_NODE, RigidOffset
from .elements.frame3d import Frame3D
from .fields import (
    DOFS,
    DOFS_PER_NODE,
    MEMBRANE_DOFS,
    PLATE_DOFS,
    ROTATIONAL_DOFS,
    FieldLayout,
    _blocks,
    _material,
    _scaled_residual,
    _stability_checked_solve,
    _versions,
)
from .model import (
    ModelValidationError,
    _flat_field_fixed,
    canonical_stiffened_plate_input_hash,
    validate_stiffened_plate_model,
)
from .sections import Section
from .structures import StructureSolveError
from .verification import _json

__all__ = ["InterfaceReport", "StiffenedPlate", "assemble_coupled_structure"]

DEFAULT_SHEAR_CORRECTION = 5.0 / 6.0


@dataclass(frozen=True, slots=True)
class _RibGeometry:
    """One stiffener line: declaration, tie, members and assembled matrix."""

    rib: Mapping
    offset: RigidOffset
    members: tuple
    beam_global: np.ndarray


@dataclass(frozen=True, slots=True)
class InterfaceReport:
    """Interface recovery of one stiffener line.

    ``beam_displacement`` is the beam-node displacement ``(nb, 6)`` in field
    axes, reconstructed exactly from the plate masters by the tie.
    ``end_actions`` holds the two six-component end actions of every member
    ``(member_count, 2, 6)`` and ``tie_force`` ``(nb, 6)`` the assembled
    beam-matrix rows at the beam nodes: the force the plate transfers into
    the line through the tie. The drilling component (index 5) is the
    stitched slope of the eccentric line, not an independent DOF.
    """

    axis: str
    line: int
    eccentricity: float
    member_count: int
    beam_displacement: np.ndarray
    end_actions: np.ndarray
    tie_force: np.ndarray


@dataclass(frozen=True, slots=True)
class StiffenedPlate:
    """In-memory result of the stiffened plate static analysis.

    The plate side follows the schema 1.8 field semantics: ``displacement``
    carries the fixed and prescribed values backfilled, ``reactions`` the
    fixed rows of ``K u - f`` with zero free rows. The assembled coupled
    matrix, the applied force vector and the free/fixed partition ride
    along for interface inspection. ``recovery`` holds one
    :class:`InterfaceReport` per rib. ``verification_status`` stays
    ``solved_unverified``: the residual gates are numerical checks, not a
    verification against an independent reference.
    """

    mesh: FieldLayout
    displacement: np.ndarray
    reactions: np.ndarray
    recovery: tuple
    strain_energy: float
    relative_residual: float
    backward_error: float
    scaled_residual: float
    size: int
    elements: np.ndarray
    matrix: np.ndarray
    force: np.ndarray
    free: np.ndarray
    fixed: np.ndarray
    prescribed: np.ndarray
    dof_labels: tuple
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def _normalized_hash(parameters, supports, loads):
    """SHA-256 of normalized inputs under the schema 1.10 projection."""
    payload = {
        "problem_type": "stiffened_plate",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": _plain(parameters),
        "supports": _plain(supports),
        "loads": _plain(loads),
        "analysis": {"type": "static"},
        "projection": "anf.stiffened_plate.v1",
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _rib_members(parameters, rib):
    """Frame3D members of one rib line in field axes (nodes at height e)."""
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    line, e = rib["line"], rib["eccentricity"]
    shear = (DEFAULT_SHEAR_CORRECTION if rib["shear_correction"] is None
             else rib["shear_correction"])
    section = Section(rib["section"]["area"], rib["section"]["iy"],
                      rib["section"]["iz"], rib["section"]["j"],
                      rib["section"]["ip"])
    members = []
    for index in range(nx if rib["axis"] == "x" else ny):
        if rib["axis"] == "x":
            start = (index * (lx / nx), line * (ly / ny), e)
            end = ((index + 1) * (lx / nx), line * (ly / ny), e)
        else:
            start = (line * (lx / nx), index * (ly / ny), e)
            end = (line * (lx / nx), (index + 1) * (ly / ny), e)
        member, _ = Frame3D.from_nodes(
            start, end, young_modulus=rib["young_modulus"],
            poisson_ratio=rib["poisson_ratio"], section=section,
            reference=(0.0, 0.0, 1.0), theory=rib["theory"],
            shear_correction=shear)
        members.append(member)
    return tuple(members)


def _member_dofs(index):
    """Field-axis DOF rows of member ``index``'s two end nodes."""
    return np.array([dof for node in (index, index + 1)
                     for dof in range(BEAM_DOFS_PER_NODE * node,
                                      BEAM_DOFS_PER_NODE * node + 6)])


def _beam_global(members, beam_node_count):
    """Beam stiffness in field axes (``6*nb`` square) from the member blocks."""
    size = BEAM_DOFS_PER_NODE * beam_node_count
    matrix = np.zeros((size, size))
    for index, member in enumerate(members):
        dofs = _member_dofs(index)
        matrix[np.ix_(dofs, dofs)] += member.stiffness()
    return matrix


def _rib_geometry(parameters, rib):
    """Tie, members and assembled beam matrix of one stiffener line."""
    offset = RigidOffset(parameters["nx"], parameters["ny"], parameters["lx"],
                         parameters["ly"], rib["axis"], rib["line"],
                         rib["eccentricity"])
    members = _rib_members(parameters, rib)
    return _RibGeometry(rib=rib, offset=offset, members=members,
                        beam_global=_beam_global(members, offset.beam_node_count))


def _recover_rib(geometry, displacement):
    """Exact interface recovery of one rib from the solved field."""
    nb = geometry.offset.beam_node_count
    beam_u = geometry.offset.constraint.apply(displacement).reshape(nb, BEAM_DOFS_PER_NODE)
    end_actions = np.zeros((len(geometry.members), 2, BEAM_DOFS_PER_NODE))
    for index, member in enumerate(geometry.members):
        end_actions[index] = (member.stiffness()
                              @ beam_u.reshape(-1)[_member_dofs(index)]
        ).reshape(2, BEAM_DOFS_PER_NODE)
    tie_force = (geometry.beam_global @ beam_u.reshape(-1)).reshape(nb, BEAM_DOFS_PER_NODE)
    return InterfaceReport(axis=geometry.offset.axis, line=geometry.offset.line,
                           eccentricity=geometry.offset.eccentricity,
                           member_count=len(geometry.members),
                           beam_displacement=beam_u, end_actions=end_actions,
                           tie_force=tie_force)


def _stiffened_layout(parameters):
    """Field layout of a stiffened plate: the identity field basis (1.10)."""
    return FieldLayout(lx=parameters["lx"], ly=parameters["ly"],
                       nx=parameters["nx"], ny=parameters["ny"],
                       thickness=parameters["thickness"],
                       origin=(0.0, 0.0, 0.0), e1=(1.0, 0.0, 0.0),
                       e2=(0.0, 1.0, 0.0), e3=(0.0, 0.0, 1.0))


def _solve_stiffened(parameters, supports, loads, *, input_hash=None):
    """Solve normalized stiffened inputs; the public entry validates first.

    Degeneration and cross-check fixtures (the zero-rib model, the rigid-mode
    count, the Lagrange saddle comparison) reach the solver through this entry
    with hand-built normalized inputs, exactly as the design record requires;
    the schema 1.10 envelope itself always carries at least one stiffener.
    """
    nx, ny = parameters["nx"], parameters["ny"]
    lx, ly = parameters["lx"], parameters["ly"]
    material = _material(parameters["material"])
    layout = _stiffened_layout(parameters)
    width, height, _, _, membrane, plate, unit_load = _blocks(parameters, material)
    size = layout.dof_count
    assembly = DenseAssembly(size)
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

    ribs = tuple(_rib_geometry(parameters, rib) for rib in parameters["stiffeners"])
    for rib in ribs:
        assembly.add(rib.offset.constraint.master_indices(),
                     rib.offset.constraint.condense(rib.beam_global))

    values = {DOFS_PER_NODE * node + DOFS.index(name): 0.0
              for node, name in _flat_field_fixed(nx, ny, supports["bending"],
                                                  supports["inplane_mount"])}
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

    stiffness = assembly.finish()
    matrix = stiffness[np.ix_(free, free)]
    coupling = stiffness[np.ix_(free, fixed)]
    rhs = force[free] - coupling @ prescribed[fixed]
    solution = _stability_checked_solve(matrix, rhs)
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
    frobenius = float(np.linalg.norm(matrix, "fro"))
    denominator = (frobenius * float(np.linalg.norm(displacement[free]))
                   + float(np.linalg.norm(rhs)))
    backward = float(np.linalg.norm(gap) / denominator) if denominator else 0.0
    rotational = np.isin(free % DOFS_PER_NODE, ROTATIONAL_DOFS)
    scaled = _scaled_residual(matrix, displacement[free], rhs, rotational, max(lx, ly))
    energy = float(displacement @ internal / 2.0)
    recovery = tuple(_recover_rib(rib, displacement) for rib in ribs)

    return StiffenedPlate(
        mesh=layout,
        displacement=displacement,
        reactions=reactions,
        recovery=recovery,
        strain_energy=energy,
        relative_residual=residual,
        backward_error=backward,
        scaled_residual=scaled,
        size=size,
        elements=elements,
        matrix=stiffness,
        force=force,
        free=free,
        fixed=fixed,
        prescribed=prescribed,
        dof_labels=layout.dof_labels(),
        versions=_versions(),
        input_hash=input_hash or _normalized_hash(parameters, supports, loads),
    )


def assemble_coupled_structure(model):
    """Solve a schema 1.10 stiffened plate declaration.

    ``model`` is a validated declaration or a raw schema 1.10 document. The
    entry validates first; the solve is the dense unscaled direct solve
    behind the scaled-eigenvalue stability gate, with every rib condensed
    exactly into the master basis.
    """
    spec = validate_stiffened_plate_model(model)
    return _solve_stiffened(spec.model, spec.supports, spec.loads,
                            input_hash=canonical_stiffened_plate_input_hash(spec))