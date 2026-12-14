"""Nonlinear 2D frame: length-corrected corotational members under load control.

The kinematics are corotational (design decision D27-1): each member carries
a corotated frame aligned with its current chord, and the deformation
measures are the objective chord stretch and the relative end rotations.
The local member matrix has the same form as the linear Euler-Bernoulli
member.  The axial measure is length-corrected (D27-2): the material stretch
adds the curvature bulge of the member's own Hermite interpolation, so a
bent member is not spuriously compressed at realistic axial ratios -- the
plain chord stretch membrane-locks (observed failure at 13% of the reference
load at EA/EI = 1e8), while the corrected member reproduces the circular-arc
anchor at fourth order.

The chord stretch is evaluated as ``(Ln^2 - L^2) / (Ln + L)`` accumulated
term by term in the initial chord basis: the naive ``hypot(Ln) - L`` route
has an absolute roundoff floor of order ``eps * L`` (axial force noise
``EA * eps``), which stalls tight relative residuals -- the same physics as
the linear beam gate.  Local end rotations are increments relative to the
initial chord angle, so a whole-model rigid rotation leaves them unchanged
and objectivity holds to machine precision.

Load control cannot pass a limit point: subdivision stalls just below it
and the run fails clearly with the state rolled back to the last true
equilibrium (D27-6).  A member whose chord rotates past pi is outside the
one-turn branch of ``atan2``; the solver tracks unwrapped chord rotations
along the iteration path and flags ``rotation_branch_ambiguous``.  The
result is an in-memory object only: no artifact, CLI or MCP surface is
wired for schema 1.12, and the result never claims verification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import math

import numpy as np

from .._linear import positive
from ..model import (ModelValidationError, _SI, _choice, _count, _decode_json,
                     _fields, _number)
from ..structures import (DISPLACEMENTS, FORCES, StructureMesh,
                          StructureSolveError, _components, _members, _mesh,
                          _nodes)

__all__ = ["NonlinearBeamModel", "validate_nonlinear_structure_model",
           "canonical_nonlinear_input_hash"]

SCHEMA_VERSION = "1.12"
PROBLEM_TYPE = "nonlinear_structure"
DEFAULT_STEPS = 16
DEFAULT_RESIDUAL_TOLERANCE = 1.0e-8
DEFAULT_MAX_ITERATIONS = 30
DEFAULT_MAX_HALVINGS = 8

# Hermite bulge coefficients: int_0^1 (dN/dxi)^2 dxi pieces of the cubic
# interpolation with end-rotation shape functions, halved for the arc-length
# increase (design record section 2.3).
_BULGE_DIAGONAL = 1.0 / 15.0
_BULGE_CROSS = -1.0 / 30.0


def wrap_angle(value):
    """Wrap to (-pi, pi]; the per-member chord rotation branch."""
    return (value + math.pi) % (2 * math.pi) - math.pi


def _chord_measures(length, initial_angle, uA, vA, uB, vB):
    """Chord rotation, current length and stretch of one member.

    ``Ln^2 - L^2 = 2 L dx + dx^2 + dy^2`` is accumulated term by term in the
    initial chord basis: no cancellation of near-equal lengths, so the
    stretch noise stays proportional to the deformation itself.
    """
    cosine, sine = math.cos(initial_angle), math.sin(initial_angle)
    relative_x, relative_y = uB - uA, vB - vA
    along = relative_x * cosine + relative_y * sine
    perp = -relative_x * sine + relative_y * cosine
    current = math.hypot(length + along, perp)
    if current <= 0.0:
        raise StructureSolveError(
            "degenerate_member", "member chord collapsed to zero length")
    stretch = ((2.0 * length * along + along * along + perp * perp)
               / (current + length))
    rotation = wrap_angle(math.atan2(perp, length + along) + initial_angle)
    return rotation, current, stretch


_NONLINEAR_PROJECTION = "anf.nonlinear_structure.v1"


class _CorotFrame2D:
    """Length-corrected corotational planar frame member.

    Local state: chord tension ``n = EA / L * (stretch + bulge)`` with the
    bulge folded into effective end moments by virtual work, so the standard
    corotational force transformation carries ``(n, mA, mB)`` and the
    consistent tangent stays the analytic chain rule of that map.  Member
    DOF order: [uA, vA, rzA, uB, vB, rzB].
    """

    width = 6

    def __init__(self, length, axial_rigidity, bending_rigidity, initial_angle):
        self.length = positive(length, "member length")
        self.axial_rigidity = positive(axial_rigidity, "axial rigidity")
        self.bending_rigidity = positive(bending_rigidity, "bending rigidity")
        self.initial_angle = float(initial_angle)

    def local_state(self, displacement):
        """(rotation, current, tension, mA, mB, pA, pB)."""
        uA, vA, rzA, uB, vB, rzB = displacement
        rotation, current, stretch = _chord_measures(
            self.length, self.initial_angle, uA, vA, uB, vB)
        betaA = wrap_angle(rzA - rotation + self.initial_angle)
        betaB = wrap_angle(rzB - rotation + self.initial_angle)
        h = self.length
        bulge = h * (_BULGE_DIAGONAL * (betaA * betaA + betaB * betaB)
                     + _BULGE_CROSS * betaA * betaB)
        tension = self.axial_rigidity / h * (stretch + bulge)
        pA = h * (2 * _BULGE_DIAGONAL * betaA + _BULGE_CROSS * betaB)
        pB = h * (2 * _BULGE_DIAGONAL * betaB + _BULGE_CROSS * betaA)
        bending = 2 * self.bending_rigidity / h
        moment_a = 2 * bending * betaA + bending * betaB + tension * pA
        moment_b = bending * betaA + 2 * bending * betaB + tension * pB
        return rotation, current, tension, moment_a, moment_b, pA, pB

    def internal_force(self, displacement):
        rotation, current, tension, moment_a, moment_b, _, _ = self.local_state(
            displacement)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        couple = (moment_a + moment_b) / current
        return np.array([
            -tension * cosine - couple * sine,
            -tension * sine + couple * cosine,
            moment_a,
            tension * cosine + couple * sine,
            tension * sine - couple * cosine,
            moment_b,
        ])

    def tangent(self, displacement):
        (rotation, current, tension, moment_a, moment_b, pA,
         pB) = self.local_state(displacement)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        # d rotation = [s, -c, 0, -s, c, 0] / Ln ; d stretch = [-c, -s, 0, c, s]
        d_rotation = np.array([sine, -cosine, 0.0, -sine, cosine, 0.0]) / current
        d_stretch = np.array([-cosine, -sine, 0.0, cosine, sine, 0.0])
        unit_a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        unit_b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        d_beta_a = -d_rotation + unit_a
        d_beta_b = -d_rotation + unit_b

        axial = self.axial_rigidity / self.length
        bending = 2 * self.bending_rigidity / self.length
        h = self.length
        d_tension = axial * (d_stretch + pA * d_beta_a + pB * d_beta_b)
        d_moment_a = ((2 * bending + tension * h * 2 * _BULGE_DIAGONAL) * d_beta_a
                      + (bending + tension * h * _BULGE_CROSS) * d_beta_b
                      + pA * d_tension)
        d_moment_b = ((bending + tension * h * _BULGE_CROSS) * d_beta_a
                      + (2 * bending + tension * h * 2 * _BULGE_DIAGONAL) * d_beta_b
                      + pB * d_tension)
        couple = (moment_a + moment_b) / current
        d_couple = ((d_moment_a + d_moment_b) / current
                    - (moment_a + moment_b) / current ** 2 * d_stretch)
        d_cosine = -sine * d_rotation
        d_sine = cosine * d_rotation
        d_tc = d_tension * cosine + tension * d_cosine
        d_ts = d_tension * sine + tension * d_sine
        d_cs = d_couple * sine + couple * d_sine
        d_cc = d_couple * cosine + couple * d_cosine
        tangent = np.zeros((6, 6))
        tangent[0] = -d_tc - d_cs
        tangent[1] = -d_ts + d_cc
        tangent[2] = d_moment_a
        tangent[3] = d_tc + d_cs
        tangent[4] = d_ts - d_cc
        tangent[5] = d_moment_b
        return tangent

    def strain_energy(self, displacement):
        uA, vA, rzA, uB, vB, rzB = displacement
        rotation, _, stretch = _chord_measures(
            self.length, self.initial_angle, uA, vA, uB, vB)
        betaA = wrap_angle(rzA - rotation + self.initial_angle)
        betaB = wrap_angle(rzB - rotation + self.initial_angle)
        bulge = self.length * (_BULGE_DIAGONAL * (betaA * betaA + betaB * betaB)
                               + _BULGE_CROSS * betaA * betaB)
        membrane = 0.5 * self.axial_rigidity / self.length * (stretch + bulge) ** 2
        bending = (2 * self.bending_rigidity / self.length
                   * (betaA * betaA + betaA * betaB + betaB * betaB))
        return membrane + bending


class _CorotTruss2D:
    """Corotational planar truss member: tension along the current chord.

    Member DOF order: [uA, vA, uB, vB].  Exact nodal equilibrium at any
    rotation; with a two-bar von Mises truss this reproduces the closed-form
    path to machine precision (no discretization error).
    """

    width = 4

    def __init__(self, length, axial_rigidity, initial_angle):
        self.length = positive(length, "member length")
        self.axial_rigidity = positive(axial_rigidity, "axial rigidity")
        self.initial_angle = float(initial_angle)

    def local_state(self, displacement):
        uA, vA, uB, vB = displacement
        rotation, current, stretch = _chord_measures(
            self.length, self.initial_angle, uA, vA, uB, vB)
        return rotation, current, self.axial_rigidity * stretch / self.length

    def internal_force(self, displacement):
        rotation, current, tension = self.local_state(displacement)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        return np.array([-tension * cosine, -tension * sine,
                         tension * cosine, tension * sine])

    def tangent(self, displacement):
        rotation, current, tension = self.local_state(displacement)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        d_rotation = np.array([sine, -cosine, -sine, cosine]) / current
        d_stretch = np.array([-cosine, -sine, cosine, sine])
        axial = self.axial_rigidity / self.length
        d_tc = axial * d_stretch * cosine + tension * (-sine * d_rotation)
        d_ts = axial * d_stretch * sine + tension * (cosine * d_rotation)
        tangent = np.zeros((4, 4))
        tangent[0] = -d_tc
        tangent[1] = -d_ts
        tangent[2] = d_tc
        tangent[3] = d_ts
        return tangent

    def strain_energy(self, displacement):
        _, _, tension = self.local_state(displacement)
        return 0.5 * tension ** 2 / (self.axial_rigidity / self.length)


@dataclass(frozen=True, slots=True)
class NonlinearBeamModel:
    """Validated schema 1.12 nonlinear structure declaration.

    ``member_dofs`` carries the global DOF indices of every mesh segment in
    the element's own layout (6 for frames, 4 for trusses); ``free_index``
    maps a global DOF to its position in the free set (-1 when restrained).
    """

    mesh: StructureMesh
    members: dict
    elements: tuple
    member_dofs: tuple
    reference_load: np.ndarray
    fixed: np.ndarray
    free: np.ndarray
    free_index: np.ndarray
    steps: int
    residual_tolerance: float
    max_iterations: int
    max_halvings: int
    declaration: dict = field(repr=False, compare=False)

    @property
    def levels(self):
        return np.linspace(0.0, 1.0, self.steps + 1)

    def assemble(self, displacement):
        """Full internal force vector and the tangent on the free DOFs."""
        force = np.zeros(self.mesh.dof_count)
        free_tangent = np.zeros((self.free.size, self.free.size))
        for element, dofs in zip(self.elements, self.member_dofs):
            local = displacement[np.asarray(dofs)]
            force[np.asarray(dofs)] += element.internal_force(local)
            rows = self.free_index[np.asarray(dofs)]
            if np.any(rows >= 0):
                member = element.tangent(local)
                mask = rows >= 0
                free_tangent[np.ix_(rows[mask], rows[mask])] += member[
                    np.ix_(mask, mask)]
        return force, free_tangent

    def strain_energy(self, displacement):
        total = 0.0
        for element, dofs in zip(self.elements, self.member_dofs):
            total += element.strain_energy(displacement[np.asarray(dofs)])
        return total


def _validate_analysis(analysis):
    analysis = _fields(analysis, "/analysis",
                       (), {"steps": DEFAULT_STEPS,
                            "residual_tolerance": DEFAULT_RESIDUAL_TOLERANCE,
                            "max_iterations": DEFAULT_MAX_ITERATIONS,
                            "max_halvings": DEFAULT_MAX_HALVINGS})
    steps = _count(analysis["steps"], "/analysis/steps", 1, 512)
    tolerance = _number(analysis["residual_tolerance"],
                        "/analysis/residual_tolerance")
    if not math.isfinite(tolerance) or not 0.0 < tolerance <= 1.0e-6:
        raise ModelValidationError("/analysis/residual_tolerance", "out_of_range",
                                   "residual tolerance must be in (0, 1e-6]")
    iterations = _count(analysis["max_iterations"], "/analysis/max_iterations",
                        1, 200)
    halvings = _count(analysis["max_halvings"], "/analysis/max_halvings",
                      0, 16)
    return steps, tolerance, iterations, halvings


def validate_nonlinear_structure_model(doc):
    """Validate a schema 1.12 nonlinear structure declaration."""
    if isinstance(doc, (str, bytes)):
        doc = _decode_json(doc)
    if not isinstance(doc, Mapping):
        raise ModelValidationError("/", "invalid_type", "expected an object")
    doc = _fields(doc, "", ("schema_version", "problem_type", "units",
                            "model", "loads", "analysis"))
    _choice(doc["schema_version"], "/schema_version", (SCHEMA_VERSION,),
            "unsupported_schema")
    _choice(doc["problem_type"], "/problem_type", (PROBLEM_TYPE,),
            "unsupported_problem")
    units = _fields(doc["units"], "/units", tuple(_SI))
    for name, expected in _SI.items():
        _choice(units[name], f"/units/{name}", (expected,), "unsupported_unit")
    options = _validate_analysis(doc["analysis"])

    parameters = _fields(doc["model"], "/model", ("nodes", "members", "supports"))
    for name, member in (parameters["members"].items()
                         if isinstance(parameters["members"], Mapping) else ()):
        if isinstance(member, Mapping) and (
                "end_connections" in member or "elements" in member):
            raise ModelValidationError(
                f"/model/members/{name}", "unsupported_member",
                "nonlinear members carry no subdivisions or end connections")
    nodes = _nodes(parameters["nodes"])
    members, frame_nodes = _members(parameters["members"], nodes)
    supports = _components(parameters["supports"], "/model/supports", nodes,
                           frame_nodes, DISPLACEMENTS, supports=True)
    for name, row in supports.items():
        for component, value in row.items():
            if value != 0.0:
                raise ModelValidationError(
                    f"/model/supports/{name}/{component}", "unsupported_support",
                    "nonlinear supports restrain to zero; prescribed "
                    "displacements are out of scope")
    loads = _fields(doc["loads"], "/loads", (), {"nodal": {}})
    nodal = _components(loads["nodal"], "/loads/nodal", nodes, frame_nodes,
                        FORCES)
    if not nodal:
        raise ModelValidationError("/loads/nodal", "invalid_value",
                                   "expected at least one nodal load")
    return _build_model(doc, nodes, members, frame_nodes, supports, nodal,
                        options)


def _build_model(doc, nodes, members, frame_nodes, supports, nodal, options):
    mesh = _mesh(nodes, members, frame_nodes)
    elements = []
    member_dofs = []
    for segment in mesh.segments:
        member = members[segment.member]
        _, cosine, sine = segment.geometry
        initial_angle = math.atan2(sine, cosine)
        axial = member["young_modulus"] * member["area"]
        left_dofs = mesh.node_dofs[segment.nodes[0]]
        right_dofs = mesh.node_dofs[segment.nodes[1]]
        if member["kind"] == "truss2d":
            elements.append(_CorotTruss2D(segment.geometry[0], axial,
                                          initial_angle))
            member_dofs.append((left_dofs[0], left_dofs[1],
                                right_dofs[0], right_dofs[1]))
        else:
            bending = member["young_modulus"] * member["second_moment"]
            elements.append(_CorotFrame2D(segment.geometry[0], axial, bending,
                                          initial_angle))
            member_dofs.append(tuple(left_dofs) + tuple(right_dofs))
    load = np.zeros(mesh.dof_count)
    for name, row in nodal.items():
        dofs = mesh.node_dofs[_node_index(mesh, name)]
        if "fx" in row:
            load[dofs[0]] += row["fx"]
        if "fy" in row:
            load[dofs[1]] += row["fy"]
        if "mz" in row:
            if len(dofs) != 3:
                raise ModelValidationError(f"/loads/nodal/{name}/mz",
                                            "inactive_dof",
                                            "node has no rotational DOF")
            load[dofs[2]] += row["mz"]
    fixed = np.zeros(mesh.dof_count, dtype=bool)
    for name, row in supports.items():
        dofs = mesh.node_dofs[_node_index(mesh, name)]
        for component in row:
            fixed[dofs[DISPLACEMENTS.index(component)]] = True
    if not np.any(load[~fixed]):
        raise ModelValidationError("/loads/nodal", "invalid_value",
                                   "loads must act on free DOFs")
    free = np.flatnonzero(~fixed)
    free_index = np.full(mesh.dof_count, -1, dtype=int)
    free_index[free] = np.arange(free.size)
    steps, tolerance, iterations, halvings = options
    return NonlinearBeamModel(
        mesh=mesh,
        members=members,
        elements=tuple(elements),
        member_dofs=tuple(member_dofs),
        reference_load=load,
        fixed=fixed,
        free=free,
        free_index=free_index,
        steps=steps,
        residual_tolerance=tolerance,
        max_iterations=iterations,
        max_halvings=halvings,
        declaration=dict(doc),
    )


def _node_index(mesh, name):
    for index, key in enumerate(mesh.node_order):
        if key == ("input", name):
            return index
    raise ModelValidationError(f"/model/nodes/{name}", "unknown_node",
                               "expected a declared node ID")


def canonical_nonlinear_input_hash(model):
    """SHA-256 of the normalized inputs under the schema 1.12 projection.

    Unlike the linear blocks the analysis options stay in the projection:
    the load levels and iteration budget are part of the physical solve,
    so two declarations differing only in them are different inputs.
    """
    payload = {
        "problem_type": PROBLEM_TYPE,
        "units": dict(_SI),
        "nodes": {name: list(model.mesh.coordinates[index])
                  for index, key in enumerate(model.mesh.node_order)
                  if key[0] == "input" and (name := key[1])},
        "members": {name: {field: member[field] for field in (
            "kind", "i", "j", "young_modulus", "area", "second_moment")
            if field in member}
            for name, member in sorted(model.members.items())},
        "supports": {name: dict(sorted(row.items()))
                     for name, row in sorted(
                         model.declaration["model"]["supports"].items())},
        "loads": {name: dict(sorted(row.items()))
                  for name, row in sorted(
                      model.declaration["loads"]["nodal"].items())},
        "analysis": {"steps": model.steps,
                     "residual_tolerance": model.residual_tolerance,
                     "max_iterations": model.max_iterations,
                     "max_halvings": model.max_halvings},
        "projection": _NONLINEAR_PROJECTION,
    }
    from ..verification import _json
    return sha256(_json(payload).encode("utf-8")).hexdigest()
