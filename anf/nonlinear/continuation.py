"""Arc-length path following for the corotational planar domain (schema 1.14).

The constraint is spherical (Crisfield, design decision D31-2):
``||S du||^2 + psi^2 dlam^2 = dl^2`` on the 018 residual metric ``S``
(rotations folded by the longest member length), with the load scale
``psi = ||S K0^-1 R||`` derived from the model's own initial linear
predictor -- no user knob.  The predictor is a **secant** along the previous
committed increment (D31-3): the first step uses the tangent direction
``(K^-1 R, 1)`` normalized in the constraint metric (the lambda component
carries no psi factor), and the secant keeps its direction through
load-factor turning points where the displacement increment degenerates.
The corrector solves Newton on the total-equilibrium residual plus the
constraint (D31-4): ``du(dlam) = du_p + dlam du_R`` plugged into the sphere
gives a quadratic in ``dlam``; the root is picked by the Crisfield cosine
rule, and a negative discriminant fails the step.

Step-size control (D31-5) only GROWS the arc length on fast steps (<= 4
iterations, x1.5, clamped); shrinking is triggered by actual step failures
(halving retry with rollback to the last committed equilibrium) -- a
slow-but-converging corrector at a small psi must not starve the step size
down to the floor.  The chassis inherits the 018/019 discipline verbatim
(D31-6): total-equilibrium residuals, the stall counter, the
declared-mechanism classification on the run's first tangent factorization
(the psi solve), and rollback; the residual normalization is the step-start
predictor imbalance (the 019 level-initial-imbalance generalization).  A
limit-point tangent singularity is a step event here, not a run event: the
attempt halves and retries, which is the entire point of arc length.

Arc length makes no lambda-target promise (D31-8): a run that exhausts its
step budget on a healthy path ends ``converged`` with
``stopped_by="step_budget"`` -- the 018 end-state rule is a load-control
domain boundary and does not carry over.  ``status="non_converged"`` is a
solver failure with the state rolled back to the last committed
equilibrium.  The result is an in-memory object only; it never claims
verification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
import math

import numpy as np

from ..model import (ModelValidationError, _SI, _choice, _count, _decode_json,
                     _fields, _number)
from ..structures import (DISPLACEMENTS, FORCES, StructureSolveError,
                          _components, _members, _mesh, _nodes)
from .beam import NonlinearBeamModel, _build_model, _node_index
from .newton import _RotationTracker, _solve_tangent, _versions

__all__ = ["ArcLengthOptions", "ContinuationModel", "ContinuationResult",
           "ContinuationStep", "canonical_continuation_input_hash",
           "follow_equilibrium_path", "validate_continuation_model"]

SCHEMA_VERSION = "1.14"
PROBLEM_TYPE = "nonlinear_structure"
_CONTINUATION_PROJECTION = "anf.continuation.v1"

DEFAULT_TARGET_LOAD_FACTOR = 1.0
DEFAULT_MAX_STEPS = 500
DEFAULT_RESIDUAL_TOLERANCE = 1.0e-8
DEFAULT_MAX_ITERATIONS = 30
DEFAULT_MAX_HALVINGS = 8

_GROW_ITERATIONS = 4
_GROWTH = 1.5
_STALL_LIMIT = 4
_IMPROVEMENT = 0.999

# Relative slack for the min <= arc <= max consistency check.
_SLACK = 1.0e-12


@dataclass(frozen=True, slots=True)
class ArcLengthOptions:
    """Control block of a schema 1.14 continuation declaration.

    ``arc_length`` is the initial constraint-metric step; ``min``/``max``
    clamp it (the default max equals the initial value, i.e. a fixed step).
    ``target_load_factor`` stops the trace when a committed step crosses it;
    ``max_steps`` bounds the trace.  The remaining fields are the 1.12
    chassis constants.
    """

    arc_length: float
    min_arc_length: float
    max_arc_length: float
    target_load_factor: float
    max_steps: int
    residual_tolerance: float
    max_iterations: int
    max_halvings: int


@dataclass(frozen=True, slots=True)
class ContinuationModel:
    """A validated schema 1.14 declaration over the 1.12 model domain."""

    model: NonlinearBeamModel
    options: ArcLengthOptions
    declaration: dict = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ContinuationStep:
    """One committed arc-length step."""

    load_factor: float
    arc_length: float
    load_increment: float
    iterations: int
    residual: float
    constraint_residual: float
    displacement: np.ndarray


@dataclass(frozen=True, slots=True)
class ContinuationResult:
    """Outcome of an arc-length equilibrium-path trace.

    ``status`` is ``converged`` or ``non_converged``; on failure the
    displacement is the rolled-back last committed equilibrium.  Arc length
    makes no target promise: a healthy trace that exhausts ``max_steps``
    ends ``converged`` with ``stopped_by="step_budget"``.
    ``constraint_residual`` per step is the spherical-constraint residual
    relative to ``dl^2``; ``warnings`` carries
    ``rotation_branch_ambiguous`` under the 018 one-turn branch limit.
    """

    model: ContinuationModel
    status: str
    stopped_by: str
    load_factors: tuple
    steps: tuple
    displacement: np.ndarray
    reactions: np.ndarray
    member_end_actions: np.ndarray
    strain_energy: float
    external_work: float
    relative_residual: float
    psi: float
    failure_reason: str | None
    warnings: tuple
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def _validate_control(control):
    control = _fields(control, "/analysis/control",
                      ("type", "arc_length"),
                      {"min_arc_length": None, "max_arc_length": None,
                       "target_load_factor": DEFAULT_TARGET_LOAD_FACTOR,
                       "max_steps": DEFAULT_MAX_STEPS,
                       "residual_tolerance": DEFAULT_RESIDUAL_TOLERANCE,
                       "max_iterations": DEFAULT_MAX_ITERATIONS,
                       "max_halvings": DEFAULT_MAX_HALVINGS})
    _choice(control["type"], "/analysis/control/type", ("arc_length",),
            "unsupported_control")
    arc = _number(control["arc_length"], "/analysis/control/arc_length")
    if not math.isfinite(arc) or arc <= 0.0:
        raise ModelValidationError("/analysis/control/arc_length",
                                   "out_of_range",
                                   "arc length must be finite and positive")
    min_arc = (arc if control["min_arc_length"] is None else
               _number(control["min_arc_length"],
                       "/analysis/control/min_arc_length"))
    max_arc = (arc if control["max_arc_length"] is None else
               _number(control["max_arc_length"],
                       "/analysis/control/max_arc_length"))
    for name, value in (("min_arc_length", min_arc),
                        ("max_arc_length", max_arc)):
        if not math.isfinite(value) or value <= 0.0:
            raise ModelValidationError(f"/analysis/control/{name}",
                                       "out_of_range",
                                       "arc-length bound must be positive")
    if min_arc > arc * (1.0 + _SLACK) or max_arc < arc * (1.0 - _SLACK):
        raise ModelValidationError("/analysis/control/arc_length",
                                   "out_of_range",
                                   "requires min_arc_length <= arc_length "
                                   "<= max_arc_length")
    target = _number(control["target_load_factor"],
                     "/analysis/control/target_load_factor")
    if not math.isfinite(target):
        raise ModelValidationError("/analysis/control/target_load_factor",
                                   "out_of_range",
                                   "target load factor must be finite")
    max_steps = _count(control["max_steps"], "/analysis/control/max_steps",
                       1, 100000)
    tolerance = _number(control["residual_tolerance"],
                        "/analysis/control/residual_tolerance")
    if not math.isfinite(tolerance) or not 0.0 < tolerance <= 1.0e-6:
        raise ModelValidationError("/analysis/control/residual_tolerance",
                                   "out_of_range",
                                   "residual tolerance must be in (0, 1e-6]")
    iterations = _count(control["max_iterations"],
                        "/analysis/control/max_iterations", 1, 200)
    halvings = _count(control["max_halvings"],
                      "/analysis/control/max_halvings", 0, 16)
    return ArcLengthOptions(arc_length=arc, min_arc_length=min_arc,
                            max_arc_length=max_arc,
                            target_load_factor=target,
                            max_steps=max_steps,
                            residual_tolerance=tolerance,
                            max_iterations=iterations,
                            max_halvings=halvings)


def validate_continuation_model(doc):
    """Validate a schema 1.14 continuation declaration."""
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
    analysis = _fields(doc["analysis"], "/analysis", ("control",))
    options = _validate_control(analysis["control"])

    # The model domain is the 1.12 domain verbatim: subdivision and end
    # connection rejects, zero restraints, at least one nodal load.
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
    # steps is a 1.12 load-control field; the continuation projection hashes
    # the control block instead, so the placeholder never reaches the user.
    built = _build_model(doc, nodes, members, frame_nodes, supports, nodal,
                         (1, options.residual_tolerance,
                          options.max_iterations, options.max_halvings))
    return ContinuationModel(model=built, options=options,
                             declaration=dict(doc))


def canonical_continuation_input_hash(model):
    """SHA-256 of the normalized inputs under the schema 1.14 projection.

    The control block stays in the projection: the step size and stopping
    rule are part of the physical trace, so two declarations differing only
    in them are different inputs (the 1.12 discipline).
    """
    inner = model.model
    payload = {
        "problem_type": PROBLEM_TYPE,
        "units": dict(_SI),
        "nodes": {name: list(inner.mesh.coordinates[index])
                  for index, key in enumerate(inner.mesh.node_order)
                  if key[0] == "input" and (name := key[1])},
        "members": {name: {field: member[field] for field in (
            "kind", "i", "j", "young_modulus", "area", "second_moment")
            if field in member}
            for name, member in sorted(inner.members.items())},
        "supports": {name: dict(sorted(row.items()))
                     for name, row in sorted(
                         model.declaration["model"]["supports"].items())},
        "loads": {name: dict(sorted(row.items()))
                  for name, row in sorted(
                      model.declaration["loads"]["nodal"].items())},
        "control": {"arc_length": model.options.arc_length,
                    "min_arc_length": model.options.min_arc_length,
                    "max_arc_length": model.options.max_arc_length,
                    "target_load_factor": model.options.target_load_factor,
                    "max_steps": model.options.max_steps,
                    "residual_tolerance": model.options.residual_tolerance,
                    "max_iterations": model.options.max_iterations,
                    "max_halvings": model.options.max_halvings},
        "projection": _CONTINUATION_PROJECTION,
    }
    from ..verification import _json
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def follow_equilibrium_path(model, options=None, *, sparse=None):
    """Trace the equilibrium path of a schema 1.14 continuation declaration.

    ``model`` is a validated :class:`ContinuationModel` or a raw schema 1.14
    document.  ``options`` optionally overrides control fields; pass a
    :class:`anf.backends.scipy.SparseSolve` as ``sparse`` for the sparse
    direct tangent path.
    """
    if not isinstance(model, ContinuationModel):
        model = validate_continuation_model(model)
    if options:
        model = _with_options(model, options)
    return _trace(model, sparse=sparse,
                  input_hash=canonical_continuation_input_hash(model))


def _with_options(model, options):
    fields = {"arc_length", "min_arc_length", "max_arc_length",
              "target_load_factor", "max_steps", "residual_tolerance",
              "max_iterations", "max_halvings"}
    unknown = set(options) - fields
    if unknown:
        raise ModelValidationError("/analysis/control", "unknown_field",
                                   f"unknown control fields: {sorted(unknown)}")
    control = {"type": "arc_length"}
    control.update({field: options.get(field, getattr(model.options, field))
                    for field in fields})
    return replace(model, options=_validate_control(control))


def _quadratic_roots(a, b, c):
    """Real roots of a x^2 + b x + c = 0, numerically stable; ``None`` when
    the discriminant is negative (the sphere misses the path)."""
    discriminant = b * b - 4.0 * a * c
    if not math.isfinite(discriminant) or discriminant < 0.0:
        return None
    root = math.sqrt(discriminant)
    q = -0.5 * (b + math.copysign(root, b if b != 0.0 else 1.0))
    if q != 0.0:
        return [q / a, c / q]
    return [0.0, -b / a]


class _Metric:
    """The 018 residual metric on free vectors: rotations fold by the
    longest member length.

    The rotational DOFs are read from the mesh node layout (the third DOF
    of every frame node).  A global-index congruence test would misclassify
    truss-only meshes, whose UX DOFs can land on indices congruent to 2
    modulo 3.
    """

    def __init__(self, model):
        inner = model.model
        rotational = {dofs[2] for dofs in inner.mesh.node_dofs
                      if len(dofs) == 3}
        positions = {int(d): i for i, d in enumerate(inner.free)}
        self.rotational = np.array(
            sorted(positions[d] for d in rotational if d in positions),
            dtype=int)
        self.length = inner.mesh.longest_member

    def scaled(self, vector):
        out = vector.copy()
        out[self.rotational] /= self.length
        return out

    def unscaled(self, vector):
        out = vector.copy()
        out[self.rotational] *= self.length
        return out


def _trace(model, *, sparse=None, input_hash=None):
    inner = model.model
    free = inner.free
    reference = inner.reference_load[free]
    metric = _Metric(model)
    tolerance = model.options.residual_tolerance
    max_iterations = model.options.max_iterations
    max_halvings = model.options.max_halvings
    tracker = _RotationTracker(inner)

    def tangent_solve(tangent, rhs):
        if sparse is None:
            return _solve_tangent(tangent, rhs, None)
        # The continuation tangent is legitimately indefinite through and
        # past limit points, so the sparse path skips the SPD structural
        # gate (the 019 plastic-tangent precedent: structural=False).
        from scipy.sparse import csr_matrix

        matrix = csr_matrix(tangent)
        matrix.eliminate_zeros()
        return sparse.solve(matrix, rhs, structural=False)

    # psi and the declared-mechanism classification: this is the run's
    # first tangent factorization.
    force0, tangent0 = inner.assemble(np.zeros(inner.mesh.dof_count))
    try:
        predictor0 = tangent_solve(tangent0, reference)
    except (np.linalg.LinAlgError, ArithmeticError, ValueError,
            StructureSolveError) as error:
        if isinstance(error, StructureSolveError) and error.code in (
                "non_finite_state", "unstable_or_ill_conditioned"):
            raise
        raise StructureSolveError(
            "singular_tangent_or_mechanism",
            f"initial tangent factorization failed: {error}") from error
    psi = float(np.linalg.norm(metric.scaled(predictor0)))

    committed_u = np.zeros(inner.mesh.dof_count)
    committed_lam = 0.0
    previous = None          # (scaled increment, dlam) of the last step
    path = []
    external_work = 0.0
    status = "converged"
    stopped_by = "step_budget"
    failure_reason = None
    dl = float(model.options.arc_length)

    for _step in range(model.options.max_steps):
        attempt = 0
        committed = None
        reason = None
        while attempt <= max_halvings:
            if dl < model.options.min_arc_length * (1.0 - _SLACK):
                reason = "arc_floor_exhausted"
                break
            # predictor: secant along the previous committed increment;
            # first step: the tangent direction (K^-1 R, 1)
            if previous is not None:
                inc_prev, dlam_prev = previous
                length = math.hypot(float(np.linalg.norm(inc_prev)),
                                    psi * dlam_prev)
                if length == 0.0:
                    attempt += 1
                    dl /= 2.0
                    continue
                du_pred = metric.unscaled(dl / length * inc_prev)
                d_lam_pred = dl / length * dlam_prev
            else:
                try:
                    du_pred_free = tangent_solve(tangent0, reference)
                except (np.linalg.LinAlgError, ArithmeticError, ValueError,
                        StructureSolveError):
                    attempt += 1
                    dl /= 2.0
                    continue
                scaled_basis = metric.scaled(du_pred_free)
                norm = math.hypot(float(np.linalg.norm(scaled_basis)), psi)
                if norm == 0.0:
                    attempt += 1
                    dl /= 2.0
                    continue
                d_lam_pred = dl / norm
                du_pred = metric.unscaled(dl * scaled_basis / norm)
            u = committed_u.copy()
            u[free] += du_pred
            lam = committed_lam + d_lam_pred
            increment = metric.scaled(du_pred)
            step_lam_increment = d_lam_pred
            force, _ = inner.assemble(u)
            denominator = float(np.linalg.norm(
                metric.scaled((force - lam * inner.reference_load)[free])))
            if denominator == 0.0:
                committed = {"lam": float(lam), "u": u, "iterations": 0,
                             "residual": 0.0, "dl": float(dl),
                             "increment": increment,
                             "dlam": float(step_lam_increment)}
                break
            iterations = 0
            stall = 0
            previous_relative = math.inf
            failed = None
            while iterations < max_iterations:
                force, tangent = inner.assemble(u)
                relative = float(np.linalg.norm(metric.scaled(
                    (force - lam * inner.reference_load)[free])) / denominator)
                if relative <= tolerance:
                    break
                if relative < _IMPROVEMENT * previous_relative:
                    stall = 0
                else:
                    stall += 1
                    if stall >= _STALL_LIMIT:
                        failed = "stalled"
                        break
                previous_relative = relative
                if not np.isfinite(force).all():
                    failed = "non_finite_state"
                    break
                try:
                    particular = tangent_solve(
                        tangent,
                        lam * reference - force[free])
                    homogeneous = tangent_solve(tangent, reference)
                except (np.linalg.LinAlgError, ArithmeticError, ValueError,
                        StructureSolveError):
                    # A limit-point singularity is a step event: halve.
                    failed = "singular_tangent"
                    break
                if not (np.isfinite(particular).all()
                        and np.isfinite(homogeneous).all()):
                    failed = "non_finite_step"
                    break
                v = increment + metric.scaled(particular)
                g = metric.scaled(homogeneous)
                a = float(g @ g) + psi * psi
                b = 2.0 * (float(v @ g) + psi * psi * step_lam_increment)
                c = (float(v @ v) + psi * psi * step_lam_increment ** 2
                     - dl * dl)
                roots = _quadratic_roots(a, b, c)
                if roots is None:
                    failed = "no_real_root"
                    break
                best = None
                best_cosine = -math.inf
                increment_norm = float(np.linalg.norm(increment))
                for root in roots:
                    candidate = v + root * g
                    cosine = float(candidate @ increment) / (
                        float(np.linalg.norm(candidate)) * increment_norm
                        if increment_norm > 0.0 else 1.0)
                    if cosine > best_cosine:
                        best_cosine = cosine
                        best = (root, candidate)
                root, candidate = best
                u = u.copy()
                u[free] += particular + root * homogeneous
                lam += root
                increment = candidate
                step_lam_increment += root
                iterations += 1
            if failed is None:
                force, _ = inner.assemble(u)
                relative = float(np.linalg.norm(metric.scaled(
                    (force - lam * inner.reference_load)[free])) / denominator)
                if relative <= tolerance:
                    committed = {"lam": float(lam), "u": u,
                                 "iterations": iterations,
                                 "residual": relative, "dl": float(dl),
                                 "increment": increment,
                                 "dlam": float(step_lam_increment)}
            if committed is not None:
                break
            reason = failed
            attempt += 1
            dl /= 2.0
        if committed is None:
            status = "non_converged"
            stopped_by = "failure"
            failure_reason = reason or "halving_exhausted"
            break
        # accept the committed step
        new_lam = committed["lam"]
        external_work += 0.5 * (committed_lam + new_lam) * float(
            inner.reference_load @ (committed["u"] - committed_u))
        crossed = ((committed_lam - model.options.target_load_factor)
                   * (new_lam - model.options.target_load_factor) <= 0.0
                   and new_lam != committed_lam)
        committed_u = committed["u"]
        committed_lam = new_lam
        inc = committed["increment"]
        constraint = abs(float(inc @ inc) + psi * psi * committed["dlam"] ** 2
                         - committed["dl"] ** 2) / committed["dl"] ** 2
        path.append(ContinuationStep(
            load_factor=committed["lam"],
            arc_length=committed["dl"],
            load_increment=committed["dlam"],
            iterations=committed["iterations"],
            residual=committed["residual"],
            constraint_residual=constraint,
            displacement=committed_u.copy()))
        tracker.update(committed_u)
        previous = (inc, committed["dlam"])
        if committed["iterations"] <= _GROW_ITERATIONS:
            dl = min(dl * _GROWTH, float(model.options.max_arc_length))
        if crossed:
            stopped_by = "load_factor"
            break
    return _finish(model, path, status, stopped_by, committed_u,
                   committed_lam, external_work, psi, failure_reason,
                   tracker, input_hash)


def _finish(model, path, status, stopped_by, committed_u, committed_lam,
            external_work, psi, failure_reason, tracker, input_hash):
    inner = model.model
    force = inner.assemble(committed_u)[0]
    imbalance = force - committed_lam * inner.reference_load
    reactions = np.zeros(inner.mesh.dof_count)
    reactions[inner.fixed] = imbalance[inner.fixed]
    actions = np.zeros((len(inner.elements), 3))
    for index, (element, dofs) in enumerate(
            zip(inner.elements, inner.member_dofs)):
        state = element.local_state(committed_u[np.asarray(dofs)])
        actions[index, 0] = state[2]
        if element.width == 6:
            actions[index, 1] = state[3]
            actions[index, 2] = state[4]
    reference = inner.reference_load[inner.free]
    residual_free = imbalance[inner.free]
    scale = float(np.linalg.norm(_Metric(model).scaled(reference)))
    residual = (float(np.linalg.norm(residual_free)) if scale == 0.0 else
                float(np.linalg.norm(_Metric(model).scaled(residual_free))
                      / scale))
    warnings = (("rotation_branch_ambiguous",)
                if tracker.wrapped.any() else ())
    return ContinuationResult(
        model=model,
        status=status,
        stopped_by=stopped_by,
        load_factors=tuple(step.load_factor for step in path),
        steps=tuple(path),
        displacement=committed_u,
        reactions=reactions,
        member_end_actions=actions,
        strain_energy=inner.strain_energy(committed_u),
        external_work=external_work,
        relative_residual=residual,
        psi=psi,
        failure_reason=failure_reason,
        warnings=warnings,
        versions=_versions(),
        input_hash=input_hash or "",
    )
