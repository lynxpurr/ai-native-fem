"""Robust Newton chassis for load-controlled geometric nonlinearity.

Acceptance rule (design decision D27-3): the full Newton step is the
default.  A residual-norm monotonicity requirement crawls on
membrane-dominated states -- the linear predictor of a bending solution
stretches the chord by O(v^2), and at a high axial ratio the axial force
residual spikes (a benign transient, observed ~1e4x) before the next
iteration removes the stretch exactly.  The safeguard is displacement-based:
halve the step when its norm exceeds four times the previous step norm or
the trial state is non-finite; a stall counter fails the attempt after four
consecutive non-improving iterations.  Crisfield's s(alpha) energy line
search was evaluated and rejected with the same probe evidence: on those
states it interpolates geometrically shrinking steps.

The residual is the total-equilibrium gap ``lambda R - f_int(u)`` (D27-4):
each level re-equilibrates the full reference load, never a load increment
alone.  Rotational components fold into force units with the longest member
length before norms, the tangent solve is symmetrically equilibrated by its
diagonal (the linear-structure discipline) and the convergence gate is the
relative 1e-8 tradition with an ``eps * cond`` floor model behind it
(D27-5).  A run whose final level commits short of the final request fails
clearly (D27-6): a subdivision that stalls just below a limit point is a
non-convergence, never a shrunken final load reported as success.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import math
import platform

import numpy as np

from ..structures import StructureSolveError
from .beam import (NonlinearBeamModel, canonical_nonlinear_input_hash,
                   validate_nonlinear_structure_model, wrap_angle)

__all__ = ["IterationHistory", "NonlinearResult", "solve_load_steps"]

_BLOWUP_FACTOR = 4.0
_STALL_LIMIT = 4
_LINE_SEARCH_CUTS = 10
_SPECTRAL_GATE = 64.0


@dataclass(frozen=True, slots=True)
class IterationHistory:
    """One committed load level and its Newton bookkeeping."""

    level: float
    iterations: int
    line_search_cuts: int
    residual: float


@dataclass(frozen=True, slots=True)
class NonlinearResult:
    """Outcome of a load-controlled nonlinear solve.

    ``status`` is ``converged`` or ``non_converged``; on failure the
    displacement is the rolled-back last true equilibrium, never a
    mid-iteration state.  ``member_end_actions`` carries one row
    ``(tension, moment_i, moment_j)`` per mesh segment in its corotated
    frame; the moments are zero for truss segments.  ``warnings`` carries
    ``rotation_branch_ambiguous`` when the unwrapped rotation tracker saw a
    chord leave the atan2 branch (the one-turn applicability limit).
    """

    model: NonlinearBeamModel
    status: str
    failed_level: float | None
    levels: tuple
    displacement: np.ndarray
    reactions: np.ndarray
    member_end_actions: np.ndarray
    strain_energy: float
    external_work: float
    relative_residual: float
    history: tuple
    warnings: tuple
    versions: dict
    input_hash: str


def solve_load_steps(model, options=None, *, sparse=None):
    """Solve a schema 1.12 nonlinear structure declaration.

    ``model`` is a validated :class:`NonlinearBeamModel` or a raw schema
    1.12 document.  ``options`` optionally overrides the analysis options
    (``steps``, ``residual_tolerance``, ``max_iterations``,
    ``max_halvings``).  Pass a :class:`anf.backends.scipy.SparseSolve` as
    ``sparse`` to use the sparse direct path with its structural gate.
    """
    if not isinstance(model, NonlinearBeamModel):
        model = validate_nonlinear_structure_model(model)
    if options:
        model = _with_options(model, options)
    return _solve(model, sparse=sparse,
                  input_hash=canonical_nonlinear_input_hash(model))


def _with_options(model, options):
    from .beam import _validate_analysis

    analysis = {"steps": options.get("steps", model.steps),
                "residual_tolerance": options.get(
                    "residual_tolerance", model.residual_tolerance),
                "max_iterations": options.get(
                    "max_iterations", model.max_iterations),
                "max_halvings": options.get(
                    "max_halvings", model.max_halvings)}
    steps, tolerance, iterations, halvings = _validate_analysis(analysis)
    return dataclasses.replace(model, steps=steps, residual_tolerance=tolerance,
                               max_iterations=iterations,
                               max_halvings=halvings)


class _RotationTracker:
    """Unwrapped chord rotations accumulated over committed states."""

    def __init__(self, model):
        self.model = model
        self.rotations = np.zeros(len(model.elements))
        self.wrapped = np.zeros(len(model.elements), dtype=bool)

    def update(self, displacement):
        for index, (element, dofs) in enumerate(
                zip(self.model.elements, self.model.member_dofs)):
            rotation = element.local_state(
                displacement[np.asarray(dofs)])[0]
            self.rotations[index] += wrap_angle(
                rotation - self.rotations[index])
            self.wrapped[index] |= abs(self.rotations[index]) >= math.pi


def _assemble(model, displacement):
    """Full internal force vector and the tangent on the free DOFs."""
    force = np.zeros(model.mesh.dof_count)
    tangent = np.zeros((model.free.size, model.free.size))
    for element, dofs in zip(model.elements, model.member_dofs):
        local = displacement[np.asarray(dofs)]
        force[np.asarray(dofs)] += element.internal_force(local)
        rows = model.free_index[np.asarray(dofs)]
        mask = rows >= 0
        tangent[np.ix_(rows[mask], rows[mask])] += element.tangent(local)[
            np.ix_(mask, mask)]
    return force, tangent


def _internal_force(model, displacement):
    force = np.zeros(model.mesh.dof_count)
    for element, dofs in zip(model.elements, model.member_dofs):
        force[np.asarray(dofs)] += element.internal_force(
            displacement[np.asarray(dofs)])
    return force


class _ForceUnits:
    """Moment-to-force folding for mixed residual norms (1.8 discipline)."""

    def __init__(self, reference, free, rotational, length):
        scaled = reference[free].copy()
        scaled[rotational] /= length
        self.scale = float(np.linalg.norm(scaled))
        self.rotational = rotational
        self.length = length

    def relative(self, residual):
        if not self.scale:
            return math.inf if np.any(residual) else 0.0
        scaled = residual.copy()
        scaled[self.rotational] /= self.length
        return float(np.linalg.norm(scaled) / self.scale)


def _solve(model, *, sparse=None, input_hash=None):
    reference = model.reference_load
    free = model.free
    force_units = _ForceUnits(reference, free, free % 3 == 2,
                              model.mesh.longest_member)
    tracker = _RotationTracker(model)

    committed = np.zeros(model.mesh.dof_count)
    history = []
    external_work = 0.0
    status = "converged"
    failed_level = None
    gate = _ClassificationGate()

    for target in model.levels:
        base = history[-1].level if history else 0.0
        attempt = target
        for _ in range(model.max_halvings + 1):
            report = _newton_attempt(model, force_units, committed, attempt,
                                     sparse, gate)
            if report["state"] is not None:
                state = report["state"]
                external_work += 0.5 * (base + attempt) * float(
                    reference @ (state - committed))
                committed = state
                tracker.update(committed)
                history.append(IterationHistory(
                    level=attempt, iterations=report["iterations"],
                    line_search_cuts=report["cuts"],
                    residual=report["residual"]))
                break
            attempt = base + (attempt - base) / 2.0
        else:
            status = "non_converged"
            failed_level = target
            break

    # End-state rule (D27-6): a final level that only commits at a reduced
    # attempt -- subdivision stalling just below a limit point -- is a clear
    # non-convergence, never a delivered result.
    if (status == "converged" and history
            and history[-1].level < model.levels[-1] - 1e-12):
        status = "non_converged"
        failed_level = model.levels[-1]

    applied = history[-1].level if history else 0.0
    force = _internal_force(model, committed)
    imbalance = force - applied * reference
    residual = force_units.relative(imbalance[free])
    reactions = np.zeros(model.mesh.dof_count)
    reactions[model.fixed] = imbalance[model.fixed]
    actions = np.zeros((len(model.elements), 3))
    for index, (element, dofs) in enumerate(
            zip(model.elements, model.member_dofs)):
        state = element.local_state(committed[np.asarray(dofs)])
        actions[index, 0] = state[2]
        if element.width == 6:
            actions[index, 1] = state[3]
            actions[index, 2] = state[4]
    warnings = (("rotation_branch_ambiguous",) if tracker.wrapped.any() else ())

    return NonlinearResult(
        model=model,
        status=status,
        failed_level=failed_level,
        levels=tuple(step.level for step in history),
        displacement=committed,
        reactions=reactions,
        member_end_actions=actions,
        strain_energy=model.strain_energy(committed),
        external_work=external_work,
        relative_residual=residual,
        history=tuple(history),
        warnings=warnings,
        versions=_versions(),
        input_hash=input_hash or "",
    )


class _ClassificationGate:
    """Lives until the first successful tangent solve of the run.

    A singularity at the initial state is a declared mechanism; once any
    attempt has solved the tangent, later singularities (limit points,
    folded trial states) stay on the non-convergence route.
    """

    def __init__(self):
        self.active = True


def _newton_attempt(model, force_units, start, target, sparse, gate):
    tolerance = model.residual_tolerance
    total_free = target * model.reference_load[model.free]
    u = start.copy()
    iterations = 0
    cuts = 0
    previous_step = None
    previous_rnorm = math.inf
    stall = 0
    for _ in range(model.max_iterations):
        force, tangent = _assemble(model, u)
        rnorm = force_units.relative(total_free - force[model.free])
        if rnorm <= tolerance:
            return _success(u, iterations, cuts, rnorm)
        if rnorm < 0.999 * previous_rnorm:
            stall = 0
        else:
            stall += 1
            if stall >= _STALL_LIMIT:
                return _failure(iterations, cuts, rnorm)
        previous_rnorm = rnorm
        try:
            step = _solve_tangent(tangent, total_free - force[model.free],
                                  sparse)
        except (np.linalg.LinAlgError, ArithmeticError,
                ValueError) as error:
            # Only before the run's first successful tangent solve are
            # singularities classified as declared mechanisms; path
            # singularities (limit points) stay on the non-convergence route.
            if gate.active:
                raise StructureSolveError(
                    "singular_tangent_or_mechanism",
                    f"tangent factorization failed: {error}") from error
            return _failure(iterations, cuts, rnorm)
        gate.active = False
        if not np.isfinite(step).all():
            return _failure(iterations, cuts, rnorm)
        step_norm = float(np.linalg.norm(step))
        alpha = 1.0
        for cut in range(_LINE_SEARCH_CUTS + 1):
            trial = u.copy()
            trial[model.free] += alpha * step
            blowup = _degenerate_or_non_finite(model, trial) or (
                previous_step is not None
                and step_norm * alpha > _BLOWUP_FACTOR * previous_step)
            if not blowup:
                break
            alpha *= 0.5
        else:
            return _failure(iterations, cuts, rnorm)
        u = trial
        previous_step = step_norm * alpha
        cuts += cut
        iterations += 1
    force, _ = _assemble(model, u)
    rnorm = force_units.relative(total_free - force[model.free])
    if rnorm <= tolerance:
        return _success(u, iterations, cuts, rnorm)
    return _failure(iterations, cuts, rnorm)


def _degenerate_or_non_finite(model, trial):
    try:
        force = _internal_force(model, trial)
    except StructureSolveError as error:
        if error.code == "degenerate_member":
            return True
        raise
    return not np.isfinite(force).all()


def _success(state, iterations, cuts, rnorm):
    return {"state": state, "iterations": iterations, "cuts": cuts,
            "residual": rnorm}


def _failure(iterations, cuts, rnorm):
    return {"state": None, "iterations": iterations, "cuts": cuts,
            "residual": rnorm}


def _solve_tangent(tangent, residual, sparse):
    """Sign-preserving diagonal equilibration before the direct solve.

    The tangent is the Hessian of a non-convex state function and is
    legitimately indefinite past limit points, so equilibration scales by
    the square root of the absolute diagonal.  A zero diagonal entry (a
    free DOF carrying no stiffness at all) fails the attempt; the caller
    classifies it as a declared mechanism on the run's first attempt.
    """
    if sparse is not None:
        # The backend is only constructed where scipy exists, so the
        # import stays inside the sparse branch and the base package run
        # never needs it.
        from scipy.sparse import csr_matrix

        matrix = csr_matrix(tangent)
        matrix.eliminate_zeros()
        return sparse.solve(matrix, residual, structural=True)
    diagonal = np.diag(tangent)
    if not np.isfinite(diagonal).all() or np.any(diagonal == 0.0):
        raise np.linalg.LinAlgError("zero or non-finite tangent diagonal")
    scales = 1.0 / np.sqrt(np.abs(diagonal))
    scaled = (scales[:, None] * tangent) * scales
    try:
        return scales * np.linalg.solve(scaled, scales * residual)
    except np.linalg.LinAlgError:
        _stability_diagnostic(scaled)
        raise


def _stability_diagnostic(scaled):
    eigenvalues = np.linalg.eigvalsh(scaled)
    if not np.isfinite(eigenvalues).all():
        raise StructureSolveError("non_finite_state",
                                  "non-finite tangent spectrum")
    limit = _SPECTRAL_GATE * np.finfo(float).eps * len(scaled) * eigenvalues[-1]
    if eigenvalues[0] <= limit:
        raise StructureSolveError(
            "unstable_or_ill_conditioned",
            f"smallest scaled tangent eigenvalue {eigenvalues[0]:.6g} is at "
            f"or below {limit:.6g}")


def _versions():
    try:
        package = version("ai-native-fem")
    except PackageNotFoundError:
        package = "dev"
    return {"python": platform.python_version(), "numpy": np.__version__,
            "package": package}
