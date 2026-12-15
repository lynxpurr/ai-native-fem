"""Arc-length continuation battery (schema 1.14, design record D31).

The frozen thresholds come from the design record section 8 (measured with
the design probe; the product must meet them without ever loosening them).
Parallel metrics (c2 vertex resolution, c6 interpolation, c9 trapezoid) are
recorded with calibration bounds but no hard gate, mirroring the 018 h8 /
019 s6 precedent.

Independent references (zero shared code with the solver):

* the von Mises closed form ``lambda P = -2 EA (Ln - L) c / (L Ln)`` with
  the analytic limit point ``Ln^3 = L b^2`` (both turning points of the
  branch are the two roots ``w = h +- c*``);
* an in-test displacement-control solver (constraint substitution: prescribe
  the apex descent, solve the remaining free DOFs, recover lambda from the
  prescribed row) -- a different control law on the same members;
* the 018 load-stepping chassis for the cross-chassis anchor.
"""

import math

import numpy as np
import pytest

from anf.model import ModelValidationError
from anf.nonlinear import (follow_equilibrium_path,
                            solve_load_steps,
                            validate_continuation_model)
from anf.nonlinear.continuation import _quadratic_roots
from anf.structures import StructureSolveError

SI = {"force": "N", "length": "m", "stress": "Pa"}

VM_B = VM_H = 1.0
VM_EA = 1.0e6
VM_P_REF = 1000.0


def declaration(nodes, members, supports, loads, **control):
    control = {"type": "arc_length", **control}
    return {"schema_version": "1.14", "problem_type": "nonlinear_structure",
            "units": dict(SI),
            "model": {"nodes": nodes, "members": members,
                      "supports": supports},
            "loads": {"nodal": loads},
            "analysis": {"control": control}}


def von_mises_doc(**control):
    return declaration(
        {"A": [-VM_B, 0.0], "B": [0.0, VM_H], "C": [VM_B, 0.0]},
        {"l": {"i": "A", "j": "B", "kind": "truss2d",
               "young_modulus": 1.0, "area": VM_EA},
         "r": {"i": "C", "j": "B", "kind": "truss2d",
               "young_modulus": 1.0, "area": VM_EA}},
        {"A": {"ux": 0.0, "uy": 0.0}, "C": {"ux": 0.0, "uy": 0.0}},
        {"B": {"fy": -VM_P_REF}}, **control)


def arch_doc(**control):
    rise, span, panels = 0.3, 4.0, 6
    nodes = {}
    for k in range(panels + 1):
        x = -span / 2.0 + span * k / panels
        nodes[f"n{k}"] = [x, rise * (1.0 - (x / (span / 2.0)) ** 2)]
    members = {f"m{k}": {"i": f"n{k}", "j": f"n{k + 1}", "kind": "frame2d",
                         "young_modulus": 1.0, "area": 2.0e7,
                         "second_moment": 4.0e4}
               for k in range(panels)}
    supports = {"n0": {"ux": 0.0, "uy": 0.0},
                f"n{panels}": {"ux": 0.0, "uy": 0.0}}
    return declaration(nodes, members, supports,
                       {f"n{panels // 2}": {"fy": -1.0e4}}, **control)


def vm_closed_form(w):
    """Downward apex load at descent w (paper form; see the design record)."""
    c = VM_H - w
    length = math.hypot(VM_B, VM_H)
    current = math.hypot(VM_B, c)
    tension = VM_EA * (current - length) / length
    return -2.0 * tension * c / current


def vm_turnings():
    """Both turning points: Ln^3 = L b^2 has the two roots w = h +- c*."""
    length = math.hypot(VM_B, VM_H)
    current = (length * VM_B * VM_B) ** (1.0 / 3.0)
    c = math.sqrt(current * current - VM_B * VM_B)
    return (VM_H - c, vm_closed_form(VM_H - c)), \
           (VM_H + c, vm_closed_form(VM_H + c))


def node_dofs(result, name):
    inner = result.model.model
    index = [k for k, key in enumerate(inner.mesh.node_order)
             if key == ("input", name)][0]
    return inner.mesh.node_dofs[index]


def descent(result, name):
    dofs = node_dofs(result, name)
    return np.array([-step.displacement[dofs[1]] for step in result.steps])


def first_hump(load_factors):
    """Index of the load maximum of the first hump (the branch rises again
    without bound in the deep-stretch tail)."""
    best = 0
    for i in range(1, len(load_factors)):
        if load_factors[i] > load_factors[best]:
            best = i
        elif load_factors[i] < 0.99 * load_factors[best]:
            break
    return best


# --------------------------------------------------------------------------
# c1: closed-form path residual at every committed point
# --------------------------------------------------------------------------

def test_c1_closed_form_path():
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=150,
                      target_load_factor=1.0e9))
    assert result.status == "converged"
    assert result.stopped_by == "step_budget"
    assert result.verification_status == "solved_unverified"
    dofs = node_dofs(result, "B")
    limit = vm_turnings()[0][1]
    worst = max(abs(step.load_factor * VM_P_REF
                    - vm_closed_form(-step.displacement[dofs[1]])) / limit
                for step in result.steps)
    assert worst <= 1.0e-10


def test_c1_target_crossing_stop():
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=500,
                      target_load_factor=100.0))
    assert result.status == "converged"
    assert result.stopped_by == "load_factor"
    assert result.load_factors[-1] >= 100.0
    dofs = node_dofs(result, "B")
    limit = vm_turnings()[0][1]
    final = result.steps[-1]
    gap = abs(final.load_factor * VM_P_REF
              - vm_closed_form(-final.displacement[dofs[1]])) / limit
    assert gap <= 1.0e-10


# --------------------------------------------------------------------------
# c2: analytic limit point vs the traced first-hump maximum
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dl, bound", [(0.02, 1.0e-3), (0.01, 5.0e-4),
                                       (0.005, 1.0e-4)])
def test_c2_limit_point(dl, bound):
    # vertex-resolution calibration bounds scaled by O(dl^2); the fine
    # bound is the frozen design threshold (a parallel metric, no gate)
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=dl, min_arc_length=dl / 1024.0,
                      max_arc_length=dl, max_steps=400,
                      target_load_factor=1.0e9))
    lambdas = result.load_factors
    traced = lambdas[first_hump(lambdas)]
    analytic = vm_turnings()[0][1] / VM_P_REF
    assert abs(traced - analytic) / analytic <= bound


# --------------------------------------------------------------------------
# c3: post-limit descent and direction monotonicity
# --------------------------------------------------------------------------

def test_c3_turning_structure():
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=150,
                      target_load_factor=1.0e9))
    lambdas = result.load_factors
    descents = descent(result, "B")
    peak = first_hump(lambdas)
    stop = peak + 1
    while stop < len(descents) and descents[stop] < 1.0:
        stop += 1
    post_lam = [lambdas[i + 1] - lambdas[i]
                for i in range(peak, min(stop, len(lambdas) - 1))]
    post_w = [descents[i + 1] - descents[i]
              for i in range(peak, min(stop, len(descents) - 1))]
    assert max(post_lam) < 0.0
    assert min(post_w) > 0.0
    dofs = node_dofs(result, "B")
    increments = [step.displacement[[dofs[0], dofs[1]]]
                  for step in result.steps[:stop]]
    cosines = [float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
               for a, b in zip(increments, increments[1:])]
    assert min(cosines) >= 0.99


# --------------------------------------------------------------------------
# c4: whole-model rigid rotation invariance (fixed arc length so the two
#     traces stay step-aligned)
# --------------------------------------------------------------------------

def rotate(doc, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    nodes = {name: [x * cosine - y * sine, x * sine + y * cosine]
             for name, (x, y) in doc["model"]["nodes"].items()}
    loads = {name: {"fy": row["fy"] * cosine}
             for name, row in doc["loads"]["nodal"].items()}
    loads = {name: {"fx": row.get("fx", 0.0) * cosine
                            - row.get("fy", 0.0) * sine,
                    "fy": row.get("fx", 0.0) * sine
                          + row.get("fy", 0.0) * cosine}
             for name, row in doc["loads"]["nodal"].items()}
    out = dict(doc)
    out["model"] = dict(doc["model"], nodes=nodes)
    out["loads"] = {"nodal": loads}
    return out


def test_c4_rigid_rotation_invariance():
    control = dict(arc_length=0.01, min_arc_length=1e-5, max_arc_length=0.01,
                   max_steps=300, target_load_factor=1.0e9)
    base = follow_equilibrium_path(von_mises_doc(**control))
    theta = 0.6435011087932844
    rotated = follow_equilibrium_path(rotate(von_mises_doc(**control), theta))
    assert len(base.steps) == len(rotated.steps) == 300
    lam_gap = max(abs(a.load_factor - b.load_factor)
                  for a, b in zip(base.steps, rotated.steps))
    assert lam_gap <= 1.0e-9
    cosine, sine = math.cos(theta), math.sin(theta)
    dofs = node_dofs(base, "B")
    rot_dofs = node_dofs(rotated, "B")
    gaps = []
    for a, b in zip(base.steps, rotated.steps):
        ux, uy = a.displacement[dofs[0]], a.displacement[dofs[1]]
        expected_x = ux * cosine - uy * sine
        expected_y = ux * sine + uy * cosine
        gaps.append(max(abs(b.displacement[rot_dofs[0]] - expected_x),
                        abs(b.displacement[rot_dofs[1]] - expected_y)))
    assert max(gaps) <= 1.0e-12


# --------------------------------------------------------------------------
# c5: moment-resisting shallow arch vs the in-test displacement-control
#     solver (independent control law)
# --------------------------------------------------------------------------

def displacement_control(doc, node_name, values, tolerance=1.0e-10,
                         max_iterations=40):
    """Prescribe one DOF ladder; solve the remaining free DOFs and recover
    lambda from the prescribed row (single loaded node assumed)."""
    model = validate_continuation_model(doc)
    inner = model.model
    index = [k for k, key in enumerate(inner.mesh.node_order)
             if key == ("input", node_name)][0]
    prescribed = inner.mesh.node_dofs[index][1]
    free = set(int(d) for d in inner.free)
    assert prescribed in free
    loaded = np.flatnonzero(inner.reference_load)
    assert loaded.size == 1 and int(loaded[0]) == prescribed
    rest = np.array([int(d) for d in inner.free if int(d) != prescribed])
    pos = {int(d): i for i, d in enumerate(inner.free)}
    rot = np.array([i for i, d in enumerate(rest) if d % 3 == 2])
    length = inner.mesh.longest_member
    load_value = inner.reference_load[prescribed]
    u = np.zeros(inner.mesh.dof_count)
    out = []
    for value in values:
        u[prescribed] = value
        denominator = None
        stall = 0
        previous = math.inf
        for _ in range(max_iterations):
            force, tangent = inner.assemble(u)
            residual = force[rest]
            norm = float(np.linalg.norm(
                residual / np.where(np.isin(np.arange(rest.size), rot),
                                    length, 1.0)))
            if denominator is None:
                denominator = norm if norm > 0.0 else 1.0
            relative = norm / denominator
            if relative <= tolerance:
                break
            if relative < 0.999 * previous:
                stall = 0
            else:
                stall += 1
                assert stall < 4, "displacement control stalled"
            previous = relative
            rows = [pos[int(d)] for d in rest]
            sub = tangent[np.ix_(rows, rows)]
            scales = 1.0 / np.sqrt(np.abs(np.diag(sub)))
            step = scales * np.linalg.solve(
                (scales[:, None] * sub) * scales, scales * (-residual))
            u[rest] += step
        lam = float(inner.assemble(u)[0][prescribed] / load_value)
        out.append((float(-value), lam))
    return out


def arc_arch():
    result = follow_equilibrium_path(
        arch_doc(arc_length=0.004, min_arc_length=1e-5, max_arc_length=0.012,
                 max_steps=900, target_load_factor=1.0e9))
    assert result.status == "converged"
    return result


def test_c5_displacement_control_cross_check():
    result = arc_arch()
    lambdas = result.load_factors
    peak = first_hump(lambdas)
    limit = lambdas[peak]
    w_peak = descent(result, "n3")[peak]
    ladder = [-round(0.002 * k, 12) for k in range(0, 221)]
    pairs = displacement_control(arch_doc(arc_length=0.004),
                                 "n3", ladder)
    # pre-peak common-w comparison along the monotone segment
    arc_w = descent(result, "n3")
    gaps = []
    for w_disp, lam_disp in pairs:
        if w_disp <= 0.0 or w_disp >= 0.9 * w_peak:
            continue
        for i in range(peak):
            lo, hi = arc_w[i], arc_w[i + 1]
            if lo <= w_disp <= hi and hi != lo:
                frac = (w_disp - lo) / (hi - lo)
                lam_arc = (lambdas[i] + frac
                           * (lambdas[i + 1] - lambdas[i]))
                gaps.append(abs(lam_arc - lam_disp))
                break
    assert pairs
    assert gaps
    assert max(gaps) / limit <= 3.0e-3


def test_c5b_two_turning_points():
    (w_max, load_max), (w_min, load_min) = vm_turnings()
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.01, min_arc_length=1e-5,
                      max_arc_length=0.01, max_steps=400,
                      target_load_factor=1.0e9))
    assert result.status == "converged"
    lambdas = result.load_factors
    peak = first_hump(lambdas)
    traced_max = lambdas[peak]
    traced_min = min(lambdas[peak:])
    assert abs(traced_max * VM_P_REF - load_max) / load_max <= 2.0e-3
    assert abs(traced_min * VM_P_REF - load_min) / abs(load_min) <= 5.0e-4
    dofs = node_dofs(result, "B")
    worst = max(abs(step.load_factor * VM_P_REF
                    - vm_closed_form(-step.displacement[dofs[1]])) / load_max
                for step in result.steps)
    assert worst <= 1.0e-9


# --------------------------------------------------------------------------
# c6: step independence (three fixed arc lengths, common-lambda samples)
# --------------------------------------------------------------------------

def prelimit_w(doc, dl):
    result = follow_equilibrium_path(
        dict(doc, analysis={"control": {
            "type": "arc_length", "arc_length": dl,
            "min_arc_length": dl / 1024.0, "max_arc_length": dl,
            "max_steps": 900, "target_load_factor": 1.0e9}}))
    return result.load_factors, descent(result, "n3")


def sample_at(lambdas, w_list, target):
    for i in range(len(lambdas) - 1):
        lo, hi = lambdas[i], lambdas[i + 1]
        if lo <= target <= hi and hi != lo:
            frac = (target - lo) / (hi - lo)
            return w_list[i] + frac * (w_list[i + 1] - w_list[i])
    return None


def test_c6_step_independence():
    doc = arch_doc()
    lam_c, w_c = prelimit_w(doc, 0.004)
    lam_m, w_m = prelimit_w(doc, 0.002)
    lam_f, w_f = prelimit_w(doc, 0.001)
    limit = lam_c[first_hump(lam_c)]
    targets = [limit * (0.2 + 0.6 * k / 7.0) for k in range(8)]
    gaps = []
    for target in targets:
        values = [sample_at(*pair, target)
                  for pair in ((lam_c, w_c), (lam_m, w_m), (lam_f, w_f))]
        if None not in values:
            gaps.append(max(abs(values[0] - values[1]),
                            abs(values[1] - values[2])))
    assert gaps
    assert max(gaps) <= 5.0e-6


# --------------------------------------------------------------------------
# c7: cross-chassis against the 018 load-stepping solver
# --------------------------------------------------------------------------

def test_c7_cross_chassis():
    result = arc_arch()
    lambdas = result.load_factors
    limit = lambdas[first_hump(lambdas)]
    # interpolate on a fixed fine trace (the adaptive run's step size
    # varies, which inflates the interpolation error)
    lambdas, arc_w = prelimit_w(arch_doc(), 0.002)
    gaps = []
    for target in (0.25 * limit, 0.5 * limit, 0.75 * limit):
        # the 018 chassis normalizes its ladder to lambda = 1, so the
        # target load factor enters through the reference load itself
        load_doc = {"schema_version": "1.12",
                    "problem_type": "nonlinear_structure",
                    "units": dict(SI),
                    "model": arch_doc()["model"],
                    "loads": {"nodal": {"n3": {"fy": -1.0e4 * target}}},
                    "analysis": {"steps": 8}}
        load_run = solve_load_steps(load_doc)
        assert load_run.status == "converged"
        inner = load_run.model
        index = [k for k, key in enumerate(inner.mesh.node_order)
                 if key == ("input", "n3")][0]
        apex = inner.mesh.node_dofs[index][1]
        w_arc = sample_at(lambdas, arc_w, target)
        assert w_arc is not None
        gaps.append(abs(w_arc - (-load_run.displacement[apex])))
    assert max(gaps) <= 2.0e-6


# --------------------------------------------------------------------------
# c8: spherical constraint residual at committed steps
# --------------------------------------------------------------------------

def test_c8_constraint_residual():
    results = [arc_arch()]
    results.append(follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=150,
                      target_load_factor=1.0e9)))
    for result in results:
        assert max(step.constraint_residual for step in result.steps) \
            <= 1.0e-12


# --------------------------------------------------------------------------
# c9: conservative energy closure along the path
# --------------------------------------------------------------------------

def energy_gap(result):
    return abs(result.strain_energy - result.external_work) / max(
        abs(result.strain_energy), abs(result.external_work), 1.0e-300)


def test_c9_energy_closure():
    medium = follow_equilibrium_path(
        arch_doc(arc_length=0.002, min_arc_length=1e-6, max_arc_length=0.002,
                 max_steps=700, target_load_factor=1.0e9))
    fine = follow_equilibrium_path(
        arch_doc(arc_length=0.001, min_arc_length=1e-6, max_arc_length=0.001,
                 max_steps=1400, target_load_factor=1.0e9))
    assert medium.status == fine.status == "converged"
    gap_medium = energy_gap(medium)
    gap_fine = energy_gap(fine)
    assert gap_medium <= 5.0e-6
    assert gap_medium / gap_fine >= 2.0     # O(dl^2)


# --------------------------------------------------------------------------
# c10: rollback and budget negatives
# --------------------------------------------------------------------------

def test_c10a_strict_tolerance_rollback():
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=500,
                      target_load_factor=1.0e9,
                      residual_tolerance=1.0e-13, max_iterations=3))
    assert result.status == "non_converged"
    assert result.stopped_by == "failure"
    assert result.failure_reason is not None
    assert result.steps            # some steps committed before failing
    assert result.relative_residual <= 1.0e-8
    last = result.steps[-1].displacement
    assert np.array_equal(result.displacement, last)


def test_c10b_duplicate_run_bitwise():
    options = dict(arc_length=0.02, min_arc_length=1e-4, max_arc_length=0.05,
                   max_steps=60, target_load_factor=1.0e9)
    first = follow_equilibrium_path(von_mises_doc(**options))
    second = follow_equilibrium_path(von_mises_doc(**options))
    assert first.load_factors == second.load_factors
    assert all(np.array_equal(a.displacement, b.displacement)
               for a, b in zip(first.steps, second.steps))


def test_c10c_floor_exhaustion():
    result = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=0.02,
                      max_arc_length=0.02, max_steps=50,
                      target_load_factor=1.0e9,
                      residual_tolerance=1.0e-13, max_iterations=3))
    assert result.status == "non_converged"
    assert result.failure_reason == "arc_floor_exhausted"


def test_c10d_quadratic_roots():
    assert _quadratic_roots(1.0, 0.0, 1.0) is None
    roots = _quadratic_roots(1.0, -3.0, 2.0)
    assert sorted(roots) == pytest.approx([1.0, 2.0])


def test_sparse_path_matches_dense():
    pytest.importorskip("scipy")
    from anf.backends.scipy import SparseSolve
    dense = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=60,
                      target_load_factor=1.0e9))
    sparse = follow_equilibrium_path(
        von_mises_doc(arc_length=0.02, min_arc_length=1e-4,
                      max_arc_length=0.05, max_steps=60,
                      target_load_factor=1.0e9), sparse=SparseSolve())
    assert dense.status == sparse.status == "converged"
    assert np.max(np.abs(dense.displacement - sparse.displacement)) <= 1.0e-9
    assert sparse.input_hash == dense.input_hash


# --------------------------------------------------------------------------
# Contracts: schema validation, options, hashing
# --------------------------------------------------------------------------

def test_rejects_schema_1_12():
    doc = von_mises_doc(arc_length=0.02)
    doc["schema_version"] = "1.12"
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(doc)
    assert error.value.code == "unsupported_schema"


def test_rejects_missing_control():
    doc = von_mises_doc(arc_length=0.02)
    doc["analysis"] = {"steps": 8}
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(doc)
    assert error.value.code == "unknown_field"


def test_rejects_wrong_control_type():
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(
            von_mises_doc(type="load_control", arc_length=0.02))
    assert error.value.code == "unsupported_control"


@pytest.mark.parametrize("overrides, code", [
    ({"arc_length": 0.0}, "out_of_range"),
    ({"arc_length": -0.02}, "out_of_range"),
    ({"arc_length": float("nan")}, "invalid_value"),
    ({"arc_length": 0.02, "min_arc_length": 0.0}, "out_of_range"),
    ({"arc_length": 0.02, "max_arc_length": -1.0}, "out_of_range"),
])
def test_rejects_nonpositive_control(overrides, code):
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(von_mises_doc(**overrides))
    assert error.value.code == code


def test_rejects_inconsistent_bounds():
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(
            von_mises_doc(arc_length=0.02, min_arc_length=0.05))
    assert error.value.code == "out_of_range"
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(
            von_mises_doc(arc_length=0.02, max_arc_length=0.01))
    assert error.value.code == "out_of_range"


def test_rejects_bad_tolerance_and_budgets():
    with pytest.raises(ModelValidationError):
        validate_continuation_model(
            von_mises_doc(arc_length=0.02, residual_tolerance=1.0e-3))
    with pytest.raises(ModelValidationError):
        validate_continuation_model(
            von_mises_doc(arc_length=0.02, max_iterations=0))
    with pytest.raises(ModelValidationError):
        validate_continuation_model(
            von_mises_doc(arc_length=0.02, max_steps=0))


def test_rejects_prescribed_supports_and_subdivisions():
    doc = von_mises_doc(arc_length=0.02)
    doc["model"]["supports"]["A"]["ux"] = 0.001
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(doc)
    assert error.value.code == "unsupported_support"
    doc = von_mises_doc(arc_length=0.02)
    doc["model"]["members"]["l"]["elements"] = 2
    with pytest.raises(ModelValidationError) as error:
        validate_continuation_model(doc)
    assert error.value.code == "unsupported_member"


def test_options_override_and_unknown_field():
    model = validate_continuation_model(
        von_mises_doc(arc_length=0.02, max_steps=500))
    with pytest.raises(ModelValidationError) as error:
        follow_equilibrium_path(model, {"bogus": 1.0})
    assert error.value.code == "unknown_field"
    result = follow_equilibrium_path(
        model, {"target_load_factor": 100.0})
    assert result.stopped_by == "load_factor"
    assert result.load_factors[-1] >= 100.0


def test_control_options_enter_the_hash():
    base = validate_continuation_model(
        von_mises_doc(arc_length=0.02, max_steps=500))
    other = validate_continuation_model(
        von_mises_doc(arc_length=0.01, max_steps=500))
    from anf.nonlinear import canonical_continuation_input_hash
    assert canonical_continuation_input_hash(base) \
        != canonical_continuation_input_hash(other)
    again = validate_continuation_model(
        von_mises_doc(arc_length=0.02, max_steps=500))
    assert canonical_continuation_input_hash(base) \
        == canonical_continuation_input_hash(again)


def test_mechanism_classification():
    doc = declaration(
        {"A": [0.0, 0.0], "B": [1.0, 0.0]},
        {"m": {"i": "A", "j": "B", "kind": "truss2d",
               "young_modulus": 1.0, "area": 1.0}},
        {"A": {"ux": 0.0}},          # B free in y: a mechanism
        {"B": {"fx": 1.0}}, arc_length=0.02)
    with pytest.raises(StructureSolveError) as error:
        follow_equilibrium_path(doc)
    assert error.value.code == "singular_tangent_or_mechanism"
