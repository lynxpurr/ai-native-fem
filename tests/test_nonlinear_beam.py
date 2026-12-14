"""Battery and contract tests for the nonlinear 2D frame module.

The anchors and thresholds are frozen by the ANF-018 design record (D27):
the reference values below reproduce the frozen vectors' shooting/arc/
closed-form entries, and the error budgets come from section 8 of the
record with their margins.  Values were frozen before the implementation
existed; no threshold here may be relaxed to make a failing case pass.
"""

import math

import numpy as np
import pytest

from anf.model import ModelValidationError
from anf.nonlinear import (IterationHistory, NonlinearBeamModel,
                           NonlinearResult, solve_load_steps,
                           validate_nonlinear_structure_model)
from anf.structures import StructureSolveError

SI = {"force": "N", "length": "m", "stress": "Pa"}


def declaration(nodes, members, supports, loads, **analysis):
    return {"schema_version": "1.12", "problem_type": "nonlinear_structure",
            "units": dict(SI),
            "model": {"nodes": nodes, "members": members,
                      "supports": supports},
            "loads": {"nodal": loads},
            "analysis": analysis}


def cantilever(n, *, area=1.0e6, moment_of_inertia=1.0, length=1.0):
    nodes = {f"n{k}": [length * k / n, 0.0] for k in range(n + 1)}
    members = {f"m{k}": {"i": f"n{k}", "j": f"n{k + 1}", "kind": "frame2d",
                         "young_modulus": 1.0, "area": area,
                         "second_moment": moment_of_inertia}
               for k in range(n)}
    supports = {"n0": {"ux": 0.0, "uy": 0.0, "rz": 0.0}}
    return nodes, members, supports


def node_position(model, result, name):
    index = [k for k, key in enumerate(model.mesh.node_order)
             if key == ("input", name)][0]
    dofs = model.mesh.node_dofs[index]
    x, y = model.mesh.coordinates[index]
    u = result.displacement
    return (x + u[dofs[0]], y + u[dofs[1]], u[dofs[2]])


def solved(doc, **options):
    model = validate_nonlinear_structure_model(doc)
    return model, solve_load_steps(model, options or None)


# --------------------------------------------------------------------------
# h1: end-moment circular arc, fourth-order convergence (frozen thresholds)
# --------------------------------------------------------------------------

ARC_CASES = {
    0.5 * math.pi: ("3.12e-3 1.82e-4 1.12e-5 6.98e-7 4.36e-8", 5.0e-6),
    math.pi: ("4.79e-2 2.21e-3 1.29e-4 7.93e-6 4.94e-7", 5.0e-6),
}


@pytest.mark.parametrize("phi", sorted(ARC_CASES))
def test_h1_arc_fourth_order(phi):
    errors = []
    for n in (1, 2, 4, 8, 16):
        nodes, members, supports = cantilever(n)
        loads = {f"n{n}": {"mz": phi}}
        model, result = solved(declaration(nodes, members, supports, loads,
                                           steps=8))
        assert result.status == "converged"
        assert result.warnings == ()
        exact = (math.sin(phi) / phi, (1 - math.cos(phi)) / phi, phi)
        got = node_position(model, result, f"n{n}")
        assert abs(got[2] - exact[2]) <= 5.0e-6
        errors.append(math.hypot(got[0] - exact[0], got[1] - exact[1]))
    _, threshold = ARC_CASES[phi]
    assert errors[-1] <= threshold
    # fourth order on the finest pair (frozen slope: 4.00-4.02)
    assert math.log2(errors[-2] / errors[-1]) > 3.0


def test_h1_extreme_rotation_rollback():
    """3pi/2 on one member: the last level fails, rollback to 0.9375.

    The frozen vectors record this as a non-converged applicability row
    (coarse mesh at extreme rotation); two or more members converge.
    """
    nodes, members, supports = cantilever(1)
    loads = {"n1": {"mz": 1.5 * math.pi}}
    model, result = solved(declaration(nodes, members, supports, loads,
                                       steps=8))
    assert result.status == "non_converged"
    assert result.failed_level == 1.0
    assert result.levels[-1] == pytest.approx(0.9375)
    # the rolled-back state is a true equilibrium of its own level
    applied = result.levels[-1]
    free = model.free
    gap = result.model.reference_load * applied
    residual = result.model.assemble(result.displacement)[0] - gap
    scaled = residual[free].copy()
    scaled[free % 3 == 2] /= model.mesh.longest_member
    assert np.linalg.norm(scaled) <= 1e-6

    nodes, members, supports = cantilever(2)
    loads = {"n2": {"mz": 1.5 * math.pi}}
    model, result = solved(declaration(nodes, members, supports, loads,
                                       steps=8))
    assert result.status == "converged"
    got = node_position(model, result, "n2")
    exact = (math.sin(1.5 * math.pi) / (1.5 * math.pi),
             (1 - math.cos(1.5 * math.pi)) / (1.5 * math.pi))
    # frozen grid error 5.944e-3 (design vectors h1, phi = 3pi/2, n = 2)
    assert math.hypot(got[0] - exact[0], got[1] - exact[1]) <= 9.0e-3


# --------------------------------------------------------------------------
# h2: tip-force elastica against the frozen two-reference values
# --------------------------------------------------------------------------

ELASTICA_FROZEN = {
    # P: (alpha, x_tip, y_tip) from the design vectors' shooting reference,
    # cross-checked to 3.6e-15 by the quadrature reference.
    0.5: (0.244533647, 0.984081038, 0.162143576),
    1.0: (0.461351950, 0.943566764, 0.301720774),
    2.0: (0.781749832, 0.839358279, 0.493457480),
    4.0: (1.121239347, 0.671058758, 0.669964181),
    8.0: (1.374431507, 0.495172268, 0.784982375),
}


@pytest.mark.parametrize("P,reference", sorted(ELASTICA_FROZEN.items()))
def test_h2_elastica_tip(P, reference):
    nodes, members, supports = cantilever(32)
    loads = {f"n32": {"fy": P}}
    model, result = solved(declaration(nodes, members, supports, loads,
                                       steps=16))
    assert result.status == "converged"
    got = node_position(model, result, "n32")
    assert abs(got[2] - reference[0]) <= 3.0e-5
    assert math.hypot(got[0] - reference[1], got[1] - reference[2]) <= 3.0e-5


def test_h2_small_load_matches_linear():
    """Small-load degeneracy: the gap to the linear tip is cubic in P.

    The cantilever under a tip force is odd-symmetric in the load, so
    u(P) is an odd function and |u_NL - P u_lin| = c3 P^3 exactly; the
    frozen coefficient band is 3.798e-2 .. 3.810e-2.
    """
    coefficients = []
    for P in (1.0e-2, 3.0e-3, 1.0e-3):
        nodes, members, supports = cantilever(8)
        loads = {f"n8": {"fy": P}}
        model, result = solved(declaration(nodes, members, supports, loads,
                                           steps=2))
        assert result.status == "converged"
        got = node_position(model, result, "n8")
        linear = P / 3.0
        coefficients.append(abs(got[1] - linear) / P ** 3)
    assert max(coefficients) <= 0.040
    assert (max(coefficients) - min(coefficients)) / max(coefficients) <= 0.05


# --------------------------------------------------------------------------
# h3: rigid-rotation objectivity to machine precision
# --------------------------------------------------------------------------

def test_h3_rigid_rotation_objectivity():
    phi = 37.0 * math.pi / 180.0
    cosine, sine = math.cos(phi), math.sin(phi)
    nodes, members, supports = cantilever(8)
    loads = {"n8": {"mz": 0.5 * math.pi}}
    _, base = solved(declaration(nodes, members, supports, loads, steps=8))
    rotated = {name: [cosine * x - sine * y, sine * x + cosine * y]
               for name, (x, y) in nodes.items()}
    _, twin = solved(declaration(rotated, members, supports, loads,
                                 steps=8))
    assert base.status == twin.status == "converged"
    assert base.strain_energy == pytest.approx(twin.strain_energy, abs=1e-12)
    u, ur = base.displacement, twin.displacement
    worst = 0.0
    for index, key in enumerate(base.model.mesh.node_order):
        if key[0] != "input":
            continue
        dofs = base.model.mesh.node_dofs[index]
        ux, uy = u[dofs[0]], u[dofs[1]]
        worst = max(worst,
                    abs(cosine * ux - sine * uy - ur[dofs[0]]),
                    abs(sine * ux + cosine * uy - ur[dofs[1]]))
    assert worst <= 1e-12


# --------------------------------------------------------------------------
# h4: two-bar von Mises truss, exact path and the limit-point failure
# --------------------------------------------------------------------------

def truss_declaration(load, steps=32):
    nodes = {"a": [-1.0, 0.0], "b": [0.0, 0.2], "c": [1.0, 0.0]}
    members = {"left": {"i": "a", "j": "b", "kind": "truss2d",
                        "young_modulus": 1.0, "area": 1.0e3},
               "right": {"i": "c", "j": "b", "kind": "truss2d",
                         "young_modulus": 1.0, "area": 1.0e3}}
    supports = {"a": {"ux": 0.0, "uy": 0.0}, "c": {"ux": 0.0, "uy": 0.0}}
    return declaration(nodes, members, supports, {"b": {"fy": load}},
                       steps=steps)


def closed_form_load(drop):
    half_span, rise, axial = 1.0, 0.2, 1.0e3
    initial = math.hypot(half_span, rise)
    height = rise - drop
    current = math.hypot(half_span, height)
    tension = axial * (current - initial) / initial
    return 2 * tension * height / current


@pytest.mark.parametrize("drop", [0.02, 0.04, 0.06, 0.08])
def test_h4_path_exactness(drop):
    load = closed_form_load(drop)
    model, result = solved(truss_declaration(load))
    assert result.status == "converged"
    index = [k for k, key in enumerate(model.mesh.node_order)
             if key == ("input", "b")][0]
    apex = result.displacement[model.mesh.node_dofs[index][1]]
    assert apex == pytest.approx(-drop, abs=1.0e-8)


def test_h4_beyond_limit_rolls_back():
    """5% past the limit point: clear failure, committed equilibrium kept.

    The frozen limit point is (v*, P*) = (0.08529, -2.96052); the load
    1.05 P* stalls the subdivision just below the limit and the run must
    end non-converged with the last true equilibrium (level ~0.952).
    """
    star = -2.960517600763076
    model, result = solved(truss_declaration(1.05 * star))
    assert result.status == "non_converged"
    assert result.failed_level == 1.0
    assert 0.90 <= result.levels[-1] <= 0.97
    index = [k for k, key in enumerate(model.mesh.node_order)
             if key == ("input", "b")][0]
    apex_drop = -result.displacement[model.mesh.node_dofs[index][1]]
    assert abs(closed_form_load(apex_drop)
               - result.levels[-1] * 1.05 * star) <= 1.0e-6


# --------------------------------------------------------------------------
# h6: consistent tangent versus central finite differences
# --------------------------------------------------------------------------

def test_h6_tangent_directional_derivative():
    rng = np.random.default_rng(20261214)
    nodes, members, supports = cantilever(4)
    loads = {"n4": {"fy": 1.0}}
    model = validate_nonlinear_structure_model(
        declaration(nodes, members, supports, loads))
    state = np.zeros(model.mesh.dof_count)
    state[3 * 4 + 1] = 0.12
    state[3 * 4 + 2] = 0.40
    state[3 * 2 + 1] = 0.05
    force, tangent = model.assemble(state)
    worst_by_scale = {}
    for scale in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        gaps = []
        for _ in range(5):
            direction = rng.standard_normal(model.mesh.dof_count)
            direction[model.fixed] = 0.0
            direction /= np.linalg.norm(direction)
            plus, _ = model.assemble(state + scale * direction)
            minus, _ = model.assemble(state - scale * direction)
            finite_difference = (plus - minus)[model.free] / (2 * scale)
            analytic = tangent @ direction[model.free]
            gaps.append(float(np.linalg.norm(
                finite_difference - analytic) / np.linalg.norm(analytic)))
        worst_by_scale[scale] = max(gaps)
    assert worst_by_scale[1.0e-4] <= 5.0e-7
    assert worst_by_scale[1.0e-6] <= 1.0e-9
    assert worst_by_scale[1.0e-4] > worst_by_scale[1.0e-6]


# --------------------------------------------------------------------------
# h7: step-count independence; h8: closure; h9: symmetry
# --------------------------------------------------------------------------

def test_h7_step_count_independence():
    nodes, members, supports = cantilever(8)
    loads = {"n8": {"mz": math.pi}}
    states = []
    for steps in (4, 8, 16, 32):
        _, result = solved(declaration(nodes, members, supports, loads,
                                       steps=steps))
        assert result.status == "converged"
        states.append(result.displacement.copy())
    for state in states[:-1]:
        assert np.max(np.abs(state - states[-1])) <= 1.0e-9


@pytest.mark.parametrize("case,expected_energy_gap", [
    ("moment", 1.0e-12), ("force", 1.0e-3)])
def test_h8_energy_and_reactions(case, expected_energy_gap):
    nodes, members, supports = cantilever(16)
    loads = ({"n16": {"mz": 0.75 * math.pi}} if case == "moment"
             else {"n16": {"fy": 3.0}})
    model, result = solved(declaration(nodes, members, supports, loads,
                                       steps=64))
    assert result.status == "converged"
    scale = max(abs(result.strain_energy), 1e-300)
    assert abs(result.strain_energy - result.external_work) / scale \
        <= expected_energy_gap
    free = model.free
    applied = result.model.reference_load
    gap = result.model.assemble(result.displacement)[0] - applied
    scaled = gap[free].copy()
    scaled[free % 3 == 2] /= model.mesh.longest_member
    reference = applied[free].copy()
    reference[free % 3 == 2] /= model.mesh.longest_member
    assert np.linalg.norm(scaled) / np.linalg.norm(reference) <= 1.0e-8


def test_h9_tangent_symmetry():
    nodes, members, supports = cantilever(4)
    loads = {"n4": {"fy": 1.0}}
    model = validate_nonlinear_structure_model(
        declaration(nodes, members, supports, loads))
    state = np.zeros(model.mesh.dof_count)
    state[3 * 4 + 1] = 0.2
    state[3 * 2 + 2] = 0.3
    _, tangent = model.assemble(state)
    assert np.max(np.abs(tangent - tangent.T)) / np.max(np.abs(tangent)) \
        <= 1.0e-12


# --------------------------------------------------------------------------
# h10: the one-turn branch limit flags ambiguity, never fake success
# --------------------------------------------------------------------------

def test_h10_one_turn_branch_warning():
    nodes, members, supports = cantilever(2)
    loads = {"n2": {"mz": 2.2 * math.pi}}
    model, result = solved(declaration(nodes, members, supports, loads,
                                       steps=32))
    if result.status == "converged":
        assert "rotation_branch_ambiguous" in result.warnings
    else:
        assert result.status == "non_converged"


# --------------------------------------------------------------------------
# Contracts: schema validation, failure codes, sparse path, hashing
# --------------------------------------------------------------------------

def test_schema_contract():
    nodes, members, supports = cantilever(2)
    loads = {"n2": {"fy": 1.0}}
    doc = declaration(nodes, members, supports, loads, steps=4)
    model = validate_nonlinear_structure_model(doc)
    assert isinstance(model, NonlinearBeamModel)
    assert model.steps == 4
    assert model.residual_tolerance == 1.0e-8
    result = solve_load_steps(doc)
    assert isinstance(result, NonlinearResult)
    assert all(isinstance(step, IterationHistory)
               for step in result.history)


def test_validation_rejections():
    nodes, members, supports = cantilever(2)
    loads = {"n2": {"fy": 1.0}}
    base = declaration(nodes, members, supports, loads)
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "schema_version": "1.11"})
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "problem_type": "planar_structure"})
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "analysis": {**base["analysis"], "steps": 0}})
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "analysis": {**base["analysis"],
                                  "residual_tolerance": 1.0e-3}})
    subdivided = {**base["model"],
                  "members": {**base["model"]["members"],
                              "m0": {**base["model"]["members"]["m0"],
                                     "elements": 2}}}
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model({**base, "model": subdivided})
    prescribed = {"n0": {"ux": 0.1, "uy": 0.0, "rz": 0.0}}
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "model": {**base["model"], "supports": prescribed}})
    with pytest.raises(ModelValidationError):
        validate_nonlinear_structure_model(
            {**base, "loads": {"nodal": {}}})
    with pytest.raises(ModelValidationError):
        # a rotational load at a truss-only node is inactive
        validate_nonlinear_structure_model(
            {**base, "loads": {"nodal": {"n2": {"mz": 1.0}}},
             "model": {**base["model"],
                       "members": {"m0": {"i": "n0", "j": "n1",
                                          "kind": "truss2d",
                                          "young_modulus": 1.0,
                                          "area": 1.0},
                                   "m1": {"i": "n1", "j": "n2",
                                          "kind": "truss2d",
                                          "young_modulus": 1.0,
                                          "area": 1.0}}}})


def test_mechanism_fails_with_code():
    """A floating body: no stiffness on the free DOFs at the first attempt."""
    nodes = {"a": [0.0, 0.0], "b": [1.0, 0.0]}
    members = {"m": {"i": "a", "j": "b", "kind": "truss2d",
                     "young_modulus": 1.0, "area": 1.0}}
    doc = declaration(nodes, members, {"a": {"ux": 0.0}}, {"b": {"fy": 1.0}})
    with pytest.raises(StructureSolveError) as excinfo:
        solve_load_steps(doc)
    assert excinfo.value.code == "singular_tangent_or_mechanism"


def test_options_override_and_hash():
    nodes, members, supports = cantilever(2)
    loads = {"n2": {"fy": 0.5}}
    doc = declaration(nodes, members, supports, loads)
    _, coarse = solved(doc, steps=2)
    _, fine = solved(doc, steps=8)
    assert coarse.input_hash != fine.input_hash
    assert np.max(np.abs(coarse.displacement - fine.displacement)) <= 1e-9
    # identical inputs share the hash
    again = solve_load_steps(doc, {"steps": 8})
    assert again.input_hash == fine.input_hash
    assert solve_load_steps(doc).input_hash == solve_load_steps(doc).input_hash


def test_sparse_path_matches_dense():
    pytest.importorskip("scipy")
    from anf.backends.scipy import SparseSolve

    nodes, members, supports = cantilever(8)
    loads = {"n8": {"mz": 0.75 * math.pi}}
    doc = declaration(nodes, members, supports, loads, steps=8)
    dense = solve_load_steps(doc)
    sparse = solve_load_steps(doc, sparse=SparseSolve())
    assert dense.status == sparse.status == "converged"
    assert np.max(np.abs(dense.displacement - sparse.displacement)) <= 1e-9
    assert sparse.input_hash == dense.input_hash


def test_iteration_budget_exhaustion_rolls_back_to_origin():
    """One allowed iteration on a case that needs several: clear failure.

    Nothing ever commits, so the rolled-back state is the origin -- never
    a mid-iteration value.
    """
    nodes, members, supports = cantilever(4)
    loads = {"n4": {"mz": 0.75 * math.pi}}
    result = solve_load_steps(
        declaration(nodes, members, supports, loads, steps=1,
                    max_iterations=1))
    assert result.status == "non_converged"
    assert not np.any(result.displacement)
    assert result.levels == (0.0,)


def test_degenerate_member_guard():
    """Folding a member onto itself raises degenerate_member at the element."""
    from anf.nonlinear.beam import _CorotTruss2D

    element = _CorotTruss2D(1.0, 1.0e3, 0.0)
    folded = np.array([0.0, 0.0, -1.0, 0.0])  # j lands on i
    with pytest.raises(StructureSolveError) as excinfo:
        element.internal_force(folded)
    assert excinfo.value.code == "degenerate_member"


# --------------------------------------------------------------------------
# Frozen-vector fidelity: key anchor values from the design vectors
# --------------------------------------------------------------------------

def test_frozen_vector_fidelity():
    """The shipped solve reproduces the design probe's frozen numbers.

    Design vectors (ANF-018-design-vectors.json, SHA ccddc5e5...): h1 grid
    errors for phi = pi/2 at n = 4, 8, 16 and the h2 P = 8 shooting tip.
    """
    frozen_h1 = {4: 1.1213184733619541e-05,
                 8: 6.97929664109192e-07,
                 16: 4.357555956049237e-08}
    for n, expected in sorted(frozen_h1.items()):
        nodes, members, supports = cantilever(n)
        loads = {f"n{n}": {"mz": 0.5 * math.pi}}
        model, result = solved(declaration(nodes, members, supports, loads,
                                           steps=8))
        assert result.status == "converged"
        exact = (2 / math.pi, 2 / math.pi)
        got = node_position(model, result, f"n{n}")
        error = math.hypot(got[0] - exact[0], got[1] - exact[1])
        assert error == pytest.approx(expected, rel=2.0e-3)
