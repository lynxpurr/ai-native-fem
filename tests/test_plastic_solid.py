"""Battery and contract tests for the schema 1.13 plastic solid solve.

Anchors and thresholds are frozen by the ANF-019 design record (D29-9,
sections 7-8): the closed forms are the record's reference math, the error
budgets carry their frozen margins, and no threshold may be relaxed to make
a failing case pass.  The element battery runs through the public hex8
operators (parity with the stiffness path is frozen in test_j2.py); the
solid battery mirrors the frozen vectors' s1-s8 sections plus the
implementation-era energy finding: the product's ``plastic_work`` is the
honest algorithmic increment work, whose excess over the path work closes
exactly first-order in the ladder (measured 0.5000 per doubling).
"""

import numpy as np
import pytest

from anf.elements.hex8 import hex8_gauss_strain_operators, isotropic_d
from anf.materials import J2Material, MaterialState, update_small_strain
from anf.model import ModelValidationError
from anf.nonlinear import (PlasticSolidModel, PlasticSolidResult,
                           canonical_plastic_solid_input_hash,
                           solve_plastic_solid, validate_plastic_solid_model)
from anf.structures import StructureSolveError

E, NU, SY, H = 1.0e6, 0.3, 250.0, 1000.0
ET = E * H / (E + H)
EPS_Y = SY / E
MAT_BLOCK = {"kind": "j2", "young_modulus": E, "poisson_ratio": NU,
             "yield_stress": SY, "hardening_modulus": H}


def sigma_of(eps11):
    """Closed-form uniaxial stress on the monotonic path."""
    if abs(eps11) <= EPS_Y:
        return E * eps11
    return SY + ET * (abs(eps11) - EPS_Y)


def plastic_doc(delta, steps, nx=4, hardening=H, yield_stress=SY, **patch):
    """Uniform-tension declaration: prescribed top-face uz, pinned base."""
    width, plane = nx + 1, (nx + 1) * (nx + 1)
    top = {str(1 + i + j * width + nx * plane): {"uz": delta}
           for j in range(width) for i in range(width)}
    document = {
        "schema_version": "1.13", "problem_type": "plastic_solid",
        "units": {"force": "N", "length": "m", "stress": "Pa"},
        "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": nx, "ny": nx,
                  "nz": nx,
                  "material": dict(MAT_BLOCK, hardening_modulus=hardening,
                                   yield_stress=yield_stress)},
        "supports": {"faces": [{"face": "z_min", "components": ["uz"]}],
                     "prescribed": top},
        "loads": {"nodal": {}, "pressure": [], "body": [0.0, 0.0, 0.0]},
        "analysis": {"steps": steps},
    }
    document["supports"]["prescribed"]["1"] = {"ux": 0.0, "uy": 0.0}
    document["supports"]["prescribed"]["2"] = {"uy": 0.0}
    document.update(patch)
    return document


def solved(doc):
    model = validate_plastic_solid_model(doc)
    return model, solve_plastic_solid(model)


def top_keys(doc):
    return [key for key, row in doc["supports"]["prescribed"].items()
            if "uz" in row]


def top_reaction(result, doc):
    return float(sum(result.reactions[3 * (int(key) - 1) + 2]
                     for key in top_keys(doc)))


# ---------------------------------------------------------------------------
# schema validation negatives
# ---------------------------------------------------------------------------

def test_schema_negatives():
    doc = plastic_doc(EPS_Y, 4)
    with pytest.raises(ModelValidationError, match="unsupported_schema"):
        validate_plastic_solid_model(dict(doc, schema_version="1.12"))
    with pytest.raises(ModelValidationError, match="unsupported_problem"):
        validate_plastic_solid_model(dict(doc, problem_type="solid_block"))
    with pytest.raises(ModelValidationError, match="unsupported_unit"):
        bad = dict(doc, units={"force": "kN", "length": "m", "stress": "Pa"})
        validate_plastic_solid_model(bad)
    with pytest.raises(ModelValidationError, match="unknown_field"):
        validate_plastic_solid_model(dict(doc, extra=1))


def test_material_negatives():
    doc = plastic_doc(EPS_Y, 4)
    bad = dict(MAT_BLOCK, yield_stress=0.0)
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model(
            {**doc, "model": {**doc["model"], "material": bad}})
    bad = dict(MAT_BLOCK, hardening_modulus=-1.0)
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model(
            {**doc, "model": {**doc["model"], "material": bad}})
    bad = dict(MAT_BLOCK, kind="isotropic")
    with pytest.raises(ModelValidationError, match="unsupported_material"):
        validate_plastic_solid_model(
            {**doc, "model": {**doc["model"], "material": bad}})
    # hardening defaults to perfect plasticity
    material = {k: v for k, v in MAT_BLOCK.items()
                if k != "hardening_modulus"}
    model = validate_plastic_solid_model(
        {**doc, "model": {**doc["model"], "material": material}})
    assert model.material.hardening_modulus == 0.0


def test_mesh_and_support_negatives():
    doc = plastic_doc(EPS_Y, 4)
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model(
            {**doc, "model": {**doc["model"], "nx": 0}})
    with pytest.raises(ModelValidationError, match="size_limit"):
        big = dict(doc["model"], nx=9, ny=9, nz=9)
        validate_plastic_solid_model({**doc, "model": big})
    with pytest.raises(ModelValidationError, match="invalid_value"):
        faces = [{"face": "z_bottom", "components": ["uz"]}]
        validate_plastic_solid_model(
            {**doc, "supports": {**doc["supports"], "faces": faces}})
    # prescribed overlapping a face support is invalid_value (1.11 rule)
    overlap = {"supports": {"faces": [{"face": "z_min",
                                       "components": ["ux", "uy", "uz"]}],
                            "prescribed": {"1": {"uy": 0.0}}}}
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model({**doc, **overlap})
    empty = {"supports": {"faces": [], "prescribed": {}}}
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model({**doc, **empty})


def test_analysis_negatives():
    doc = plastic_doc(EPS_Y, 4)
    for bad in (0, True, "8"):
        with pytest.raises(ModelValidationError):
            validate_plastic_solid_model(
                {**doc, "analysis": {"steps": bad}})
    with pytest.raises(ModelValidationError, match="invalid_value"):
        validate_plastic_solid_model(
            {**doc, "analysis": {"steps": 4, "residual_tolerance": 1.0e-2}})


# ---------------------------------------------------------------------------
# e-level: element internal force and tangent through the public operators
# ---------------------------------------------------------------------------

HEX8_CORNERS = np.array([
    [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
])
CUBE = (HEX8_CORNERS + 1.0) / 2.0
MATERIAL = J2Material(E, NU, SY, H)


def element_state():
    """Committed uniform plastic state from the uniaxial-stress path."""
    eps11 = 2.0 * EPS_Y
    sigma11 = sigma_of(eps11)
    kappa = (sigma11 - SY) / H
    eps22 = -NU * sigma11 / E - 0.5 * kappa
    displacement = np.empty(24)
    for node in range(8):
        displacement[3 * node:3 * node + 3] = (
            eps11 * CUBE[node, 0], eps22 * CUBE[node, 1], eps22 * CUBE[node, 2])
    operators = hex8_gauss_strain_operators(CUBE)
    strain = operators[0][0] @ displacement
    committed = update_small_strain(MATERIAL, strain, MaterialState.initial())
    return operators, displacement, strain, committed


def test_e1_uniform_field_analytic():
    operators, displacement, strain, committed = element_state()
    eps11 = 2.0 * EPS_Y
    sigma11 = sigma_of(eps11)
    kappa = (sigma11 - SY) / H
    assert abs(committed.stress[0] - sigma11) / SY <= 1e-12
    assert np.max(np.abs(committed.stress[1:3])) / SY <= 1e-12
    assert abs(committed.state.equivalent_plastic_strain - kappa) / kappa \
        <= 1e-12
    assert abs(committed.yield_value) / SY <= 1e-12
    for b, _ in operators:
        assert np.max(np.abs(b @ displacement - strain)) <= 1e-15


def test_e2_tangent_fd_at_trial_state():
    operators, displacement, strain, committed = element_state()
    state = committed.state

    def internal_force(local, base):
        force = np.zeros(24)
        for b, det in operators:
            result = update_small_strain(MATERIAL, b @ local - base, state)
            force += det * (b.T @ result.stress)
        return force

    # outward offset along the loading axis (x) keeps the trial plastic
    extra = 0.3 * EPS_Y
    u_trial = displacement.copy()
    for node in range(8):
        u_trial[3 * node] += extra * CUBE[node, 0]
    trial_strain = operators[0][0] @ u_trial
    tangent = update_small_strain(MATERIAL, trial_strain - strain,
                                  state).tangent
    stiffness = np.zeros((24, 24))
    for b, det in operators:
        stiffness += det * (b.T @ tangent @ b)
    h = 1e-7
    for column in (0, 1, 2, 4, 9, 14, 20, 23):
        plus, minus = u_trial.copy(), u_trial.copy()
        plus[column] += h
        minus[column] -= h
        fd = (internal_force(plus, strain) - internal_force(minus, strain)) \
            / (2.0 * h)
        assert np.max(np.abs(fd - stiffness[:, column])) \
            / np.max(np.abs(stiffness[:, column])) <= 1e-7
    assert np.max(np.abs(stiffness - stiffness.T)) \
        / np.max(np.abs(stiffness)) <= 1e-12
    # one-sided unloading derivative: an inward mode keeps every GP elastic
    elastic = isotropic_d(E, NU)
    k_elastic = np.zeros((24, 24))
    for b, det in operators:
        k_elastic += det * (b.T @ elastic @ b)
    inward = np.zeros(24)
    for node in range(8):
        inward[3 * node] = -0.1 * EPS_Y * CUBE[node, 0]
    fd = (internal_force(displacement + 1e-7 * inward, strain)
          - internal_force(displacement, strain)) / 1e-7
    expected = k_elastic @ inward
    assert np.max(np.abs(fd - expected)) / np.max(np.abs(expected)) <= 1e-6


def test_e3_rigid_body_modes():
    operators, displacement, strain, committed = element_state()
    tangent = update_small_strain(MATERIAL, np.zeros(6),
                                  committed.state).tangent
    stiffness = np.zeros((24, 24))
    for b, det in operators:
        stiffness += det * (b.T @ tangent @ b)
    center = CUBE.mean(axis=0)
    rigid = [np.tile(axis, 8) for axis in np.eye(3)]
    for axis in np.eye(3):
        rotation = np.zeros(24)
        for node in range(8):
            rotation[3 * node:3 * node + 3] = np.cross(
                axis, CUBE[node] - center)
        rigid.append(rotation)
    scale = np.max(np.abs(stiffness))
    for mode in rigid:
        assert np.max(np.abs(stiffness @ mode)) / scale \
            / np.max(np.abs(mode)) <= 1e-13
    eigenvalues = np.linalg.eigvalsh(stiffness)
    assert eigenvalues[6] > 1.0e8 * max(abs(eigenvalues[0]), 1e-30)


# ---------------------------------------------------------------------------
# s-level: the plastic solid solve
# ---------------------------------------------------------------------------

def test_s1_elastic_parity_with_linear_solid():
    """Below yield the plastic path reproduces the frozen linear solver."""
    from anf.solid import solve_solid

    delta = 0.5 * EPS_Y
    doc = plastic_doc(delta, 1)
    _, result = solved(doc)
    assert result.status == "converged"
    linear = solve_solid({
        "schema_version": "1.11", "problem_type": "solid_block",
        "units": {"force": "N", "length": "m", "stress": "Pa"},
        "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": 4, "ny": 4, "nz": 4,
                  "material": {"kind": "isotropic", "young_modulus": E,
                               "poisson_ratio": NU}},
        "supports": {"faces": [{"face": "z_min", "components": ["uz"]}],
                     "prescribed": doc["supports"]["prescribed"]},
        "loads": {"nodal": {}, "pressure": [], "body": [0.0, 0.0, 0.0]},
        "analysis": {"type": "static"},
    })
    gap = np.max(np.abs(result.displacement - linear.displacement))
    assert gap / max(np.max(np.abs(linear.displacement)), 1e-300) <= 1e-12
    assert result.gauss_equivalent_plastic_strain.max() == 0.0


def test_s2_uniform_plastic_tension():
    delta = 2.0 * EPS_Y
    sigma = sigma_of(delta)
    kappa = (sigma - SY) / H
    for steps in (4, 8, 16, 32):
        doc = plastic_doc(delta, steps)
        _, result = solved(doc)
        assert result.status == "converged"
        assert abs(top_reaction(result, doc) - sigma) / sigma <= 1e-9
        # per-GP analytic deviation is bounded by the runtime residual
        # gate propagated through the committed ladder: the coarsest
        # ladder (steps=4, measured 7.6e-10 relative) carries the largest
        # final-level residual (acceptance record calibration note)
        assert np.max(np.abs(result.gauss_stress[:, :, 2] - sigma)) \
            / sigma <= 1e-8
        assert abs(result.gauss_stress[:, :, 2].mean() - sigma) / sigma \
            <= 1e-10
        assert abs(result.gauss_equivalent_plastic_strain.mean() - kappa) \
            / kappa <= 1e-8
    doc = plastic_doc(delta, 32)
    _, result = solved(doc)
    spread = np.max(np.abs(result.gauss_stress
                           - result.gauss_stress.reshape(-1, 6).mean(axis=0)))
    assert spread / SY <= 1e-9
    assert np.max(np.abs(result.gauss_stress[:, :, 2] - sigma)) / sigma \
        <= 1e-9
    pins = max(abs(result.reactions[0]), abs(result.reactions[1]),
               abs(result.reactions[4]))
    assert pins / SY <= 1e-12


def test_s3_perfect_plastic_limit_load():
    """Perfect plasticity: 0.95*P_lim converges, 1.05*P_lim fails by the
    end-state rule and rolls back to a true equilibrium (probe s3 shape)."""
    p_limit = SY  # uniform uniaxial block: sigma_y * area with area 1
    perfect = dict(MAT_BLOCK, hardening_modulus=0.0)
    width, plane = 5, 25
    top_load = {str(1 + i + j * width + 4 * plane):
                {"force": [0.0, 0.0, 1.0 / 25.0]}
                for j in range(width) for i in range(width)}

    def document(factor, steps):
        loads = {key: {"force": [value * factor for value in row["force"]]}
                 for key, row in top_load.items()}
        return {
            "schema_version": "1.13", "problem_type": "plastic_solid",
            "units": {"force": "N", "length": "m", "stress": "Pa"},
            "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": 4, "ny": 4,
                      "nz": 4, "material": perfect},
            "supports": {"faces": [{"face": "z_min",
                                    "components": ["uz"]}],
                         "prescribed": {"1": {"ux": 0.0, "uy": 0.0},
                                        "2": {"uy": 0.0}}},
            "loads": {"nodal": loads, "pressure": [],
                      "body": [0.0, 0.0, 0.0]},
            "analysis": {"steps": steps},
        }

    under = solve_plastic_solid(
        validate_plastic_solid_model(document(0.95 * p_limit, 10)))
    assert under.status == "converged"
    assert under.levels[-1] == pytest.approx(1.0)
    over = solve_plastic_solid(
        validate_plastic_solid_model(document(1.05 * p_limit, 10)))
    assert over.status == "non_converged"
    assert over.failed_level is not None
    # end-state rule: the last committed physical load stays under the limit
    assert over.levels[-1] * 1.05 * p_limit < 1.0001 * p_limit
    assert over.history[-1].residual <= 1e-8


def test_s4_step_independence():
    delta = 2.0 * EPS_Y
    reference = None
    for steps in (4, 8, 16, 32):
        _, result = solved(plastic_doc(delta, steps))
        if reference is None:
            reference = result
            continue
        u_gap = np.max(np.abs(result.displacement - reference.displacement)) \
            / max(np.max(np.abs(reference.displacement)), 1e-300)
        k_gap = np.max(np.abs(
            result.gauss_equivalent_plastic_strain
            - reference.gauss_equivalent_plastic_strain)) \
            / np.max(np.abs(reference.gauss_equivalent_plastic_strain))
        s_gap = np.max(np.abs(result.gauss_stress
                              - reference.gauss_stress)) / SY
        assert max(u_gap, k_gap, s_gap) <= 1e-8


def test_s5_consistent_tangent_iteration_budget():
    delta = 2.0 * EPS_Y
    _, result = solved(plastic_doc(delta, 8))
    assert result.status == "converged"
    assert max(entry.iterations for entry in result.history) <= 6


def test_s6_energy_bookkeeping():
    """Path work is step-independent at kink-aligned ladders; the
    algorithmic plastic work closes first-order (measured 0.5000/doubling)."""
    delta = 2.0 * EPS_Y
    path_works, alg_gaps = {}, {}
    for steps in (4, 8, 16):
        _, result = solved(plastic_doc(delta, steps))
        path_works[steps] = result.external_work - result.strain_energy
        alg_gaps[steps] = result.external_work - result.strain_energy \
            - result.plastic_work
        # the algorithmic work over-counts (fixed sign, first order)
        assert alg_gaps[steps] < 0.0
    # path-work spread is bounded by the runtime residual gate propagated
    # through the committed ladders (measured 5.6e-11; probe measured
    # 5e-13 on its 0.25-start ladder -- acceptance record note)
    spread = max(path_works.values()) - min(path_works.values())
    assert spread / max(abs(path_works[8]), 1e-300) <= 1e-9
    assert abs(alg_gaps[16]) <= 0.75 * abs(alg_gaps[8])


def test_s7_rollback_bit_identity():
    """A failed level leaves the committed arrays bit-identical.

    steps=2 with max_halvings=0 commits level 1 (lambda = 0.5) and fails
    level 2 outright; the replay is a single-level run to the same physical
    load (reference scaled by 0.5), which takes the identical Newton path
    from the zero state, so the arrays must be bit-equal.
    """
    p_limit = SY
    perfect = dict(MAT_BLOCK, hardening_modulus=0.0)
    width, plane = 5, 25
    top_load = {str(1 + i + j * width + 4 * plane):
                {"force": [0.0, 0.0, 1.0 / 25.0]}
                for j in range(width) for i in range(width)}
    scaled = lambda factor: {  # noqa: E731
        key: {"force": [value * factor for value in row["force"]]}
        for key, row in top_load.items()}

    def document(load_factor, steps):
        return {
            "schema_version": "1.13", "problem_type": "plastic_solid",
            "units": {"force": "N", "length": "m", "stress": "Pa"},
            "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": 4, "ny": 4,
                      "nz": 4, "material": perfect},
            "supports": {"faces": [{"face": "z_min",
                                    "components": ["uz"]}],
                         "prescribed": {"1": {"ux": 0.0, "uy": 0.0},
                                        "2": {"uy": 0.0}}},
            "loads": {"nodal": scaled(load_factor), "pressure": [],
                      "body": [0.0, 0.0, 0.0]},
            "analysis": {"steps": steps, "max_halvings": 0},
        }

    failed = solve_plastic_solid(
        validate_plastic_solid_model(document(1.05 * p_limit, 2)))
    assert failed.status == "non_converged"
    assert failed.levels == (0.5,)
    replay = solve_plastic_solid(
        validate_plastic_solid_model(document(0.525 * p_limit, 1)))
    assert replay.status == "converged"
    assert np.array_equal(failed.displacement, replay.displacement)
    assert np.array_equal(failed.gauss_stress, replay.gauss_stress)
    assert np.array_equal(failed.gauss_plastic_strain,
                          replay.gauss_plastic_strain)
    assert np.array_equal(failed.gauss_equivalent_plastic_strain,
                          replay.gauss_equivalent_plastic_strain)
    assert failed.plastic_work == replay.plastic_work


def test_s8_budget_exhaustion_negative():
    doc = plastic_doc(2.0 * EPS_Y, 1)
    doc["analysis"]["max_iterations"] = 1
    doc["analysis"]["max_halvings"] = 0
    result = solve_plastic_solid(validate_plastic_solid_model(doc))
    assert result.status == "non_converged"
    assert result.levels == ()
    assert not np.any(result.displacement)
    assert not np.any(result.gauss_equivalent_plastic_strain)


def test_result_contract_and_hash():
    doc = plastic_doc(2.0 * EPS_Y, 8)
    model = validate_plastic_solid_model(doc)
    result = solve_plastic_solid(model)
    assert isinstance(result, PlasticSolidResult)
    assert result.verification_status == "solved_unverified"
    assert result.input_hash == canonical_plastic_solid_input_hash(model)
    # solving the raw document hashes identically (public path parity)
    assert solve_plastic_solid(doc).input_hash == result.input_hash
    # the analysis options are part of the physical input (1.12 discipline)
    other = plastic_doc(2.0 * EPS_Y, 16)
    assert canonical_plastic_solid_input_hash(
        validate_plastic_solid_model(other)) != result.input_hash
    assert result.gauss_stress.shape == (4 ** 3, 8, 6)
    assert result.gauss_plastic_strain.shape == (4 ** 3, 8, 6)
    assert result.gauss_equivalent_plastic_strain.shape == (4 ** 3, 8)


def test_sparse_parity():
    pytest.importorskip("scipy.linalg")
    from anf.backends.scipy import SparseSolve

    doc = plastic_doc(2.0 * EPS_Y, 8)
    model = validate_plastic_solid_model(doc)
    dense = solve_plastic_solid(model)
    sparse = solve_plastic_solid(model, sparse=SparseSolve())
    assert sparse.status == dense.status
    gap = np.max(np.abs(sparse.displacement - dense.displacement))
    assert gap / max(np.max(np.abs(dense.displacement)), 1e-300) <= 1e-8
    gap_k = np.max(np.abs(
        sparse.gauss_equivalent_plastic_strain
        - dense.gauss_equivalent_plastic_strain))
    assert gap_k / np.max(np.abs(dense.gauss_equivalent_plastic_strain)) \
        <= 1e-8


def test_pressure_loads():
    """A pinned block under top-face compression develops compressive
    plastic flow and the reaction balances the applied traction."""
    doc = plastic_doc(2.0 * EPS_Y, 8)
    doc["supports"]["prescribed"] = {
        "1": {"ux": 0.0, "uy": 0.0},
        "2": {"uy": 0.0},
    }
    doc["loads"]["pressure"] = [{"face": "z_max", "value": 400.0}]
    _, result = solved(doc)
    assert result.status == "converged"
    # the free top face carries the pressure; the fixed bottom-face rows
    # carry the balancing reaction
    width, plane = 5, 25
    bottom = sum(result.reactions[3 * (1 + i + j * width - 1) + 2]
                 for j in range(width) for i in range(width))
    assert abs(abs(bottom) - 400.0) / 400.0 <= 1e-9
    assert result.gauss_stress[:, :, 2].mean() < 0.0
    assert result.gauss_equivalent_plastic_strain.max() > 0.0
    assert result.gauss_stress.shape == (4 ** 3, 8, 6)
