"""Material-point battery for the J2 small-strain plasticity module.

Anchors and thresholds are frozen by the ANF-019 design record (D29-9,
sections 7-8): the closed forms below are the record's own reference math,
error budgets carry their frozen margins, and no threshold may be relaxed to
make a failing case pass.  The battery mirrors the frozen vectors
``ANF-019-design-vectors.json`` (SHA ``1401eda1...``); product readings are
expected at the same magnitudes because the product formulas follow the
record verbatim.
"""

import numpy as np
import pytest

from anf.elements.hex8 import (_GAUSS_POINTS, hex8_gauss_strain_operators,
                               hex8_stiffness, isotropic_d)
from anf.materials import (J2Material, MaterialInputError, MaterialState,
                           MaterialUpdate, update_small_strain)

W6 = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
MAT = J2Material(1.0e6, 0.3, 250.0, 1000.0)
PERFECT = J2Material(1.0e6, 0.3, 250.0, 0.0)


def deviator(stress):
    out = np.array(stress, dtype=float)
    out[:3] -= stress[:3].sum() / 3.0
    return out


def von_mises(stress):
    s = deviator(stress)
    return float(np.sqrt(1.5 * float(W6 @ (s * s))))


def quadratic(matrix, direction):
    """Tensor quadratic form ``n : C : n`` (shear rows doubled first)."""
    doubled = np.array(direction, dtype=float)
    doubled[3:] *= 2.0
    return float(W6 @ (direction * (matrix @ doubled)))


# ---------------------------------------------------------------------------
# material domain rejections (frozen: six negative cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs,reason", [
    ({"young_modulus": 1.0e6, "poisson_ratio": 0.3, "yield_stress": 0.0,
      "hardening_modulus": 1000.0}, "reject_nonpositive_yield"),
    ({"young_modulus": 1.0e6, "poisson_ratio": 0.3, "yield_stress": 250.0,
      "hardening_modulus": -1.0}, "reject_negative_hardening"),
    ({"young_modulus": 1.0e6, "poisson_ratio": 0.5, "yield_stress": 250.0,
      "hardening_modulus": 0.0}, "reject_poisson_out_of_bounds"),
    ({"young_modulus": -1.0, "poisson_ratio": 0.3, "yield_stress": 250.0,
      "hardening_modulus": 0.0}, "reject_nonpositive_modulus"),
    ({"young_modulus": float("nan"), "poisson_ratio": 0.3,
      "yield_stress": 250.0, "hardening_modulus": 0.0},
     "reject_nonfinite:young_modulus"),
    ({"young_modulus": 1.0e6, "poisson_ratio": 0.3, "yield_stress": 250.0,
      "hardening_modulus": float("inf")}, "reject_nonfinite:hardening_modulus"),
])
def test_material_domain_rejections(kwargs, reason):
    with pytest.raises(MaterialInputError, match=reason):
        J2Material(**kwargs)


def test_material_input_types():
    with pytest.raises(MaterialInputError, match="reject_nonfinite"):
        J2Material(True, 0.3, 250.0, 0.0)
    with pytest.raises(MaterialInputError, match="reject_nonfinite"):
        J2Material(1.0e6, "0.3", 250.0, 0.0)
    assert PERFECT.hardening_modulus == 0.0  # H = 0 is legal


def test_update_input_contract():
    with pytest.raises(TypeError):
        update_small_strain({"E": 1.0}, np.zeros(6), MaterialState.initial())
    with pytest.raises(ValueError, match="shape"):
        update_small_strain(MAT, np.zeros(7), MaterialState.initial())
    with pytest.raises(TypeError):
        update_small_strain(MAT, np.zeros(6), {"kappa": 0.0})


def test_state_validation():
    with pytest.raises(ValueError, match="plastic_strain"):
        MaterialState(np.zeros(5), 0.0, np.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        MaterialState(np.full(6, np.nan), 0.0, np.zeros(6))
    with pytest.raises(ValueError, match="equivalent_plastic_strain"):
        MaterialState(np.zeros(6), -1.0, np.zeros(6))


# ---------------------------------------------------------------------------
# j1: uniaxial tension / unload / reverse / reload vs closed-form segments
# ---------------------------------------------------------------------------

class UniaxialTracker:
    """Closed-form uniaxial-stress path (monotonic inside each segment)."""

    def __init__(self, material):
        self.mat = material
        self.sigma = 0.0
        self.kappa = 0.0
        self.eps11 = 0.0
        self.eps22 = 0.0
        self.eps22_plastic = 0.0

    def advance(self, eps_end):
        young, hard, sy = (self.mat.young_modulus,
                           self.mat.hardening_modulus,
                           self.mat.yield_stress)
        slope = young * hard / (young + hard)
        eps0 = self.eps11
        deps = eps_end - eps0
        sign = 1.0 if deps >= 0.0 else -1.0
        trial = self.sigma + young * deps
        radius = sy + hard * self.kappa
        if abs(trial) <= radius:
            self.sigma = trial
            return 0.0
        eps_yield = eps0 + (sign * radius - self.sigma) / young
        plastic_deps = abs(eps_end - eps_yield)
        self.sigma = sign * radius + sign * slope * plastic_deps
        return plastic_deps * young / (young + hard) if hard > 0.0 \
            else plastic_deps

    def strain_vector_end(self, dkappa):
        self.kappa += dkappa
        self.eps22_plastic -= 0.5 * dkappa * np.sign(self.sigma)
        self.eps22 = (-self.mat.poisson_ratio * self.sigma
                      / self.mat.young_modulus + self.eps22_plastic)


def uniaxial_segments(material, eps_ends):
    """Drive the probe-style segments; return analytic and probe results."""
    tracker = UniaxialTracker(material)
    tracker.eps22 = 0.0
    state = MaterialState.initial()
    sigmas, kappas, results = [], [], []
    for eps_end in eps_ends:
        eps11_before, eps22_before = tracker.eps11, tracker.eps22
        dkappa = tracker.advance(eps_end)
        tracker.eps11 = eps_end
        tracker.kappa += 0.0  # bookkeeping in strain_vector_end
        strain_end = tracker.strain_vector_end(dkappa)
        increment = np.array([eps_end - eps11_before,
                              tracker.eps22 - eps22_before,
                              tracker.eps22 - eps22_before, 0.0, 0.0, 0.0])
        result = update_small_strain(material, increment, state)
        state = result.state
        sigmas.append(tracker.sigma)
        kappas.append(tracker.kappa)
        results.append(result)
    return np.array(sigmas), np.array(kappas), results


EPS_Y = MAT.yield_stress / MAT.young_modulus


def test_j1_uniaxial_segments():
    sigmas, kappas, results = uniaxial_segments(
        MAT, [2.0 * EPS_Y, 0.0, -3.0 * EPS_Y, 3.0 * EPS_Y])
    probe_sigma = np.array([r.stress[0] for r in results])
    probe_kappa = np.array([r.state.equivalent_plastic_strain for r in results])
    assert np.max(np.abs(probe_sigma - sigmas)) / MAT.yield_stress <= 1e-12
    assert np.max(np.abs(probe_kappa - kappas)) <= 1e-12 * max(
        np.max(np.abs(kappas)), 1e-300)
    plastic = [r for r in results if r.regime == "plastic"]
    assert max(abs(r.yield_value) for r in plastic) / MAT.yield_stress <= 1e-12
    # uniaxial stress state: lateral stresses stay zero (frozen 1e-12)
    assert max(float(np.max(np.abs(r.stress[1:3]))) for r in results) \
        / MAT.yield_stress <= 1e-12


def test_j1_reverse_yield_isotropic_signature():
    _, _, results = uniaxial_segments(MAT, [2.0 * EPS_Y])
    state = results[0].state
    radius = MAT.flow_strength(state.equivalent_plastic_strain)
    # Elastic move along the uniaxial path (lateral strain -nu*d) landing
    # exactly on the reverse yield surface: f = 0 there; the reverse radius
    # is sy + H*kappa (no Bauschinger shift).
    d = -(radius + state.stress[0]) / MAT.young_modulus
    increment = np.array([d, -MAT.poisson_ratio * d, -MAT.poisson_ratio * d,
                          0.0, 0.0, 0.0])
    at_surface = update_small_strain(MAT, increment, state)
    assert at_surface.regime == "elastic"
    assert abs(at_surface.yield_value) / MAT.yield_stress <= 1e-12
    assert at_surface.stress[0] == pytest.approx(-radius, rel=1e-12)


def test_j1_work_dissipation_identity():
    _, _, results = uniaxial_segments(
        MAT, [2.0 * EPS_Y, 0.0, -3.0 * EPS_Y, 3.0 * EPS_Y])
    work = sum(r.plastic_work for r in results)
    shear = MAT.shear_modulus
    dissipation = sum(
        MAT.yield_stress * r.delta_lambda
        + 0.5 * (3.0 * shear + MAT.hardening_modulus) * r.delta_lambda ** 2
        for r in results)
    stored = 0.5 * MAT.hardening_modulus \
        * results[-1].state.equivalent_plastic_strain ** 2
    assert work >= 0.0 and dissipation >= 0.0
    assert abs(work - (dissipation + stored)) <= 1e-12 * max(abs(work), 1e-300)


def test_j1h_perfect_plasticity_plateau():
    sigmas, kappas, results = uniaxial_segments(
        PERFECT, [3.0 * EPS_Y, 6.0 * EPS_Y, 9.0 * EPS_Y])
    assert max(abs(r.stress[0] - PERFECT.yield_stress) for r in results) \
        / PERFECT.yield_stress <= 1e-12
    expected = (9.0 - 1.0) * EPS_Y  # eps_p = eps - sigma/E on the plateau
    assert abs(results[-1].state.equivalent_plastic_strain - expected) \
        / expected <= 1e-12


@pytest.mark.parametrize("seed,t_rel", [(3, 1.4), (3, 2.5), (3, 5.0),
                                        (17, 1.4), (17, 2.5), (17, 5.0),
                                        (91, 1.4), (91, 2.5), (91, 5.0)])
def test_j1p_proportional_radial_paths(seed, t_rel):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=6)
    direction[3:] *= 0.5
    c_mat = MAT.elastic_matrix
    scale = von_mises(c_mat @ direction)
    increment = t_rel * MAT.yield_stress / scale * direction
    result = update_small_strain(MAT, increment, MaterialState.initial())
    assert result.regime == "plastic"
    q_tr = von_mises(c_mat @ increment)
    expected = MAT.yield_stress + MAT.hardening_modulus * (
        q_tr - MAT.yield_stress) / (3.0 * MAT.shear_modulus
                                    + MAT.hardening_modulus)
    assert abs(von_mises(result.stress) - expected) / MAT.yield_stress <= 1e-12


def test_j1p_invariants_normality_and_incompressibility():
    rng = np.random.default_rng(42)
    increment = 3.0 * EPS_Y * rng.normal(size=6)
    result = update_small_strain(MAT, increment, MaterialState.initial())
    assert result.regime == "plastic"
    delta = result.delta_lambda
    trial = MAT.elastic_matrix @ increment
    s_tr = deviator(trial)
    q_tr = von_mises(trial)
    delta_plastic = result.state.plastic_strain
    # associativity: d_eps_p = 1.5 * dlambda * s_tr / q_tr (frozen 1e-12)
    assert np.max(np.abs(delta_plastic[:3]
                         - 1.5 * delta * s_tr[:3] / q_tr)) <= 1e-12 * delta
    assert np.max(np.abs(delta_plastic[3:]
                         - 3.0 * delta * s_tr[3:] / q_tr)) <= 1e-12 * delta
    # plastic incompressibility: the trial pressure is carried unchanged
    assert result.stress[:3].sum() / 3.0 == pytest.approx(
        trial[:3].sum() / 3.0, rel=1e-12, abs=1e-12 * MAT.yield_stress)
    # normalization: d kappa = d lambda exactly
    tensor = (delta_plastic[:3] @ delta_plastic[:3]
              + 0.5 * delta_plastic[3:] @ delta_plastic[3:])
    assert np.sqrt(2.0 / 3.0 * tensor) == pytest.approx(delta, rel=1e-12)


# ---------------------------------------------------------------------------
# j2: consistent tangent vs central finite differences of the update map
# ---------------------------------------------------------------------------

def fd_tangent_gaps(material, seed):
    rng = np.random.default_rng(seed)
    strain_scale = material.yield_stress / material.young_modulus
    base = 4.0 * strain_scale * rng.normal(size=6)
    state = update_small_strain(material, base,
                                MaterialState.initial()).state
    increment = 1.0 * strain_scale * rng.normal(size=6)
    anchor = update_small_strain(material, increment, state)
    assert anchor.regime == "plastic"
    tangent = anchor.tangent
    gaps = []
    for h in np.array([1e-3, 1e-4, 1e-5, 1e-6]) * strain_scale:
        fd = np.zeros((6, 6))
        for column in range(6):
            plus, minus = increment.copy(), increment.copy()
            plus[column] += h
            minus[column] -= h
            fd[:, column] = (update_small_strain(material, plus, state).stress
                             - update_small_strain(
                                 material, minus, state).stress) / (2.0 * h)
        gaps.append(float(np.max(np.abs(fd - tangent))
                          / np.max(np.abs(tangent))))
    return anchor, tangent, gaps


def test_j2_tangent_finite_differences():
    anchor, tangent, gaps = fd_tangent_gaps(MAT, 5)
    assert gaps[1] <= 1e-9  # h = 1e-4 (frozen, measured 7.8e-11)
    assert gaps[3] <= 1e-8  # h = 1e-6 (frozen, measured 8.3e-10)
    assert np.max(np.abs(tangent - tangent.T)) / np.max(np.abs(tangent)) \
        <= 1e-12


def test_j2_tangent_perfect_plasticity():
    _, _, gaps = fd_tangent_gaps(PERFECT, 7)
    assert min(gaps) <= 1e-9


def test_j2_elastic_branch_tangent_is_exact():
    rng = np.random.default_rng(6)
    increment = 0.3 * EPS_Y * rng.normal(size=6)
    result = update_small_strain(MAT, increment, MaterialState.initial())
    assert result.regime == "elastic"
    assert np.max(np.abs(result.tangent - MAT.elastic_matrix)) == 0.0


def test_j2_loading_slopes():
    anchor, tangent, _ = fd_tangent_gaps(MAT, 5)
    n_hat = deviator(anchor.stress) / von_mises(anchor.stress)
    shear = MAT.shear_modulus
    assert quadratic(tangent, n_hat) == pytest.approx(
        (4.0 * shear / 3.0) * MAT.hardening_modulus
        / (3.0 * shear + MAT.hardening_modulus), rel=1e-9)
    assert quadratic(MAT.elastic_matrix, n_hat) == pytest.approx(
        4.0 * shear / 3.0, rel=1e-9)


def test_j2e_elastic_limit_continuity():
    rng = np.random.default_rng(11)
    c_mat = MAT.elastic_matrix
    strain_scale = EPS_Y
    direction = rng.normal(size=6)
    scale = von_mises(c_mat @ direction)
    preloaded = update_small_strain(
        MAT, 1.8 * MAT.yield_stress / scale * direction,
        MaterialState.initial())
    state = preloaded.state
    surface = state.stress
    # elastic unload along -n_hat to 70% of the surface radius
    n_hat = deviator(surface) / von_mises(surface)
    unload = np.zeros(6)
    trial = surface
    for _ in range(200):
        if von_mises(trial) <= 0.7 * von_mises(surface):
            break
        unload -= 0.01 * strain_scale * direction
        trial = state.stress + c_mat @ unload
    interior = update_small_strain(MAT, unload, state)
    assert interior.regime == "elastic"
    assert interior.state.equivalent_plastic_strain > 0.0
    inc_direction = rng.normal(size=6)
    rate = c_mat @ inc_direction
    yield_now = MAT.flow_strength(interior.state.equivalent_plastic_strain)

    def f_of(t):
        return von_mises(interior.state.stress + t * rate) - yield_now

    low, high = 0.0, 6.0 * strain_scale
    for _ in range(100):
        mid = 0.5 * (low + high)
        if f_of(mid) < 0.0:
            low = mid
        else:
            high = mid
    t_star = 0.5 * (low + high)
    delta = 1e-7 * strain_scale
    below = update_small_strain(MAT, (t_star - delta) * inc_direction,
                                interior.state)
    above = update_small_strain(MAT, (t_star + delta) * inc_direction,
                                interior.state)
    assert below.regime == "elastic" and above.regime == "plastic"
    difference = float(np.max(np.abs(above.stress - below.stress)))
    mean_slope = float(np.max(np.abs(0.5 * (below.tangent + above.tangent)
                                      @ inc_direction)))
    assert abs(difference / (2.0 * delta) / mean_slope - 1.0) <= 1e-3
    n_hat = deviator(interior.state.stress + t_star * rate)
    n_hat /= von_mises(interior.state.stress + t_star * rate)
    shear = MAT.shear_modulus
    assert quadratic(below.tangent, n_hat) == pytest.approx(
        4.0 * shear / 3.0, rel=1e-9)
    assert quadratic(above.tangent, n_hat) == pytest.approx(
        (4.0 * shear / 3.0) * MAT.hardening_modulus
        / (3.0 * shear + MAT.hardening_modulus), rel=1e-9)


# ---------------------------------------------------------------------------
# j3: state contract (immutability, fresh objects, no cross-aliasing)
# ---------------------------------------------------------------------------

def test_j3_state_contract():
    rng = np.random.default_rng(23)
    state = update_small_strain(MAT, 3.0 * EPS_Y * rng.normal(size=6),
                                MaterialState.initial()).state
    plastic_before = state.plastic_strain.copy()
    kappa_before = state.equivalent_plastic_strain
    stress_before = state.stress.copy()
    increment = 2.0 * EPS_Y * rng.normal(size=6)
    result = update_small_strain(MAT, increment, state)
    assert np.array_equal(state.plastic_strain, plastic_before)
    assert state.equivalent_plastic_strain == kappa_before
    assert np.array_equal(state.stress, stress_before)
    assert result.state is not state
    assert result.state.plastic_strain is not state.plastic_strain
    other = update_small_strain(MAT, -increment, state).state
    assert result.state.plastic_strain is not other.plastic_strain
    # committed states are read-only
    with pytest.raises(ValueError):
        result.state.plastic_strain[0] = 1.0


def test_j3_initial_state_read_only():
    state = MaterialState.initial()
    with pytest.raises(ValueError):
        state.stress[0] = 1.0
    with pytest.raises(AttributeError):
        state.equivalent_plastic_strain = 1.0


# ---------------------------------------------------------------------------
# e-level parity: the public Gauss operators are the stiffness operators
# ---------------------------------------------------------------------------

def _cube_coordinates():
    return (np.array([
        [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
    ]) + 1.0) / 2.0


def test_hex8_operator_parity_with_stiffness():
    coordinates = _cube_coordinates()
    d_matrix = isotropic_d(MAT.young_modulus, MAT.poisson_ratio)
    operators = hex8_gauss_strain_operators(coordinates)
    assembled = np.zeros((24, 24))
    for b, det in operators:
        assembled += det * (b.T @ d_matrix @ b)
    assert np.array_equal(assembled, hex8_stiffness(coordinates, d_matrix))


def test_hex8_operator_order_and_count():
    coordinates = _cube_coordinates()
    operators = hex8_gauss_strain_operators(coordinates)
    assert len(operators) == 8
    translation = np.tile(np.array([0.3, -0.7, 1.1]), 8)
    for b, _ in operators:
        # the shape-derivative sum is zero mathematically; measure the
        # rounding residue instead of demanding exact zeros
        assert np.max(np.abs(b @ translation)) <= 1e-15


def test_update_returns_material_update():
    result = update_small_strain(MAT, np.zeros(6), MaterialState.initial())
    assert isinstance(result, MaterialUpdate)
    assert result.regime == "elastic"
    assert result.delta_lambda == 0.0
    assert result.plastic_work == 0.0
    # the virgin state sits at f = -sigma_y (inside the surface)
    assert result.yield_value == pytest.approx(-MAT.yield_stress)
