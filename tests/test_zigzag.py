"""ANF-031: the zig-zag element, schema 1.15 and the strip battery.

The reference is a clean-room derivation (design record D43-7; the private
research line's solver-defect lesson is a stated input, not reused code):
the two-dimensional (x, z) elasticity strip with the y direction eliminated
analytically (sigma_y = 0 caliber) — the same one-dimensional problem a
one-element-wide, v-free strip of the zig-zag element converges to.  The
per-layer exponential-matrix modal solution carries its own physical gates
(SPEC C3): the imposed face and interface conditions hold to rounding, the
central-difference equilibrium residual stays far below 1e-6 at the thick
end (at a/h = 100 the amplitudes reach ~1e5, so the same difference check
sits on its roundoff floor near 1e-4), and the Clapeyron identity closes
with positive external work.

The battery (SPEC C5) spans the four cross-ply layups [0/90/0] and
[0/90/90/0] (the palindromic pair), [0/90/90] (non-palindromic) and [0/90]
(two-layer minimum) over a/h in {4, 10, 20, 50, 100} at nx = 64, through
the internal entry with hand-built normalized inputs (the schema 1.8/1.9
fixture convention): the strip ends fix w on both x-end columns plus the
minimal in-plane mount, and the loads are the consistent nodal w-loads of
q(x) = q0 sin(pi x / a) in closed form.

The frozen thresholds (owner, 2026-12-21) bind the thick domain (SPEC
C1/C2): tau profile shape L2 <= 12% at a/h = 4 for the palindromic pair
(measured 10.71/8.81%; the research modal-side margin was 9.79/7.44%),
w_hat <= 5% for the palindromic pair across the grid (measured worst
3.52%), and the recovered sigma_z <= 2% at a/h = 4 (measured 0.90/0.61%).
The sigma_z recovery integrates dtau/dx from the central difference across
the two element centres flanking x = a/2 — a within-element difference
would lose the curvature term (bilinear w gives d^2w/dx^2 = 0 inside one
element).  The thin-end tau errors grow large (24% at a/h = 20, 479% at
a/h = 100): the transverse shear is a small difference of two large terms
and the bilinear w-interpolation slope error pollutes it.  That is a
documented family limitation, not a gate — the thresholds bind the thick
domain, exactly as frozen.

The frozen vector table (SPEC C4) records every battery cell at nx = 64
and is asserted against the measured literals at a relative 1e-6 — the
recovery chain amplifies rounding differences across BLAS builds (the
solve diverges ~1e-11, the recovered-sigma_z fields reach ~2e-8 across
runners), so one machine's bitwise reproducibility is asserted by the
deterministic double run instead.
The same conventions carry the remaining C4 anchors: dense and sparse paths agree,
the refinement chain is Rayleigh-Ritz (the strain energy rises monotonically
toward the reference energy from below, 0 violations), and every battery
case closes Clapeyron against an independently rebuilt load vector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf.laminates import _laminate_from
from anf.model import (
    ModelValidationError,
    canonical_laminated_plate_zz_input_hash,
    canonical_laminated_plate_zz_modal_input_hash,
    validate_laminated_plate_zz_model,
    validate_laminated_plate_zz_modal_model
)
from anf.structures import StructureSolveError
from anf.zigzag import (
    _SIGNS_X,
    PlateZigZagModalResult,
    PlateZigZagResult,
    ZigZagLayout,
    ZigZagModalSolveError,
    ZZField,
    _solve_zigzag,
    _solve_zigzag_modal,
    recover_zz_field,
    solve_laminated_plate_zigzag,
    solve_laminated_plate_zigzag_modal,
    transverse_shear_profile,
    zigzag_element,
    zigzag_element_mass
)

ROOT = Path(__file__).resolve().parent.parent

# --- the clean-room material: the classic benchmark constants (E2 = 1) ------
E1, E2, E3 = 25.0, 1.0, 1.0
G12, G13, G23 = 0.5, 0.5, 0.2
NU12, NU13, NU23 = 0.25, 0.25, 0.25
Q0 = 1.0
H = 1.0
STRIP_LY = 1.0
Z_GRID = np.linspace(-0.5, 0.5, 401)
BATTERY_NX = 64

LAYUPS = {"010": (0.0, 90.0), "0100": (0.0, 90.0, 0.0),
          "01090": (0.0, 90.0, 90.0), "010900": (0.0, 90.0, 90.0, 0.0)}
AOH = (4.0, 10.0, 20.0, 50.0, 100.0)
PALINDROMIC = ("0100", "010900")


def _ortho_c():
    """3D orthotropic stiffness in material axes (1, 2, 3), textbook form."""
    nu21 = NU12 * E2 / E1
    nu31 = NU13 * E3 / E1
    nu32 = NU23 * E3 / E2
    delta = (1.0 - NU12 * nu21 - NU23 * nu32 - nu31 * NU13
             - 2.0 * nu21 * nu32 * NU13)
    c = np.zeros((6, 6))
    c[0, 0] = E1 * (1.0 - NU23 * nu32) / delta
    c[0, 1] = E1 * (nu21 + nu31 * NU23) / delta
    c[0, 2] = E1 * (nu31 + nu21 * nu32) / delta
    c[1, 1] = E2 * (1.0 - NU13 * nu31) / delta
    c[1, 2] = E2 * (nu32 - NU12 * nu31) / delta
    c[2, 2] = E3 * (1.0 - NU12 * nu21) / delta
    c[3, 3] = G23
    c[4, 4] = G13
    c[5, 5] = G12
    return 0.5 * (c + c.T)


def _strip_constants(angle):
    """Per-layer (Cxx, Czz, Cxz, Gxz) of the y-eliminated strip caliber."""
    c = _ortho_c()
    if angle == 0.0:            # material axes: 1 -> x, 2 -> y, 3 -> z
        cxx, cxy, cxz = c[0, 0], c[0, 1], c[0, 2]
        cyy, czy, czz, g = c[1, 1], c[2, 1], c[2, 2], c[4, 4]
    else:                       # material axes: 1 -> y, 2 -> x, 3 -> z
        cxx, cxy, cxz = c[1, 1], c[1, 0], c[1, 2]
        cyy, czy, czz, g = c[0, 0], c[2, 0], c[2, 2], c[3, 3]
    # eliminate sigma_y on (x, z): C~ij = Cij - Ciy Cyj / Cyy
    return (cxx - cxy ** 2 / cyy, czz - czy ** 2 / cyy,
            cxz - cxy * czy / cyy, g)


class _StripReference:
    """Clean-room (x, z) strip: per-layer exponential-matrix modal solution.

    u = U(z) cos(lam x), w = W(z) sin(lam x); the loaded face z = -h/2 takes
    tau = 0 and the sigma_z amplitude -q0 (the traction pushes +z), the top
    face is traction-free, and interfaces carry displacement and traction
    continuity.  Physical gates: the imposed-condition residual, a
    central-difference equilibrium residual strictly inside each layer, and
    a positive Clapeyron closure integrated per layer with Gauss quadrature.
    """

    def __init__(self, angles, a, h, q0=Q0):
        from scipy.linalg import expm          # guaranteed by the callers' skips
        self.a, self.h, self.q0 = a, h, q0
        self.lam = math.pi / a
        self.n = len(angles)
        self.levels = np.linspace(-h / 2.0, h / 2.0, self.n + 1)
        self.constants = [_strip_constants(angle) for angle in angles]
        n, nunk = self.n, 4 * self.n
        matrix = np.zeros((nunk, nunk))
        rhs = np.zeros(nunk)
        row = 0

        def flux_row(k, state):
            """(tau, sigma_z) amplitudes of a 4 x nunk state block."""
            _, czz, cxz, g = self._block(k)
            u, w, du, dw = state
            return (g * (du + self.lam * w),
                    -self.lam * cxz * u + czz * dw)

        def block_rows(k):
            base = np.zeros((4, nunk))
            base[:, 4 * k:4 * k + 4] = np.eye(4)
            return base

        propagator = [expm(self._a(k) * (self.levels[k + 1] - self.levels[k]))
                      for k in range(n)]
        # loaded face z = -h/2
        tau, sig = flux_row(0, block_rows(0))
        matrix[row] = tau
        row += 1
        matrix[row] = sig
        rhs[row] = -q0
        row += 1
        # interfaces: u and w continuous; tau and sigma_z continuous
        for k in range(n - 1):
            top = propagator[k] @ block_rows(k)
            nxt = block_rows(k + 1)
            matrix[row] = top[0] - nxt[0]
            row += 1
            matrix[row] = top[1] - nxt[1]
            row += 1
            tau_k, sig_k = flux_row(k, top)
            tau_n, sig_n = flux_row(k + 1, nxt)
            matrix[row] = tau_k - tau_n
            row += 1
            matrix[row] = sig_k - sig_n
            row += 1
        # free face z = +h/2
        tau, sig = flux_row(n - 1, propagator[n - 1] @ block_rows(n - 1))
        matrix[row] = tau
        row += 1
        matrix[row] = sig
        row += 1
        assert row == nunk
        self.coefficients = np.linalg.solve(matrix, rhs)
        self._matrix = matrix
        self._rhs = rhs

    def _block(self, k):
        cxx, czz, cxz, g = self.constants[k]
        return cxx, czz, cxz, g

    def _a(self, k):
        """d/dz (U, W, U', W')^T = A y with the physical equilibrium rows."""
        cxx, czz, cxz, g = self._block(k)
        matrix = np.zeros((4, 4))
        matrix[0, 2] = 1.0
        matrix[1, 3] = 1.0
        matrix[2, 0] = self.lam ** 2 * cxx / g
        matrix[2, 3] = -self.lam * (cxz + g) / g
        matrix[3, 1] = self.lam ** 2 * g / czz
        matrix[3, 2] = self.lam * (cxz + g) / czz
        return matrix

    def modal(self, z):
        """(k, (U, W, U', W')) of the layer containing z, from its bottom."""
        from scipy.linalg import expm          # guaranteed by the callers' skips
        step = self.h / self.n
        k = min(max(int(math.floor((z + self.h / 2.0) / step)), 0), self.n - 1)
        y = (expm(self._a(k) * (z - self.levels[k]))
             @ self.coefficients[4 * k:4 * k + 4])
        return k, tuple(float(v) for v in y)

    def fields(self, x, z):
        """Physical fields u, w, sigma_x, sigma_z, tau_xz at one (x, z)."""
        k, (u, w, du, dw) = self.modal(z)
        cxx, czz, cxz, g = self._block(k)
        lam = self.lam
        return dict(
            u=u * math.cos(lam * x),
            w=w * math.sin(lam * x),
            sigma_x=(-lam * cxx * u + cxz * dw) * math.sin(lam * x),
            sigma_z=(-lam * cxz * u + czz * dw) * math.sin(lam * x),
            tau_xz=g * (du + lam * w) * math.cos(lam * x),
        )

    def system_residual(self):
        """Max |A c - b| of the imposed face and interface conditions."""
        return float(np.abs(self._matrix @ self.coefficients - self._rhs).max())

    def equilibrium_residual(self):
        """Worst normalized central-difference equilibrium residual.

        Strictly inside each layer (the flux derivatives jump at the
        interfaces), the amplitudes satisfy tau' + lam sigma_x = 0 and
        sigma_z' - lam tau = 0.
        """
        worst = 0.0
        step = self.h / self.n
        for k in range(self.n):
            lower = self.levels[k]
            for fraction in (0.3, 0.5, 0.7):
                z = lower + step * fraction
                dz = 1.0e-6 * self.h
                _, (up0, wp0, dup0, dwp0) = self.modal(z)

                def flux_pair(zz):
                    kk, (u, w, du, dw) = self.modal(zz)
                    return (self._block(kk)[3] * (du + self.lam * w),
                            -self.lam * self._block(kk)[2] * u
                            + self._block(kk)[1] * dw)

                tau_p, sig_p = flux_pair(z + dz)
                tau_m, sig_m = flux_pair(z - dz)
                dtau = (tau_p - tau_m) / (2.0 * dz)
                dsig = (sig_p - sig_m) / (2.0 * dz)
                cxx, czz, cxz, g = self._block(k)
                sigma_x = -self.lam * cxx * up0 + cxz * dwp0
                tau = g * (dup0 + self.lam * wp0)
                worst = max(
                    worst,
                    abs(dtau + self.lam * sigma_x) / abs(self.lam * sigma_x),
                    abs(dsig - self.lam * tau) / abs(self.lam * tau))
        return worst

    def clapeyron(self):
        """(external work, 2 U, |2U - work| / work) of the modal solution."""
        nodes, weights = np.polynomial.legendre.leggauss(512)
        total = 0.0
        for k in range(self.n):
            lower, upper = self.levels[k], self.levels[k + 1]
            centre, span = (lower + upper) / 2.0, (upper - lower) / 2.0
            cxx, czz, cxz, g = self._block(k)
            lam = self.lam
            for zeta, weight in zip(nodes, weights):
                _, (u, w, du, dw) = self.modal(centre + span * zeta)
                sigma_x = -lam * cxx * u + cxz * dw
                sigma_z = -lam * cxz * u + czz * dw
                tau = g * (du + lam * w)
                total += weight * span * (sigma_x * (-lam * u) + sigma_z * dw
                                          + tau * (du + lam * w))
        energy = self.a / 4.0 * total
        face_w = self.modal(-self.h / 2.0)[1][1]
        work = self.q0 * face_w * self.a / 2.0
        return work, 2.0 * energy, abs(2.0 * energy - work) / abs(work)


# --- the battery fixtures (hand-built normalized inputs) -------------------

def _battery_material(angles):
    """Normalized laminate material: equal plies, benchmark constants."""
    ply_t = H / len(angles)

    def ply(angle):
        return {"angle_deg": angle, "thickness": ply_t,
                "material": {"kind": "orthotropic",
                              "young_modulus_1": E1, "young_modulus_2": E2,
                              "poisson_ratio_12": NU12,
                              "shear_modulus_12": G12},
                "transverse_shear_13": G13, "transverse_shear_23": G23}
    return {"kind": "laminate", "plies": [ply(angle) for angle in angles]}


def _strip_supports(nx):
    """SS strip ends (w = 0 on both x-end columns) + the minimal in-plane mount."""
    return {"bending": None, "inplane_mount": "prescribed_only",
            "prescribed": {
                "0": {"ux0": 0.0, "uy0": 0.0, "w": 0.0},
                str(nx): {"uy0": 0.0, "w": 0.0},
                str(nx + 1): {"w": 0.0},
                str(2 * nx + 1): {"w": 0.0},
            }}


def _sin_loads(nx, a, ly=STRIP_LY, q0=Q0):
    """Consistent nodal w-loads of q(x) = q0 sin(pi x / a) on an ny = 1 strip."""
    lam = math.pi / a
    width = a / nx
    forces = np.zeros(2 * (nx + 1))

    def element_integrals(x0, x1):
        total = (math.cos(lam * x0) - math.cos(lam * x1)) / lam
        x_sin = ((math.sin(lam * x1) - math.sin(lam * x0)) / lam ** 2
                 - (x1 * math.cos(lam * x1) - x0 * math.cos(lam * x0)) / lam)
        return (x1 * total - x_sin) / width, (x_sin - x0 * total) / width

    scale = q0 * ly / 2.0
    for element in range(nx):
        x0, x1 = element * width, (element + 1) * width
        left, right = element_integrals(x0, x1)
        forces[element] += scale * left
        forces[element + 1] += scale * right
        forces[(nx + 1) + element] += scale * left
        forces[(nx + 1) + element + 1] += scale * right
    assert abs(forces.sum() - q0 * ly * 2.0 * a / math.pi) <= 1e-9 * q0 * ly * a
    return {"nodal": {str(node): [0.0, 0.0, float(forces[node])]
                      for node in range(2 * (nx + 1)) if forces[node] != 0.0},
            "pressure": 0.0}


def _battery_case(angles, aoh, nx, q0=Q0):
    """Solve one battery cell through the internal entry plus its reference."""
    a = aoh * H
    parameters = {"lx": a, "ly": STRIP_LY, "nx": nx, "ny": 1,
                  "material": _battery_material(angles), "orientation": None}
    result = _solve_zigzag(parameters, _strip_supports(nx), _sin_loads(nx, a))
    reference = _StripReference(angles, a, H, q0)
    return result, reference


def _cell_metrics(result, reference, angles, aoh, nx, q0=Q0):
    """(w_hat fem, w_hat ref, w error, tau error, sigma_z recovery error)."""
    a = aoh * H
    layout = result.mesh
    laminate = _laminate_from(_battery_material(angles))
    per_node, layout_side = layout.per_node, layout.side
    node = nx // 2
    w_fem = result.displacement[per_node * node + 2 * layout_side]
    w_ref = reference.fields(a / 2.0, 0.0)["w"]
    normalize = 100.0 * E2 * H ** 3 / (q0 * a ** 4)
    w_hat_fem, w_hat_ref = normalize * w_fem, normalize * w_ref
    w_err = abs(w_hat_fem - w_hat_ref) / abs(w_hat_ref)

    tau_fem = transverse_shear_profile(layout, result.displacement, laminate,
                                       a / 4.0, Z_GRID)
    tau_ref = np.array([reference.fields(a / 4.0, z)["tau_xz"] for z in Z_GRID])
    tau_err = float(np.linalg.norm(tau_fem - tau_ref)
                    / np.linalg.norm(tau_ref))

    # sigma_z recovery at x = a/2: sigma_z(z) = -q0 - int_{-h/2}^{z} dtau/dx dz.
    # dtau/dx comes from the central difference across the two element
    # centres flanking a/2: a within-element difference would lose the
    # curvature term (bilinear w gives d^2w/dx^2 = 0 inside one element).
    width = a / nx
    tau_plus = transverse_shear_profile(
        layout, result.displacement, laminate, a / 2.0 + width / 2.0, Z_GRID)
    tau_minus = transverse_shear_profile(
        layout, result.displacement, laminate, a / 2.0 - width / 2.0, Z_GRID)
    dtau_dx = (tau_plus - tau_minus) / width
    integral = np.concatenate(
        ([0.0], np.cumsum(0.5 * (dtau_dx[1:] + dtau_dx[:-1]) * np.diff(Z_GRID))))
    sig_fem = -q0 - integral
    sig_ref = np.array([reference.fields(a / 2.0, z)["sigma_z"] for z in Z_GRID])
    sig_err = float(np.linalg.norm(sig_fem - sig_ref) / np.linalg.norm(sig_ref))
    return w_hat_fem, w_hat_ref, w_err, tau_err, sig_err


FROZEN = {  # measured 2026-12-22, nx = 64, z-grid 401 points, this machine
    ("0100", 4.0): (2.89668033877198, 2.8903813543263635,
                    0.002179291821194566, 0.10707534067881583,
                    0.008959441398336924),
    ("0100", 10.0): (0.9333631210866119, 0.9310934785871977,
                     0.002437609704729168, 0.09391360376438046,
                     0.002017935609798021),
    ("0100", 20.0): (0.617312310209476, 0.6162180104970143,
                     0.001775832081861827, 0.2399825284847673,
                     0.0009625584831914154),
    ("0100", 50.0): (0.5224864817654633, 0.5257812328264253,
                     0.006266391524190604, 1.2656800906780397,
                     0.0019305631817281965),
    ("0100", 100.0): (0.4947325643950098, 0.5127746298189206,
                      0.03518517565949422, 4.792211384714451,
                      0.007014816506886657),
    ("010900", 4.0): (3.3489135836826076, 3.3389704303005354,
                      0.002977909984419126, 0.08808584192199606,
                      0.006077544738574556),
    ("010900", 10.0): (1.0369920763812706, 1.0351111795950962,
                       0.0018170963885348647, 0.09745128522790451,
                       0.004171533822166906),
    ("010900", 20.0): (0.6790788672131063, 0.6780842382953148,
                       0.0014668220578197204, 0.24121729209587303,
                       0.004055801556774409),
    ("010900", 50.0): (0.5730245079201615, 0.5765352918934872,
                       0.006089451977511066, 1.2613551165191175,
                       0.004064957019529249),
    ("010900", 100.0): (0.5429554427231873, 0.5619693976705601,
                        0.03383450242342062, 4.778907152001818,
                        0.007348901228415046),
    ("01090", 4.0): (6.436639455063293, 6.344307534081461,
                     0.014553506507341751, 0.19553632324880693,
                     0.02084982232962818),
    ("01090", 10.0): (4.387795135971833, 4.269489214101834,
                      0.027709619567427873, 0.3544429478247718,
                      0.019254195304280203),
    ("01090", 20.0): (4.064385276900345, 3.966657247121674,
                      0.024637376937365972, 1.1817923444436063,
                      0.018931896113472447),
    ("01090", 50.0): (3.794377341141257, 3.8815509383510305,
                      0.022458444728489603, 6.863072571873285,
                      0.01932360773616227),
    ("01090", 100.0): (3.2374851064873624, 3.86938152209555,
                        0.1633068261684286, 23.435037109135433,
                        0.027566562324829638),
    ("010", 4.0): (4.649097035282616, 4.691880717044903,
                   0.00911866356850461, 0.25071591193071535,
                   0.04597135529589811),
    ("010", 10.0): (2.943292661296263, 2.920292354424696,
                    0.00787602886290406, 0.3429590475929628,
                    0.05263621975920312),
    ("010", 20.0): (2.6842806204278333, 2.659758490088836,
                    0.00921968307663095, 0.8443266112694175,
                    0.05427676062334192),
    ("010", 50.0): (2.5205418076115715, 2.5864274836366987,
                    0.02547362199093527, 4.716299085898933,
                    0.05563771098088679),
    ("010", 100.0): (2.2212836073855455, 2.5759376459232315,
                     0.13767958983750006, 16.606083806040374,
                     0.06134561123754239),
}


@pytest.fixture(scope="module")
def battery():
    """Metrics of the full battery grid: twenty cells at nx = 64."""
    pytest.importorskip("scipy.linalg")
    table = {}
    for label in LAYUPS:
        for aoh in AOH:
            result, reference = _battery_case(LAYUPS[label], aoh, BATTERY_NX)
            table[(label, aoh)] = _cell_metrics(
                result, reference, LAYUPS[label], aoh, BATTERY_NX)
            assert result.relative_residual <= 1e-8
            assert result.strain_energy > 0.0
    return table


# --- C3: the reference's own physical gates ----------------------------------

@pytest.mark.parametrize("label", LAYUPS)
def test_reference_physical_gates_thick(label):
    pytest.importorskip("scipy.linalg")
    reference = _StripReference(LAYUPS[label], 4.0 * H, H, Q0)
    assert reference.system_residual() <= 1e-8
    assert reference.equilibrium_residual() <= 1e-6
    work, two_u, closure = reference.clapeyron()
    assert work > 0.0
    assert closure <= 1e-10


def test_reference_physical_gates_thin_noise_floor():
    """At a/h = 100 the amplitudes reach ~1e5 and the difference check
    lands on its roundoff floor (~1e-4 of the term scale); the imposed
    conditions and the Clapeyron closure stay at rounding level."""
    pytest.importorskip("scipy.linalg")
    reference = _StripReference(LAYUPS["0100"], 100.0 * H, H, Q0)
    assert reference.system_residual() <= 1e-8
    assert reference.equilibrium_residual() <= 1e-3
    work, two_u, closure = reference.clapeyron()
    assert work > 0.0
    assert closure <= 1e-10


# --- the layout and the element ----------------------------------------------

def _test_layout():
    return ZigZagLayout(lx=4.0, ly=1.0, nx=8, ny=1, thickness=1.0,
                        ply_count=3, origin=(0.0, 0.0, 0.0),
                        e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0),
                        e3=(0.0, 0.0, 1.0))


def test_layout_dof_names_and_counts():
    layout = _test_layout()
    assert layout.per_node == 13
    assert layout.side == 6
    assert layout.node_count == 18
    assert layout.dof_count == 18 * 13
    assert layout.dof_names() == (
        "ux0", "ux1", "ux2", "ux3", "cx1", "cx2",
        "uy0", "uy1", "uy2", "uy3", "cy1", "cy2", "w")
    assert layout.dof_labels()[13 * 5 + 12] == "node5/w"
    assert layout.dof_labels()[13 * 0 + 0] == "node0/ux0"


def test_basis_hats_peak_at_one_and_stay_continuous():
    layout = _test_layout()
    # hats of the interior interfaces z_1 = -h/6 and z_2 = +h/6 (n = 3)
    assert layout.basis_value(4, 0, -1.0 / 6.0) == pytest.approx(1.0)
    assert layout.basis_value(4, 1, -1.0 / 6.0) == pytest.approx(1.0)
    assert layout.basis_value(5, 1, 1.0 / 6.0) == pytest.approx(1.0)
    assert layout.basis_value(5, 2, 1.0 / 6.0) == pytest.approx(1.0)
    # absent layers evaluate to exactly zero
    assert layout.basis_value(4, 2, -1.0 / 6.0) == 0.0
    assert layout.basis_value(5, 0, 1.0 / 6.0) == 0.0
    # the global powers stay themselves inside every layer
    for layer in range(3):
        for power in range(4):
            assert layout.basis_value(power, layer, 0.25) == pytest.approx(0.25 ** power)


def test_element_stiffness_is_symmetric():
    laminate = _laminate_from(_battery_material(LAYUPS["010900"]))
    element = zigzag_element(0.0625, 1.0, laminate)
    assert float(np.max(np.abs(element - element.T))
                / np.linalg.norm(element, "fro")) <= 1e-12


def test_element_carries_exactly_six_rigid_modes():
    laminate = _laminate_from(_battery_material(LAYUPS["010900"]))
    element = zigzag_element(0.0625, 1.0, laminate)
    eigenvalues = np.linalg.eigvalsh(element)
    scale = float(np.max(np.abs(eigenvalues)))
    # ux0/uy0 translations, the in-plane rotation about z, the w translation
    # and the two 3D rotations about x and y (ux = k z, w = -k x and the
    # y mirror are exactly representable and shear-free in this kinematics)
    assert np.count_nonzero(np.abs(eigenvalues) <= 1e-9 * scale) == 6


# --- C1/C2: the frozen thresholds bind the thick domain ----------------------

def test_c1_tau_profile_shape_threshold(battery):
    """tau profile shape L2 <= 12% at a/h = 4, both palindromic layups."""
    for label in PALINDROMIC:
        assert battery[(label, 4.0)][3] <= 0.12


def test_c2_w_hat_threshold(battery):
    """w_hat <= 5% for the palindromic pair across the whole grid."""
    for label in PALINDROMIC:
        for aoh in AOH:
            assert battery[(label, aoh)][2] <= 0.05


def test_c2_recovered_sigma_z_threshold(battery):
    """Recovered sigma_z L2 <= 2% at a/h = 4, both palindromic layups."""
    for label in PALINDROMIC:
        assert battery[(label, 4.0)][4] <= 0.02


# --- C4/C5: the frozen vector table and battery membership --------------------

def test_battery_frozen_vectors_and_double_run(battery):
    """The frozen table of all twenty cells at nx = 64.

    The literals are this battery's measured values; the comparison runs
    at a relative 1e-6 because the recovery chain amplifies rounding
    differences across BLAS builds — the observed cross-runner divergence
    of the recovered-sigma_z fields reaches ~2e-8 relative (the solve
    itself diverges ~1e-11).  Six pinned significant digits sit far below
    any meaningful change, the thresholds carry the acceptance semantics,
    and one machine's bitwise reproducibility is asserted separately by
    the deterministic double run.  The table includes the non-palindromic
    [0/90/90] and two-layer [0/90] cells (SPEC C5 membership) with their
    measured thin-end values (the documented family limitation above).
    """
    assert set(battery) == set(FROZEN)
    for case, expected in FROZEN.items():
        for got, want in zip(battery[case], expected):
            assert got == pytest.approx(want, rel=1e-6)


def test_battery_is_deterministic_double_run():
    """A second run of one cell reproduces the displacement bitwise."""
    pytest.importorskip("scipy.linalg")
    first, _ = _battery_case(LAYUPS["0100"], 4.0, BATTERY_NX)
    second, _ = _battery_case(LAYUPS["0100"], 4.0, BATTERY_NX)
    assert np.array_equal(first.displacement, second.displacement)
    assert first.strain_energy == second.strain_energy


def test_a3_convergence_chain_monotone_and_rr_bounded():
    """Nested uniform refinement is Rayleigh-Ritz: the strain energy rises
    monotonically toward the reference from below (0 violations)."""
    pytest.importorskip("scipy.linalg")
    reference = _StripReference(LAYUPS["0100"], 4.0 * H, H, Q0)
    work, two_u, _ = reference.clapeyron()
    exact_energy = two_u / 2.0
    energies = []
    for nx in (8, 16, 32, 64):
        result, _ = _battery_case(LAYUPS["0100"], 4.0, nx)
        energies.append(result.strain_energy)
    assert all(energies[i] < energies[i + 1] for i in range(len(energies) - 1))
    assert all(energy <= exact_energy for energy in energies)


@pytest.mark.parametrize(("label", "aoh"), [
    ("0100", 4.0), ("010900", 10.0), ("01090", 20.0), ("010", 100.0)])
def test_c4_per_case_clapeyron_closes(label, aoh):
    """|2U - W| / W <= 1e-10 with W rebuilt from the loads declaration."""
    pytest.importorskip("scipy.linalg")
    result, _ = _battery_case(LAYUPS[label], aoh, BATTERY_NX)
    loads = _sin_loads(BATTERY_NX, aoh * H)
    per_node, side = result.mesh.per_node, result.mesh.side
    force = np.zeros(result.mesh.dof_count)
    for key, vector in loads["nodal"].items():
        node = int(key)
        force[per_node * node] += vector[0]
        force[per_node * node + side] += vector[1]
        force[per_node * node + 2 * side] += vector[2]
    work = float(result.displacement @ force)
    assert abs(2.0 * result.strain_energy - work) / abs(work) <= 1e-10


def test_c4_dense_and_sparse_paths_agree():
    pytest.importorskip("scipy.sparse")
    from anf.backends.scipy import SparseSolve

    dense, _ = _battery_case(LAYUPS["0100"], 10.0, 32)
    parameters = {"lx": 10.0 * H, "ly": STRIP_LY, "nx": 32, "ny": 1,
                  "material": _battery_material(LAYUPS["0100"]),
                  "orientation": None}
    sparse = _solve_zigzag(parameters, _strip_supports(32),
                           _sin_loads(32, 10.0 * H), sparse=SparseSolve())
    # two different factorization paths (dense LAPACK vs sparse SuperLU) of
    # the same system, compared at displacement amplitudes of order ten
    amplitude = float(np.max(np.abs(dense.displacement)))
    assert np.max(np.abs(dense.displacement
                          - sparse.displacement)) <= 1e-9 * amplitude
    assert sparse.relative_residual <= 1e-8
    assert abs(dense.strain_energy - sparse.strain_energy) <= 1e-10 * abs(
        dense.strain_energy)


# --- schema 1.15: the declaration envelope ------------------------------------

def _zigzag_document():
    """A valid schema 1.15 declaration: a [0/90/0] plate under pressure."""
    ply = {"material": {"kind": "orthotropic", "young_modulus_1": 25.0e9,
                        "young_modulus_2": 1.0e9, "poisson_ratio_12": 0.25,
                        "shear_modulus_12": 0.5e9},
           "transverse_shear_13": 0.5e9, "transverse_shear_23": 0.2e9}
    return {
        "schema_version": "1.15",
        "problem_type": "laminated_plate_zz",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {
            "lx": 0.4, "ly": 0.3, "nx": 4, "ny": 3,
            "material": {"kind": "laminate", "plies": [
                dict(ply, angle_deg=0, thickness=0.004),
                dict(ply, angle_deg=90, thickness=0.004),
                dict(ply, angle_deg=0, thickness=0.004)]},
            "orientation": {"origin": [0.0, 0.0, 0.0],
                            "e1": [1.0, 0.0, 0.0], "e2": [0.0, 1.0, 0.0]},
        },
        "supports": {"bending": "hard_simply_supported",
                      "inplane_mount": "minimal"},
        "loads": {"pressure": 1.0e3},
        "analysis": {"type": "static"},
    }


def test_schema_round_trip_solve_and_contract():
    doc = _zigzag_document()
    result = solve_laminated_plate_zigzag(doc)
    assert isinstance(result, PlateZigZagResult)
    assert result.relative_residual <= 1e-8
    assert result.strain_energy > 0.0
    assert result.mesh.dof_count == 20 * 13      # (nx+1)(ny+1) x (2n+7), n = 3
    assert result.ply_angles_deg == (0.0, 90.0, 0.0)
    assert result.verification_status == "solved_unverified"
    assert result.dof_labels[13 * 9 + 12] == "node9/w"
    assert result.element_ply_stresses.shape == (12, 3, 2, 3)
    assert result.element_ply_stresses_material_axes.shape == (12, 3, 2, 3)
    assert result.element_ply_transverse_shear.shape == (12, 3, 2, 2)
    # global force balance: reactions + applied pressure resultant = 0
    reactions = result.reactions.reshape(-1, result.mesh.per_node)
    per_node = result.mesh.per_node
    side = result.mesh.side
    total = np.array([reactions[:, 0].sum(),
                      reactions[:, side].sum(),
                      reactions[:, 2 * side].sum()])
    applied = np.array([0.0, 0.0, 1.0e3 * 0.4 * 0.3])
    assert np.linalg.norm(total + applied) <= 1e-10 * float(np.linalg.norm(applied))


def test_public_and_internal_entries_agree_and_hash_identically():
    doc = _zigzag_document()
    public = solve_laminated_plate_zigzag(doc)
    spec = validate_laminated_plate_zz_model(doc)
    internal = _solve_zigzag(spec.model, spec.supports, spec.loads)
    assert internal.input_hash == public.input_hash
    assert internal.input_hash == canonical_laminated_plate_zz_input_hash(spec)
    assert np.array_equal(internal.displacement, public.displacement)


# --- PR C: recover_zz_field / ZZField -------------------------------------------

def test_recover_zz_field_contract_and_default_grid():
    """The ZZField contract: shapes, the default z grid, levels and angles."""
    result = solve_laminated_plate_zigzag(_zigzag_document())
    field = recover_zz_field(result, x=0.2)
    assert isinstance(field, ZZField)
    assert field.x == 0.2
    # default grid: 201 uniform points across the laminate thickness
    assert len(field.z_values) == 201
    half = result.laminate.thickness / 2.0
    assert field.z_values[0] == pytest.approx(-half)
    assert field.z_values[-1] == pytest.approx(half)
    # n + 1 interface levels bottom-to-top and the per-ply orientations
    assert len(field.levels) == 4
    assert field.levels[0] == pytest.approx(-half)
    assert field.levels[-1] == pytest.approx(half)
    assert field.ply_angles_deg == (0.0, 90.0, 0.0)
    for name in ("tau_xz", "sigma_x", "sigma_z"):
        assert getattr(field, name).shape == field.z_values.shape
    # the top face is the traction-free anchor of the sigma_z recovery
    assert field.sigma_z[-1] == pytest.approx(0.0)
    # the tau profile is the transverse_shear_profile contract
    expected = transverse_shear_profile(result.mesh, result.displacement,
                                        result.laminate, 0.2, field.z_values)
    assert np.array_equal(field.tau_xz, expected)
    # the grid is validated, not silently reshaped
    with pytest.raises(ValueError):
        recover_zz_field(result, x=0.2, z_values=[half])
    with pytest.raises(ValueError):
        recover_zz_field(result, x=0.2, z_values=half)


@pytest.mark.parametrize("ny", [2, 3])
def test_recover_zz_field_pressure_closure(ny):
    """The top-anchored sigma_z closes on the applied pressure at the bottom.

    The schema 1.15 pressure convention applies the uniform load on the
    bottom face along +e3 and leaves the top face traction-free; the
    recovery integrates the transverse shear divergence down from that
    free top face, so the bottom-face value closes on minus the applied
    pressure.  Both row parities run: ny = 2 puts the centre line on a row
    edge (the x-side evaluation takes the row-above edge values, the
    y-side difference straddles the centre line), ny = 3 puts it on the
    centre of the centre row.  A nx = 32 variant of the round-trip
    declaration: the closure rides on the symmetric differences of the
    flanking element centres.
    """
    doc = _zigzag_document()
    doc["model"]["nx"] = 32
    doc["model"]["ny"] = ny
    pressure = doc["loads"]["pressure"]
    result = solve_laminated_plate_zigzag(doc)
    half = result.laminate.thickness / 2.0
    field = recover_zz_field(result, x=0.2,
                             z_values=np.linspace(-half, half, 401))
    assert field.sigma_z[-1] == pytest.approx(0.0)
    assert field.sigma_z[0] == pytest.approx(-pressure, rel=5e-2)


def test_recover_zz_field_matches_strip_reference():
    """The public recovery against the clean-room reference, [0/90/0] a/h=4.

    The battery measures its own in-test recovery with the same frozen
    thresholds: tau <= 12% at a/4 (battery 10.71%), recovered sigma_z <= 2%
    at a/2 (battery 0.90%).  The public top-anchored sigma_z profile
    differs from the battery's bottom-anchored one only by the closure
    constant of the same integral, and the bottom value closes on the
    applied load amplitude -q0 sin(pi x/a) = -q0 at x = a/2.
    """
    pytest.importorskip("scipy.linalg")
    result, reference = _battery_case(LAYUPS["0100"], 4.0, BATTERY_NX)
    a = 4.0 * H
    field = recover_zz_field(result, x=a / 2.0, z_values=Z_GRID)
    tau_ref = np.array([reference.fields(a / 4.0, z)["tau_xz"] for z in Z_GRID])
    tau_fem = recover_zz_field(result, x=a / 4.0, z_values=Z_GRID).tau_xz
    assert (np.linalg.norm(tau_fem - tau_ref) / np.linalg.norm(tau_ref)) <= 0.12
    sig_ref = np.array([reference.fields(a / 2.0, z)["sigma_z"] for z in Z_GRID])
    assert (np.linalg.norm(field.sigma_z - sig_ref)
            / np.linalg.norm(sig_ref)) <= 0.02
    assert field.sigma_z[0] == pytest.approx(-Q0, rel=5e-2)


def test_recover_zz_field_sigma_x_agrees_with_element_centre_recovery():
    """sigma_x at the ply surfaces of an element centre equals its stresses.

    At the centre of element (i = 2, j = 1) the ZZField sigma_x at every
    ply's lower surface (and at the top face) reproduces that element's
    element_ply_stresses[..., 0]: the same constitutive recovery through a
    different code path (the element centre evaluates with xi = eta = 0
    constants, the profile computes the same derivatives from the
    interpolated shape functions).  The upper surfaces of interior plies
    sit on shared interfaces where the recovery's layer convention (the
    layer containing z; an exact interface value belongs to the ply above)
    crosses layers, so the comparison pairs the lower surfaces — whose
    layer is unambiguous — plus the top face.
    """
    result = solve_laminated_plate_zigzag(_zigzag_document())
    layout = result.mesh
    element = layout.ny // 2 * layout.nx + 2          # centre row, i = 2
    width = layout.lx / layout.nx
    x = (2 + 0.5) * width                            # that element's centre
    levels = list(result.laminate.levels())
    surfaces = np.array([levels[k][1] for k in range(layout.ply_count)]
                        + [levels[-1][2]])
    field = recover_zz_field(result, x=x, z_values=surfaces)
    expected = np.append(result.element_ply_stresses[element, :, 0, 0],
                         result.element_ply_stresses[element, -1, 1, 0])
    assert np.allclose(field.sigma_x, expected, rtol=1e-12, atol=1e-14)


# --- C5: the failure codes (the family convention) ---------------------------

@pytest.mark.parametrize("label,mutate,code,path", [
    ("invalid_angle_45",
     lambda d: d["model"]["material"]["plies"][0].update(angle_deg=45.0),
     "invalid_angle", "/model/material/plies/0/angle_deg"),
    ("one_ply_below_count",
     lambda d: d["model"]["material"].update(
         plies=d["model"]["material"]["plies"][:1]),
     "layer_count", "/model/material/plies"),
    ("nine_plies_over_cap",
     lambda d: d["model"]["material"].update(
         plies=[dict(d["model"]["material"]["plies"][0])] * 9),
     "layer_count", "/model/material/plies"),
    ("ny_zero_strip_row",
     lambda d: d["model"].update(ny=0),
     "invalid_value", "/model/ny"),
    ("nx_one",
     lambda d: d["model"].update(nx=1),
     "invalid_value", "/model/nx"),
    ("mesh_over_dof_cap",
     lambda d: d["model"].update(nx=64, ny=10),
     "size_limit", "/model"),
    ("unequal_thicknesses",
     lambda d: d["model"]["material"]["plies"][0].update(thickness=0.005),
     "invalid_value", "/model/material/plies"),
    ("pattern_prescribed_overlap",
     lambda d: d["supports"].update(prescribed={"0": {"w": 0.5}}),
     "invalid_value", "/supports/prescribed/0/w"),
    ("unknown_dof_name",
     lambda d: d["supports"].update(prescribed={"1": {"ux4": 0.5}}),
     "unsupported_constraint", "/supports/prescribed/1/ux4"),
])
def test_negative_battery(label, mutate, code, path):
    doc = _zigzag_document()
    mutate(doc)
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_model(doc)
    assert info.value.code == code, label
    assert info.value.path == path, label


def test_unsupported_pattern_is_singular():
    doc = _zigzag_document()
    doc["supports"] = {"bending": "hard_simply_supported",
                       "inplane_mount": "prescribed_only", "prescribed": {}}
    with pytest.raises(StructureSolveError) as info:
        solve_laminated_plate_zigzag(doc)
    assert info.value.code == "unstable_or_ill_conditioned"


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.15.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github" / "workflows" / "release-files.json"
    if not (schema_path.exists() and manifest_path.exists()
            and inventory_path.exists()):
        pytest.skip("schemas and the packaging inventory ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.15"
    assert schema["properties"]["problem_type"]["const"] == "laminated_plate_zz"
    assert set(schema["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads",
        "analysis"}
    assert "include schemas/model-v1.15.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.15.json" in inventory["source_distribution"]
    assert "tests/test_zigzag.py" in inventory["source_distribution"]
    assert "anf/zigzag.py" in inventory["package"]


def test_internal_entry_rejects_conflicting_prescriptions():
    parameters = {"lx": 1.0, "ly": 1.0, "nx": 4, "ny": 2,
                  "material": _battery_material(LAYUPS["010"]),
                  "orientation": None}
    with pytest.raises(ModelValidationError) as info:
        _solve_zigzag(
            parameters,
            {"bending": "hard_simply_supported", "inplane_mount": "minimal",
             "prescribed": {"0": {"w": 0.5}}},
            {"nodal": {}, "pressure": 0.0})
    assert info.value.code == "invalid_value"

# ============================================================================
# --- ANF-032 (D45): free vibrations of the zig-zag strip, schema 1.16 -------
# ============================================================================
#
# The modal battery keeps the static battery's calibre (equal plies, E2 = 1,
# rho = 1 per ply, h = 1, ny = 1 strip, the SS strip-end w mounts plus the
# minimal in-plane mount) and adds the consistent mass element
# zigzag_element_mass — the companion assembly of zigzag_element on the same
# Gauss skeleton.  The clean-room reference extends the static strip to
# elastodynamics: the per-layer first-order system y' = A(w^2) y carries the
# inertia in the two C-quotient diagonals, both faces are traction-free and
# the natural frequencies are the roots of det M(w^2) = 0 (an LU-determinant
# sign scan on a log grid plus brentq).  The strip of infinite extent keeps
# eps_y = 0 (plane strain, the Pagano caliber); the battery layups are the
# two palindromic stacks — the modal membrane coupling of asymmetric stacks
# cannot be isolated under pin mounts (out of scope; docs/modal.md).
#
# Frozen determinism (design record D45-7): cross-platform CI compares with
# rel-1e-6 tolerance literals (LAPACK eigh/det roots differ across platforms
# below that); one machine's bitwise reproducibility is asserted by the
# deterministic double run.

MODAL_NX = {"0100": 91, "010900": 79}
MODAL_Z_GRID = np.linspace(-0.5, 0.5, 41)


def _strain_constants(angle):
    """Per-layer (Cxx, Czz, Cxz, Gxz) of the plane-strain strip caliber.

    The y-invariant strip of infinite extent carries eps_y = 0 (plane
    strain), so the (sigma_x, sigma_z) block holds the direct rotated C
    entries — the static battery's sigma_y-eliminated block belongs to its
    free transverse node rows, a different relaxation.  The stiffness is
    the closed-form battery C of the frozen D45 baselines: the coupling
    entries set on one triangle and symmetrized (the convention the 031
    static reference and the D45 research machine share), with the C23
    closed form nu32 + nu12 nu31 (verified against the numerical inverse
    of the compliance matrix; the 031 static reference's _ortho_c carries
    the nu32 - nu12 nu31 variant — a shipped, frozen surface this block
    does not touch).
    """
    nu21 = NU12 * E2 / E1
    nu31 = NU13 * E3 / E1
    nu32 = NU23 * E3 / E2
    delta = (1.0 - NU12 * nu21 - NU23 * nu32 - nu31 * NU13
             - 2.0 * nu21 * nu32 * NU13)
    c = np.zeros((6, 6))
    c[0, 0] = E1 * (1.0 - NU23 * nu32) / delta
    c[0, 1] = E1 * (nu21 + nu31 * NU23) / delta
    c[0, 2] = E1 * (nu31 + nu21 * nu32) / delta
    c[1, 1] = E2 * (1.0 - NU13 * nu31) / delta
    c[1, 2] = E2 * (nu32 + NU12 * nu31) / delta
    c[2, 2] = E3 * (1.0 - NU12 * nu21) / delta
    c[3, 3] = G23
    c[4, 4] = G13
    c[5, 5] = G12
    c = 0.5 * (c + c.T)
    if angle == 0.0:            # material axes: 1 -> x, 2 -> y, 3 -> z
        return c[0, 0], c[2, 2], c[0, 2], c[4, 4]
    return c[1, 1], c[2, 2], c[1, 2], c[3, 3]


class _StripModalReference:
    """Clean-room free-vibration (x, z) strip: per-layer A(w^2) system.

    u = U(z) cos(lam x) e^{iwt}, w = W(z) sin(lam x) e^{iwt}, lam = pi/a;
    y = (U, W, U', W')^T with

        A[2,0] = (lam^2 Cxx - rho w^2)/Gxz    A[3,1] = (lam^2 Gxz - rho w^2)/Czz
        A[2,3] = -lam (Cxz + Gxz)/Gxz          A[3,2] = lam (Cxz + Gxz)/Czz

    (w^2 = 0 recovers the static propagator entry for entry).  Both faces
    carry tau = 0 and sigma_z = 0, the interfaces continuity of u, w, tau,
    sigma_z: a homogeneous 4n x 4n system whose determinant vanishes at the
    natural frequencies.  Physical gates: the imposed-condition residual, a
    central-difference dynamic-equilibrium residual with the inertia terms,
    the Rayleigh identity w^2 = int(sig:eps)/int(rho |v|^2) (the full
    integral — no factored shortcut), and the cross-mode mass
    orthogonality.  The root bracket keeps the thickness-shear/stretch
    families (they scale with h, not a) at every a/h: max(40 w_EB, 5).
    """

    def __init__(self, angles, a, h, rho=1.0):
        from scipy.linalg import expm    # guaranteed by the callers' skips
        self.a, self.h = a, h
        self.lam = math.pi / a
        self.n = len(angles)
        self.rho = [rho] * self.n if isinstance(rho, float) else list(rho)
        self.levels = np.linspace(-h / 2.0, h / 2.0, self.n + 1)
        self.constants = [_strain_constants(angle) for angle in angles]
        self._expm = expm

    def _a_of(self, k, w2):
        cxx, czz, cxz, g = self.constants[k]
        lam = self.lam
        matrix = np.zeros((4, 4))
        matrix[0, 2] = 1.0
        matrix[1, 3] = 1.0
        matrix[2, 0] = (lam ** 2 * cxx - self.rho[k] * w2) / g
        matrix[2, 3] = -lam * (cxz + g) / g
        matrix[3, 1] = (lam ** 2 * g - self.rho[k] * w2) / czz
        matrix[3, 2] = lam * (cxz + g) / czz
        return matrix

    def _fluxes(self, k, y):
        cxx, czz, cxz, g = self.constants[k]
        u, w, du, dw = y
        return g * (du + self.lam * w), -self.lam * cxz * u + czz * dw

    def system(self, w2):
        """The homogeneous 4n x 4n condition matrix at w^2."""
        n, nunk = self.n, 4 * self.n
        matrix = np.zeros((nunk, nunk))
        identity = np.eye(nunk)
        row = 0

        def put(vector):
            nonlocal row
            matrix[row] = vector
            row += 1

        def bottom(k):
            block = np.zeros((4, nunk))
            block[:, 4 * k:4 * k + 4] = np.eye(4)
            return block

        tau, sig = self._fluxes(0, bottom(0))
        put(tau)
        put(sig)
        for k in range(n - 1):
            top = self._expm(self._a_of(k, w2)
                             * (self.levels[k + 1] - self.levels[k])) @ bottom(k)
            nxt = bottom(k + 1)
            put(top[0] - nxt[0])
            put(top[1] - nxt[1])
            tau_k, sig_k = self._fluxes(k, top)
            tau_n, sig_n = self._fluxes(k + 1, nxt)
            put(tau_k - tau_n)
            put(sig_k - sig_n)
        top = self._expm(self._a_of(n - 1, w2)
                         * (self.levels[n] - self.levels[n - 1])) @ bottom(n - 1)
        tau, sig = self._fluxes(n - 1, top)
        put(tau)
        put(sig)
        assert row == nunk
        return matrix

    def _eb_estimate(self):
        """Euler-Bernoulli strip estimate on the sigma_z = 0 plate modulus."""
        lam = self.lam
        bending = sum((cxx - cxz ** 2 / czz) * (zt ** 3 - zb ** 3) / 3.0
                      for (cxx, czz, cxz, _), (zb, zt)
                      in zip(self.constants, self._layer_rows()))
        mass = sum(self.rho[k] * (zt - zb)
                   for k, (zb, zt) in enumerate(self._layer_rows()))
        return lam ** 2 * float(np.sqrt(bending / mass))

    def _layer_rows(self):
        return [(float(self.levels[k]), float(self.levels[k + 1]))
                for k in range(self.n)]

    def frequencies(self, n_modes=3):
        """First n_modes natural frequencies (rad/s) + the EB scale estimate."""
        from scipy.optimize import brentq
        w_eb = self._eb_estimate()
        grid = np.geomspace(w_eb / 20.0, max(w_eb * 40.0, 5.0), 1200)

        def characteristic(w):
            return float(np.linalg.det(self.system(w ** 2)))

        values = [characteristic(w) for w in grid]
        roots = []
        for i in np.where(np.sign(values[:-1]) * np.sign(values[1:]) < 0)[0]:
            root = brentq(characteristic, grid[i], grid[i + 1],
                          xtol=1e-13, rtol=1e-13)
            if not roots or abs(root - roots[-1]) > 1e-7 * root:
                roots.append(float(root))
            if len(roots) == n_modes:
                break
        return roots, w_eb

    def mode(self, w):
        """Eigenmode coefficients at w (max |coefficient| = 1, W > 0 inside).

        The null vector of the condition matrix comes from the SVD; its
        normalization is the battery convention the frozen vectors were
        measured under (the largest coefficient in magnitude is one) —
        the z-profile closure divides by ||p_ref||, so the arbitrary SVD
        scale has to be pinned, not absorbed.
        """
        matrix = self.system(w ** 2)
        coefficients = np.linalg.svd(matrix)[2][-1]
        coefficients = coefficients / np.max(np.abs(coefficients))
        if self._state(w, 0.0, coefficients)[1] < 0.0:
            coefficients = -coefficients
        return coefficients

    def _state(self, w, z, coefficients):
        k = 0
        for kk in range(self.n):
            if z <= self.levels[kk + 1] + 1e-12:
                k = kk
                break
        return self._expm(self._a_of(k, w ** 2) * (z - self.levels[k])) @ \
            coefficients[4 * k:4 * k + 4]

    def fields(self, w, coefficients, x, z):
        """Physical amplitudes u, w, sigma_x, sigma_z, tau_xz at (x, z)."""
        u, w, du, dw = self._state(w, z, coefficients)
        cxx, czz, cxz, g = self.constants[self._layer_of(z)]
        lam = self.lam
        return dict(u=u * math.cos(lam * x), w=w * math.sin(lam * x),
                    sigma_x=(-lam * cxx * u + cxz * dw) * math.sin(lam * x),
                    sigma_z=(-lam * cxz * u + czz * dw) * math.sin(lam * x),
                    tau_xz=g * (du + lam * w) * math.cos(lam * x))

    def _layer_of(self, z):
        k = 0
        for kk in range(self.n):
            if z <= self.levels[kk + 1] + 1e-12:
                k = kk
                break
        return k

    def condition_residual(self, w, coefficients):
        """Max |M c| of the imposed face and interface conditions."""
        return float(np.max(np.abs(self.system(w ** 2) @ coefficients)))

    def equilibrium_residual(self, w, coefficients):
        """Worst raw central-difference dynamic-equilibrium residual.

        Strictly inside each layer at interior fractions of the layer
        (the flux derivatives jump at the interfaces — a spot on an
        interface would carry the kink, not the physics),
        d(tau)/dz + d(sigma_x)/dx + rho w^2 u = 0 and
        d(sigma_z)/dz + d(tau)/dx + rho w^2 w = 0, on the max-|c| = 1
        amplitude convention of :meth:`mode` (raw residual levels, no
        local normalization — the U profile crosses zero and a local
        scale would divide by nothing).
        """
        worst = 0.0
        dz = 1e-6 * self.h
        dx = 1e-6 * self.a
        step = self.h / self.n
        spots = [(self.a / 4.0, self.levels[k] + step * fraction)
                 for k in range(self.n) for fraction in (0.3, 0.5, 0.7)]
        for xq, zq in spots:
            at = self.fields(w, coefficients, xq, zq)
            tau_p, sig_p = self._flux_pair(w, coefficients, xq, zq + dz)
            tau_m, sig_m = self._flux_pair(w, coefficients, xq, zq - dz)
            sx_p = self.fields(w, coefficients, xq + dx, zq)["sigma_x"]
            sx_m = self.fields(w, coefficients, xq - dx, zq)["sigma_x"]
            tx_p = self.fields(w, coefficients, xq + dx, zq)["tau_xz"]
            tx_m = self.fields(w, coefficients, xq - dx, zq)["tau_xz"]
            rho = self.rho[self._layer_of(zq)]
            first = ((tau_p - tau_m) / (2.0 * dz) + (sx_p - sx_m) / (2.0 * dx)
                     + rho * w ** 2 * at["u"])
            second = ((sig_p - sig_m) / (2.0 * dz) + (tx_p - tx_m) / (2.0 * dx)
                      + rho * w ** 2 * at["w"])
            worst = max(worst, abs(first), abs(second))
        return worst

    def _flux_pair(self, w, coefficients, x, z):
        """(tau_xz, sigma_z) amplitudes at one point (the z-flux pair)."""
        near = self.fields(w, coefficients, x, z)
        return near["tau_xz"], near["sigma_z"]

    def rayleigh(self, w, coefficients):
        """(w^2_rayleigh/w^2 - 1) from the full 2D energy identity."""
        nodes, weights = np.polynomial.legendre.leggauss(64)
        energy = 0.0
        mass = 0.0
        for k in range(self.n):
            lower, upper = float(self.levels[k]), float(self.levels[k + 1])
            centre, span = (lower + upper) / 2.0, (upper - lower) / 2.0
            cxx, czz, cxz, g = self.constants[k]
            lam = self.lam
            for zeta, weight in zip(nodes, weights):
                z = centre + span * zeta
                u, w_amp, du, dw = self._state(w, z, coefficients)
                sigma_x = -lam * cxx * u + cxz * dw
                sigma_z = -lam * cxz * u + czz * dw
                tau = g * (du + lam * w_amp)
                eps_x, eps_z, gamma = -lam * u, dw, du + lam * w_amp
                energy += weight * span * (sigma_x * eps_x + sigma_z * eps_z
                                           + tau * gamma)
                mass += weight * span * self.rho[k] * (u ** 2 + w_amp ** 2)
        energy *= self.a / 2.0        # int cos^2 = int sin^2 = a/2
        mass *= self.a / 2.0
        return float(energy / mass / w ** 2 - 1.0)

    def modal_mass(self, first, second):
        """m_ij = (a/2) int rho (U_i U_j + W_i W_j) dz on layer midpoints."""
        total = 0.0
        for k in range(self.n):
            lower, upper = float(self.levels[k]), float(self.levels[k + 1])
            nodes, weights = np.polynomial.legendre.leggauss(64)
            centre, span = (lower + upper) / 2.0, (upper - lower) / 2.0
            for zeta, weight in zip(nodes, weights):
                z = centre + span * zeta
                u1, w1, _, _ = self._state(first[0], z, first[1])
                u2, w2, _, _ = self._state(second[0], z, second[1])
                total += weight * span * self.rho[k] * (u1 * u2 + w1 * w2)
        return 0.5 * self.a * total

    def profile(self, w, coefficients, z_values):
        """(U(z), W(z)) amplitudes of one mode on a z grid."""
        u_values = []
        w_values = []
        for z in z_values:
            u, w_amp, _, _ = self._state(w, z, coefficients)
            u_values.append(u)
            w_values.append(w_amp)
        return np.asarray(u_values), np.asarray(w_values)


def _modal_material(angles, density=1.0):
    """Battery material with the per-ply density of the modal calibre."""
    material = _battery_material(angles)
    for ply in material["plies"]:
        ply["density"] = density
    return material


def _modal_case(angles, aoh, nx):
    """Solve one modal battery cell plus its clean-room reference."""
    a = aoh * H
    parameters = {"lx": a, "ly": STRIP_LY, "nx": nx, "ny": 1,
                  "material": _modal_material(angles), "orientation": None}
    result = _solve_zigzag_modal(parameters, _strip_supports(nx), 3)
    reference = _StripModalReference(angles, a, H)
    frequencies, w_eb = reference.frequencies(3)
    return result, reference, frequencies, w_eb


def _mode_ux_profile(result, x, z_values):
    """u_x(z) of the first returned mode at field coordinate x (centre line)."""
    layout = result.mesh
    per_node, side = layout.per_node, layout.side
    row = layout.ny // 2
    width = layout.lx / layout.nx
    column = min(max(int(math.floor(x / width)), 0), layout.nx - 1)
    nodes = layout.element_nodes(column, row)
    xi = 2.0 * (x - (column + 0.5) * width) / width
    shape = (1.0 + _SIGNS_X * xi) / 4.0
    mode = result.modes[:, 0]
    values = np.empty(len(z_values))
    for position, z in enumerate(z_values):
        layer = layout.layer_of(z)
        total = 0.0
        for node in range(4):
            base = per_node * nodes[node]
            for index in range(side):
                total += (shape[node] * mode[base + index]
                          * layout.basis_value(index, layer, z))
        values[position] = total
    return values


def _modal_cell_metrics(angles, aoh, nx):
    """Full frozen-vector metrics of one modal battery cell.

    (omega_ref[3], omega_fem[3], rel, spurious, residual max, profile
    closure, and the reference's own physical-gate levels: condition,
    FD equilibrium, Rayleigh identity, cross-mode mass orthogonality.)
    """
    result, reference, frequencies, _ = _modal_case(angles, aoh, nx)
    coefficients = [reference.mode(w) for w in frequencies]
    omega1 = float(result.omega_rad_s[0])
    rel = omega1 / frequencies[0] - 1.0
    u_ref, _ = reference.profile(frequencies[0], coefficients[0], MODAL_Z_GRID)
    lam = math.pi / (aoh * H)
    reference_profile = u_ref * math.cos(lam * (aoh * H) / 4.0)
    fem_profile = _mode_ux_profile(result, (aoh * H) / 4.0, MODAL_Z_GRID)
    alpha = float(fem_profile @ reference_profile) / float(
        reference_profile @ reference_profile)
    closure = float(np.linalg.norm(fem_profile - alpha * reference_profile)
                    / np.linalg.norm(reference_profile))
    pairs = [reference.modal_mass((frequencies[i], coefficients[i]),
                                  (frequencies[j], coefficients[j]))
             for i in range(3) for j in range(3)]
    diagonal = [pairs[i * 3 + i] for i in range(3)]
    return {
        "omega_ref": [float(w) for w in frequencies],
        "omega_fem": [float(w) for w in result.omega_rad_s],
        "rel": rel,
        "spurious": int(result.spurious_mode_count),
        "residual": float(result.residuals.max()),
        "profile": closure,
        "ref_condition": max(reference.condition_residual(w, c)
                             for w, c in zip(frequencies, coefficients)),
        "ref_fd": max(reference.equilibrium_residual(w, c)
                      for w, c in zip(frequencies, coefficients)),
        "ref_rayleigh": max(abs(reference.rayleigh(w, c))
                            for w, c in zip(frequencies, coefficients)),
        "ref_orth": max(abs(pairs[i * 3 + j]) / abs(diagonal[i])
                        for i in range(3) for j in range(3) if i != j),
    }

MODAL_FROZEN = {  # measured 2026-12-25, nx = 91/79, z-grid 41 points, this venv
    ("0100", 4.0): ([0.366145978534558, 2.704027718298075, 3.2906735716423694], [0.3667905148781385, 0.8528246983515124, 1.3639496334246084], 0.0017603261577805451, 3, 1.2205230743730097e-10, 0.017989018659191027, 1.6562272386888566e-14, 1.496305301884604e-10, 3.863576125695545e-14, 5.794394985216921e-14),
    ("0100", 10.0): ([0.10349312107629718, 1.270649781058507, 2.1871256705257207], [0.10336990181495845, 0.2759652870912333, 0.46048763962748024], -0.0011906033952526762, 3, 2.1404741121432574e-10, 0.000794890264272131, 5.208507236620363e-16, 4.1632714702480136e-11, 3.3306690738754696e-15, 1.0950474455439464e-15),
    ("0100", 20.0): ([0.03183347259248479, 0.6463320599259063, 1.7629978823667942], [0.03178308048208219, 0.1034353254983533, 0.18778788943091396], -0.0015829913075363633, 2, 5.585030173180646e-10, 0.00012091335350523492, 5.261416302637656e-15, 5.044295536826837e-11, 4.929390229335695e-14, 2.24249442983819e-15),
    ("0100", 50.0): ([0.005517685001466922, 0.2596982471182113, 1.6233574525740082], [0.005518720083272926, 0.02106494912648077, 0.04424936733572901], 0.00018759349359909194, 1, 3.092324636080597e-09, 1.266338995891015e-05, 2.5077325199046596e-15, 3.131911396891951e-11, 1.4588330543574557e-13, 5.765730047917274e-15),
    ("0100", 100.0): ([0.0013969898811963997, 0.12993115045046286, 1.6023591154830223], [0.0014075717490425164, 0.005562000861065801, 0.012271392018543574], 0.007574763417079522, 1, 2.5299084407785802e-08, 2.2573732216598377e-06, 2.4246284233836457e-15, 6.24861828946166e-11, 9.142686607788164e-13, 8.995530483923355e-15),
    ("010900", 4.0): ([0.34089522810242634, 2.150460782166839, 3.2745223747485914], [0.34123718849719076, 0.7800476411791577, 1.2485905827820054], 0.0010031246159352136, 3, 7.010913197465194e-11, 0.027428549852958353, 5.672545766444159e-16, 6.993250423192876e-11, 1.1102230246251565e-15, 1.9239593788000597e-15),
    ("010900", 10.0): ([0.09816634925815759, 1.0897162998533878, 2.027031059758345], [0.09808460488292373, 0.25844374453122304, 0.42610892985675164], -0.0008327127967130421, 3, 8.34171332790982e-10, 0.0031797248621730115, 2.1024848528838902e-15, 4.0637937459564455e-11, 8.881784197001252e-15, 9.86748620702833e-16),
    ("010900", 20.0): ([0.030346904671627664, 0.562703530350086, 1.6390437509921472], [0.030309167874762812, 0.09816474466777354, 0.17711395774551864], -0.0012435138698060344, 3, 4.181399309041834e-10, 0.0005484348117329779, 4.0889600733118314e-15, 1.599892440751205e-11, 6.272760089132134e-14, 4.039744421902428e-15),
    ("010900", 50.0): ([0.00526921482912735, 0.22702641315306582, 1.5100847326148052], [0.00527464057709517, 0.02011585894562533, 0.04219985116497265], 0.0010297071088898324, 1, 2.802826506923491e-09, 5.4913102602278095e-05, 5.575509672006707e-16, 1.7498225091117092e-11, 5.440092820663267e-14, 2.2770407835928132e-15),
    ("010900", 100.0): ([0.0013344415263380242, 0.11365092654558902, 1.4906455916408272], [0.0013483389360567206, 0.005327215885255485, 0.011750788717772019], 0.010414401413926022, 1, 2.8778029181424098e-08, 9.691074275324419e-06, 5.971514515507037e-16, 3.312050633752506e-11, 1.5898393712632242e-13, 6.061725782527409e-14),
}


MODAL_CELLS = [(label, aoh) for label in MODAL_NX for aoh in AOH]


@pytest.fixture(scope="module")
def modal_battery():
    """Full metrics of the modal battery grid: ten cells at the cap nx."""
    pytest.importorskip("scipy.linalg")
    return {key: _modal_cell_metrics(LAYUPS[key[0]], key[1], MODAL_NX[key[0]])
            for key in MODAL_CELLS}


@pytest.mark.parametrize(("label", "aoh"), MODAL_CELLS)
def test_modal_c1_omega1_closed_loop(label, aoh, modal_battery):
    """C1: omega_1 vs the 3D reference — 0.5% thick, 1.5% at a/h = 100."""
    cell = modal_battery[(label, aoh)]
    gate = 0.005 if aoh <= 50.0 else 0.015
    assert abs(cell["rel"]) <= gate


@pytest.mark.parametrize(("label", "aoh"), MODAL_CELLS)
def test_modal_c2_z_profile_closure(label, aoh, modal_battery):
    """C2: mode-shape z-profile closure (best-fit scale, x = a/4)."""
    cell = modal_battery[(label, aoh)]
    gate = 3e-2 if aoh == 4.0 else 5e-3
    assert cell["profile"] <= gate


@pytest.mark.parametrize(("label", "aoh"), [MODAL_CELLS[0], MODAL_CELLS[5]])
def test_modal_c3_ghost_separation(label, aoh, modal_battery):
    """C3: the returned modes carry a mass-weighted w kinetic share above 0.9.

    The ghost side of the separation (a leading prefix below 0.05) is
    asserted by the frozen spurious counts; here the returned side is
    recomputed from an independently scattered mass matrix.
    """
    pytest.importorskip("scipy.linalg")
    result, _, _, _ = _modal_case(LAYUPS[label], aoh, MODAL_NX[label])
    laminate = _laminate_from(_modal_material(LAYUPS[label]))
    layout = result.mesh
    per_node, side = layout.per_node, layout.side
    width = layout.lx / layout.nx
    element = zigzag_element(width, layout.ly / layout.ny, laminate)
    mass_element = zigzag_element_mass(width, layout.ly / layout.ny, laminate,
                                       (1.0,) * layout.ply_count)
    size = layout.dof_count
    mass = np.zeros((size, size))
    for nodes in layout.elements():
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        mass[np.ix_(dofs, dofs)] += mass_element
    w_mask = np.array([dof % per_node == 2 * side for dof in range(size)])
    for column in result.modes.T:
        share = float(column @ (mass * np.outer(w_mask, w_mask)) @ column) / \
            float(column @ mass @ column)
        assert share > 0.9


@pytest.mark.parametrize(("label", "aoh"), MODAL_CELLS)
def test_modal_c4_eigenpair_residuals(label, aoh, modal_battery):
    """C4: generalized eigenpair residuals (010 exact form), sectioned gates."""
    cell = modal_battery[(label, aoh)]
    gate = 2e-8 if aoh <= 20.0 else 2e-7
    assert cell["residual"] <= gate


@pytest.mark.parametrize(("label", "aoh"), MODAL_CELLS)
def test_modal_c5_reference_physical_gates(label, aoh, modal_battery):
    """C5: the clean-room reference's own physical gates."""
    cell = modal_battery[(label, aoh)]
    assert cell["ref_condition"] <= 1e-9
    assert cell["ref_fd"] <= 1e-8
    assert cell["ref_rayleigh"] <= 1e-5
    assert cell["ref_orth"] <= 1e-6


@pytest.mark.parametrize(("label", "aoh"), MODAL_CELLS)
def test_modal_frozen_vectors_rel_1e6(label, aoh, modal_battery):
    """Frozen vectors at the rel-1e-6 cross-platform tolerance.

    Only the eigenvalues (both sides, observed cross-LAPACK drift <= 5e-9
    against a 1e-6 tolerance) and the integer spurious counts are frozen
    comparisons.  Every derived-difference metric — the rel closure, the
    profile closure, the residuals, the reference gate levels — is
    roundoff-amplified on the thin cells (a ~1e-6-scale difference of
    O(1e-3)-scale frequencies amplifies ~5e-9 eigenvalue drift to ~3e-5
    relative; this PR's CI legs measured 1.2e-6 on Linux 3.12 and 2.7e-6
    on Windows 3.12 before the split) and stays under its acceptance gate
    (C1/C2/C4/C5) plus the same-machine bitwise double run.
    """
    frozen = MODAL_FROZEN[(label, aoh)]
    cell = modal_battery[(label, aoh)]
    for measured, target in zip(cell["omega_ref"], frozen[0]):
        assert measured == pytest.approx(target, rel=1e-6)
    for measured, target in zip(cell["omega_fem"], frozen[1]):
        assert measured == pytest.approx(target, rel=1e-6)
    assert cell["spurious"] == frozen[3]


def test_modal_battery_is_deterministic_double_run():
    """One machine's bitwise reproducibility: two solves agree bit for bit."""
    pytest.importorskip("scipy.linalg")
    first = _modal_cell_metrics(LAYUPS["0100"], 10.0, MODAL_NX["0100"])
    second = _modal_cell_metrics(LAYUPS["0100"], 10.0, MODAL_NX["0100"])
    assert first["omega_fem"] == second["omega_fem"]
    assert first["omega_ref"] == second["omega_ref"]
    assert first["residual"] == second["residual"]
    assert first["profile"] == second["profile"]


def test_modal_independent_small_assembly_agrees_bitwise():
    """The research machine's own defense, ported: an independently
    scattered (K, M) pair reproduces the solver's frequencies bitwise."""
    pytest.importorskip("scipy.linalg")
    from scipy.linalg import eigh as dense_eigh
    label, aoh, nx = "0100", 10.0, 8
    a = aoh * H
    result = _solve_zigzag_modal(
        {"lx": a, "ly": STRIP_LY, "nx": nx, "ny": 1,
         "material": _modal_material(LAYUPS[label]), "orientation": None},
        _strip_supports(nx), 3)
    laminate = _laminate_from(_modal_material(LAYUPS[label]))
    per_node = result.mesh.per_node
    width = a / nx
    stiffness = np.zeros((result.mesh.dof_count,) * 2)
    mass = np.zeros_like(stiffness)
    element = zigzag_element(width, STRIP_LY, laminate)
    mass_element = zigzag_element_mass(width, STRIP_LY, laminate,
                                       (1.0,) * result.mesh.ply_count)
    for nodes in result.mesh.elements():
        dofs = np.array([per_node * node + k
                         for node in nodes for k in range(per_node)])
        stiffness[np.ix_(dofs, dofs)] += element
        mass[np.ix_(dofs, dofs)] += mass_element
    names = result.mesh.dof_names()
    fixed = sorted({per_node * node + names.index(name)
                    for node, name in _zigzag_pairs(result.mesh, nx)})
    free = np.setdiff1d(np.arange(result.mesh.dof_count), fixed)
    eigenvalues, _ = dense_eigh(stiffness[np.ix_(free, free)],
                                mass[np.ix_(free, free)])
    # bitwise-identical matrices give an identical eigenspectrum; the
    # returned physical modes are members of it exactly
    omega = np.sqrt(np.sort(eigenvalues)[:15])
    for target in result.omega_rad_s:
        assert any(target == candidate for candidate in omega)


def _zigzag_pairs(layout, nx):
    """The battery's seven fixed (node, name) pairs (strip corner mounts)."""
    return ({(0, "ux0"), (0, "uy0"), (0, "w"),
             (nx, "uy0"), (nx, "w"), (nx + 1, "w"), (2 * nx + 1, "w")})


def _modal_document(**overrides):
    """A minimal valid schema 1.16 declaration for the contract tests."""
    document = {
        "schema_version": "1.16", "problem_type": "laminated_plate_zz",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": 4.0, "ly": 1.0, "nx": 8, "ny": 2,
                  "material": _modal_material(LAYUPS["0100"])},
        "supports": {"bending": "hard_simply_supported",
                     "inplane_mount": "minimal"},
        "loads": {},
        "analysis": {"type": "modal", "modes": 3},
    }
    document.update(overrides)
    return document


def test_modal_envelope_round_trip_and_contract():
    """Public entry, result contract and hash equality on one declaration."""
    pytest.importorskip("scipy.linalg")
    document = _modal_document()
    spec = validate_laminated_plate_zz_modal_model(document)
    assert spec.schema_version == "1.16"
    assert spec.analysis_type == "modal" and spec.modes == 3
    result = solve_laminated_plate_zigzag_modal(document)
    assert isinstance(result, PlateZigZagModalResult)
    assert result.mode_count == 3
    assert result.truncated is False
    assert result.input_hash == canonical_laminated_plate_zz_modal_input_hash(spec)
    assert result.dof_labels == result.mesh.dof_labels()
    assert result.dof_labels[0] == "node0/ux0"
    assert result.modes.shape == (len(result.dof_labels), 3)
    assert result.verification_status == "solved_unverified"
    np.testing.assert_allclose(result.frequencies_hz,
                               result.omega_rad_s / (2.0 * math.pi))
    assert result.versions and result.input_hash


def test_modal_default_modes_and_count():
    pytest.importorskip("scipy.linalg")
    result = solve_laminated_plate_zigzag_modal(_modal_document(
        analysis={"type": "modal"}))
    assert result.mode_count == 6      # the declaration default
    assert solve_laminated_plate_zigzag_modal(_modal_document(), count=1).mode_count == 1
    for bad in (0, 21, 2.5, "3"):
        with pytest.raises(ModelValidationError) as info:
            solve_laminated_plate_zigzag_modal(_modal_document(), count=bad)
        assert info.value.code == "invalid_value"


def test_modal_analysis_block_validation():
    base = _modal_document()
    for bad, code in (({"type": "static"}, "unsupported_analysis"),
                      ({"type": "modal", "modes": 0}, "invalid_value"),
                      ({"type": "modal", "modes": 21}, "invalid_value"),
                      ({"type": "modal", "extra": 1}, "unknown_field")):
        with pytest.raises(ModelValidationError) as info:
            validate_laminated_plate_zz_modal_model(_modal_document(analysis=bad))
        assert info.value.code == code
    assert base["analysis"]["modes"] == 3


def test_modal_rejects_loads_and_nonzero_prescribed():
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(_modal_document(
            loads={"pressure": 1.0}))
    assert (info.value.code, info.value.path) == ("unknown_field", "/loads/pressure")
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(_modal_document(
            model={"lx": 4.0, "ly": 1.0, "nx": 8, "ny": 3,
                   "material": _modal_material(LAYUPS["0100"])},
            supports={"bending": "hard_simply_supported",
                      "inplane_mount": "prescribed_only",
                      "prescribed": {"10": {"ux0": 0.5}}}))
    assert info.value.code == "unsupported_constraint"
    # the fixture path guards the same rule
    with pytest.raises(ModelValidationError):
        _solve_zigzag_modal(
            {"lx": 4.0, "ly": 1.0, "nx": 4, "ny": 1,
             "material": _modal_material(LAYUPS["0100"]), "orientation": None},
            {"bending": None, "inplane_mount": "prescribed_only",
             "prescribed": {"0": {"w": 0.5}}}, 3)


def test_modal_material_requires_density():
    material = _modal_material(LAYUPS["0100"])
    stripped = {"kind": "laminate",
                "plies": [{k: v for k, v in ply.items() if k != "density"}
                          for ply in material["plies"]]}
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(
            _modal_document(model={"lx": 4.0, "ly": 1.0, "nx": 8, "ny": 2,
                                   "material": stripped}))
    assert (info.value.code, info.value.path) == (
        "missing_field", "/model/material/plies/0/density")
    negative = _modal_material(LAYUPS["0100"])
    negative["plies"][1]["density"] = -1.0
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(
            _modal_document(model={"lx": 4.0, "ly": 1.0, "nx": 8, "ny": 2,
                                   "material": negative}))
    assert info.value.code == "invalid_value"
    # the 1.15 envelope rejects the density field outright
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_model(_modal_document(
            schema_version="1.15", analysis={"type": "static"}))
    assert info.value.path == "/model/material/plies/0/density"


def test_modal_schema_version_boundaries():
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(_modal_document(
            schema_version="1.15"))
    assert info.value.code == "unsupported_schema"
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_model(_modal_document(
            schema_version="1.16", analysis={"type": "static"}))
    assert info.value.code == "unsupported_schema"


def test_modal_mesh_cap_rejects_nx_92():
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_zz_modal_model(_modal_document(
            model={"lx": 4.0, "ly": 1.0, "nx": 92, "ny": 1,
                   "material": _modal_material(LAYUPS["0100"])}))
    assert info.value.code == "size_limit"


def test_modal_overconstrained_model_returns_empty_truncated():
    pytest.importorskip("scipy.linalg")
    result = _solve_zigzag_modal(
        {"lx": 4.0, "ly": 1.0, "nx": 4, "ny": 1,
         "material": _modal_material(LAYUPS["0100"]), "orientation": None},
        {"bending": "hard_simply_supported", "inplane_mount": "minimal",
         "prescribed": {}}, 3)
    assert result.mode_count == 0
    assert result.truncated is True
    assert result.diagnostics == ("modal_truncated",)


def test_modal_element_mass_symmetric_positive_and_w_block():
    laminate = _laminate_from(_modal_material(LAYUPS["0100"]))
    width, height, thickness = 0.5, 1.0, H
    mass = zigzag_element_mass(width, height, laminate, (1.0,) * 3)
    assert np.allclose(mass, mass.T)
    assert np.min(np.linalg.eigvalsh(mass)) > 0.0
    # the w-only field integrates to the element mass: rho V exactly
    per_node = mass.shape[0] // 4
    side = (per_node - 1) // 2
    w_dofs = [node * per_node + 2 * side for node in range(4)]
    ones = np.zeros(mass.shape[0])
    ones[w_dofs] = 1.0
    assert ones @ mass @ ones == pytest.approx(width * height * thickness)
    # unequal densities scale the w block per layer share
    layered = zigzag_element_mass(width, height, laminate, (1.0, 2.0, 4.0))
    assert ones @ layered @ ones == pytest.approx(7.0 / 3.0 * width * height * thickness)


def test_modal_schema_file_shape():
    schema_path = ROOT / "schemas" / "model-v1.16.json"
    if not schema_path.exists():
        pytest.skip("schemas ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.16"
    assert schema["properties"]["problem_type"]["const"] == "laminated_plate_zz"
    assert set(schema["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads",
        "analysis"}
    plies = schema["properties"]["model"]["properties"]["material"][
        "properties"]["plies"]
    assert "density" in plies["items"]["required"]
    assert plies["items"]["properties"]["density"]["exclusiveMinimum"] == 0
    analysis = schema["properties"]["analysis"]["properties"]
    assert analysis["type"]["const"] == "modal"
    assert analysis["modes"]["maximum"] == 20
    assert schema["properties"]["loads"] == {
        "type": "object", "additionalProperties": False,
        "description": "A modal declaration carries no loads (the schema 1.4 precedent)."}


# --- ANF-032 PR C: versioned modal result artifacts (schema 1.16) -----------

def test_modal_artifact_round_trip(tmp_path):
    """Save and load a 1.16 modal artifact; every field survives."""
    pytest.importorskip("scipy.linalg")
    from anf.zigzag import (ZigZagModalArtifactError,
                            load_zigzag_modal_result,
                            save_zigzag_modal_result)
    document = _modal_document()
    result = solve_laminated_plate_zigzag_modal(document)
    directory = save_zigzag_modal_result(result, tmp_path, "modal-result")
    assert sorted(p.name for p in directory.iterdir()) == [
        "arrays.npz", "manifest.json"]
    restored = load_zigzag_modal_result(directory)
    assert restored.input_hash == result.input_hash
    assert restored.mode_count == result.mode_count
    assert restored.spurious_mode_count == result.spurious_mode_count
    assert restored.truncated == result.truncated
    assert restored.dof_labels == result.dof_labels
    for name in ("eigenvalues", "omega_rad_s", "frequencies_hz", "residuals"):
        assert np.array_equal(getattr(restored, name), getattr(result, name))
    assert np.array_equal(restored.modes, result.modes)
    assert restored.verification_status == result.verification_status
    assert restored.model.schema_version == "1.16"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert set(manifest) == {
        "schema_version", "kind", "model", "input_hash", "mode_count",
        "spurious_mode_count", "truncated", "diagnostics", "versions",
        "dof_labels", "arrays", "arrays_sha256"}
    assert manifest["kind"] == "modal_result"
    assert manifest["dof_labels"][0] == "node0/ux0"


def test_modal_artifact_rejects_fixture_results(tmp_path):
    """Internal-entry fixtures carry no declaration and cannot publish."""
    pytest.importorskip("scipy.linalg")
    from anf.zigzag import ZigZagModalArtifactError, save_zigzag_modal_result
    result = _solve_zigzag_modal(
        {"lx": 4.0, "ly": 1.0, "nx": 8, "ny": 1,
         "material": _modal_material(LAYUPS["0100"]), "orientation": None},
        _strip_supports(8), 3)
    assert result.model is None
    with pytest.raises(ZigZagModalArtifactError):
        save_zigzag_modal_result(result, tmp_path, "fixture")


def _tampered_artifact(tmp_path, mutate):
    """Save one artifact, mutate it, return the directory."""
    from anf.zigzag import save_zigzag_modal_result
    result = solve_laminated_plate_zigzag_modal(_modal_document())
    directory = save_zigzag_modal_result(result, tmp_path, "modal-result")
    mutate(directory)
    return directory


@pytest.mark.parametrize(("label", "mutate", "message"), [
    ("digest",
     lambda d: (d / "arrays.npz").write_bytes(b"tampered"),
     "array digest does not match the manifest"),
    ("schema_version",
     lambda d: (d / "manifest.json").write_text(
         (d / "manifest.json").read_text().replace('"1.16"', '"1.4"', 1)),
     "unsupported zig-zag modal result schema"),
    ("unexpected_entry",
     lambda d: (d / "extra.txt").write_text("x"),
     "unexpected zig-zag modal artifact entries"),
    ("labels",
     lambda d: (d / "manifest.json").write_text(
         (d / "manifest.json").read_text().replace('"node0/ux0"', '"node0/w"')),
     "DOF label order does not match the declared mesh"),
    ("input_hash",
     lambda d: (d / "manifest.json").write_text(
         (d / "manifest.json").read_text().replace(
             '"input_hash": "', '"input_hash": "0', 1)),
     "input hash does not match the model"),
])
def test_modal_artifact_tamper_negative(label, mutate, message, tmp_path):
    pytest.importorskip("scipy.linalg")
    from anf.zigzag import ZigZagModalArtifactError, load_zigzag_modal_result
    with pytest.raises(ZigZagModalArtifactError) as info:
        load_zigzag_modal_result(_tampered_artifact(tmp_path, mutate))
    assert message in str(info.value)


def test_modal_results_schema_file_and_inventory():
    schema_path = ROOT / "schemas" / "modal-results-v1.16.json"
    if not schema_path.exists():
        pytest.skip("schemas ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.16"
    assert schema["properties"]["kind"]["const"] == "modal_result"
    assert "spurious_mode_count" in schema["required"]
    assert "rigid_mode_count" not in schema["required"]
    items = schema["properties"]["dof_labels"]["items"]
    assert items["type"] == "string"
    inventory = json.loads(
        (ROOT / ".github" / "workflows" / "release-files.json").read_text())
    for name in ("schemas/model-v1.16.json", "schemas/modal-results-v1.16.json",
                 "docs/releases/0.3.0.md"):
        assert name in inventory["source_distribution"]
