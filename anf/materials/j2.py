"""Small-strain J2 (von Mises) plasticity with a consistent tangent.

Associative flow with isotropic linear hardening (``H = 0`` is legal perfect
plasticity) on the additive small-strain split.  For this material class the
closest-point projection is exact and closed-form: the return is radial in
deviatoric space with ``delta_lambda = f_tr / (3G + H)`` and ``f_tr > 0``
implies ``q_tr > sigma_y >= sigma_y0 > 0``, so the normalization division is
safe by construction.  The tangent is the algorithmic (consistent) linearization
of that return in closed form — the analysis-only continuum tangent that loses
Newton's quadratic convergence is deliberately not part of this module
(ANF-019 design record D29-3/D29-4; FD and analytic verification: sections 7
and 8 of the record, frozen vectors ``1401eda1...``).

Voigt order is the frozen hex8 engineering order ``[ex, ey, ez, gxy, gyz,
gxz]`` with ``gamma = 2 eps``.  The contraction weights differ by object and
are a documented trap: stress:stress carries weight 2 on the shear rows,
strain:strain weight 1/2, and the mixed sigma:eps contraction is a plain dot
product (design record section 2.1).

The committed stress rides in the state, so ``(strain_increment, state)`` is
self-contained: the predictor needs the last converged stress, and the total
strain history belongs to the caller's integration point, not to the material
state.  States are immutable — ``update_small_strain`` returns a fresh state
and never touches the input arrays (acceptance J3); unconverged trial states
are simply the returns that were never committed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = ["J2Material", "MaterialInputError", "MaterialState",
           "MaterialUpdate", "update_small_strain"]

_SHEAR_WEIGHT = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


class MaterialInputError(ValueError):
    """J2 material constants outside the small-strain plasticity domain."""


def _deviator(stress):
    out = np.array(stress, dtype=float)
    out[:3] -= stress[:3].sum() / 3.0
    return out


def _von_mises(stress):
    s = _deviator(stress)
    return float(np.sqrt(1.5 * float(_SHEAR_WEIGHT @ (s * s))))


def _elastic_matrix(young, poisson):
    """6x6 isotropic C in engineering Voigt order (mirror of the hex8 law)."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    d = np.zeros((6, 6))
    d[:3, :3] = lame
    np.fill_diagonal(d[:3, :3], lame + 2.0 * shear)
    np.fill_diagonal(d[3:, 3:], shear)
    return d


@dataclass(frozen=True, slots=True)
class J2Material:
    """Validated J2 parameter set for small-strain plasticity.

    ``yield_stress`` is the initial von Mises radius and ``hardening_modulus``
    the linear isotropic slope ``d sigma_y / d kappa`` (Pa); zero hardening is
    perfect plasticity.  Validation runs eagerly and rejects non-finite values
    before the positivity comparisons (``> 0`` alone would accept ``+inf``).
    """

    young_modulus: float
    poisson_ratio: float
    yield_stress: float
    hardening_modulus: float = 0.0

    def __post_init__(self):
        for name, value in (("young_modulus", self.young_modulus),
                            ("poisson_ratio", self.poisson_ratio),
                            ("yield_stress", self.yield_stress),
                            ("hardening_modulus", self.hardening_modulus)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise MaterialInputError(f"J2 material rejected: "
                                         f"reject_nonfinite:{name}")
        if self.young_modulus <= 0.0:
            raise MaterialInputError("J2 material rejected: "
                                     "reject_nonpositive_modulus")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise MaterialInputError("J2 material rejected: "
                                     "reject_poisson_out_of_bounds")
        if self.yield_stress <= 0.0:
            raise MaterialInputError("J2 material rejected: "
                                     "reject_nonpositive_yield")
        if self.hardening_modulus < 0.0:
            raise MaterialInputError("J2 material rejected: "
                                     "reject_negative_hardening")

    @property
    def elastic_matrix(self):
        """The 6x6 isotropic elastic matrix in engineering Voigt order."""
        return _elastic_matrix(self.young_modulus, self.poisson_ratio)

    @property
    def shear_modulus(self):
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    def flow_strength(self, kappa):
        """Current yield radius ``sigma_y0 + H kappa``."""
        return self.yield_stress + self.hardening_modulus * kappa


@dataclass(frozen=True, slots=True)
class MaterialState:
    """Immutable committed state of one material point.

    ``plastic_strain`` and ``stress`` are engineering Voigt (6,) arrays stored
    read-only; ``equivalent_plastic_strain`` is the hardening variable
    ``kappa`` (with the associative flow normalization ``d kappa = d lambda``
    exactly).  The constructor copies its inputs and freezes the copies, so no
    caller-held alias can mutate a committed state.
    """

    plastic_strain: np.ndarray
    equivalent_plastic_strain: float
    stress: np.ndarray

    def __post_init__(self):
        plastic = np.array(self.plastic_strain, dtype=float)
        stress = np.array(self.stress, dtype=float)
        for name, value in (("plastic_strain", plastic), ("stress", stress)):
            if value.shape != (6,):
                raise ValueError(f"J2 state {name} must have shape (6,)")
            if not np.isfinite(value).all():
                raise ValueError(f"J2 state {name} must be finite")
        kappa = float(self.equivalent_plastic_strain)
        if not math.isfinite(kappa) or kappa < 0.0:
            raise ValueError("J2 state equivalent_plastic_strain must be a "
                             "finite non-negative number")
        plastic.setflags(write=False)
        stress.setflags(write=False)
        object.__setattr__(self, "plastic_strain", plastic)
        object.__setattr__(self, "stress", stress)
        object.__setattr__(self, "equivalent_plastic_strain", kappa)

    @classmethod
    def initial(cls):
        """Virgin state: zero plastic strain, zero hardening, zero stress."""
        return cls(np.zeros(6), 0.0, np.zeros(6))


@dataclass(frozen=True, slots=True)
class MaterialUpdate:
    """One small-strain update result (all arrays fresh and read-only).

    ``regime`` is ``"elastic"`` or ``"plastic"``; ``yield_value`` is the
    converged yield-function value (exactly zero for a plastic return);
    ``plastic_work`` is the exact return-path work ``q_tr*delta -
    1.5 G delta^2`` (the identity ``W_p = D_alg + Delta(1/2 H kappa^2)`` with
    ``D_alg = sy*delta + (3G+H) delta^2/2`` is exact and frozen by the design
    record section 2.5).
    """

    stress: np.ndarray
    tangent: np.ndarray
    state: MaterialState
    delta_lambda: float
    yield_value: float
    regime: str
    plastic_work: float


def _plastic_tangent(material, s_tr, q_tr, beta):
    """Consistent tangent in engineering Voigt form.

    ``C_t = 3K J + 2G beta I_dev + (3G c1 / q_tr) s x s`` with
    ``c1 = (H - beta (3G + H)) / (q_tr (3G + H))``, all quantities at trial.
    """
    shear = material.shear_modulus
    bulk = material.young_modulus / (3.0 * (1.0 - 2.0 * material.poisson_ratio))
    hard = material.hardening_modulus
    c1 = (hard - beta * (3.0 * shear + hard)) / (q_tr * (3.0 * shear + hard))
    tangent = np.zeros((6, 6))
    tangent[:3, :3] = bulk
    tangent[:3, :3] += 2.0 * shear * beta * (np.eye(3)
                                              - np.full((3, 3), 1.0 / 3.0))
    for i in range(3):
        tangent[3 + i, 3 + i] = shear * beta
    tangent += (3.0 * shear * c1 / q_tr) * np.outer(s_tr, s_tr)
    return tangent


def update_small_strain(material, strain_increment, state):
    """Advance one material point by a small-strain increment.

    ``strain_increment`` is an engineering Voigt (6,) vector; ``state`` is the
    last committed :class:`MaterialState`.  Returns a :class:`MaterialUpdate`
    whose ``state`` is a fresh object — the inputs are never modified, so an
    unconverged trial is discarded by simply not committing the return
    (acceptance J3).
    """
    if not isinstance(material, J2Material):
        raise TypeError("update_small_strain expects a J2Material")
    increment = np.asarray(strain_increment, dtype=float)
    if increment.shape != (6,):
        raise ValueError("strain_increment must have shape (6,)")
    if not isinstance(state, MaterialState):
        raise TypeError("update_small_strain expects a MaterialState")
    c_mat = material.elastic_matrix
    shear = material.shear_modulus
    trial = state.stress + c_mat @ increment
    s_tr = _deviator(trial)
    q_tr = _von_mises(trial)
    f_tr = q_tr - material.flow_strength(state.equivalent_plastic_strain)
    if f_tr <= 0.0:
        stress = trial
        tangent = c_mat
        delta = 0.0
        plastic = np.array(state.plastic_strain, dtype=float)
        kappa = float(state.equivalent_plastic_strain)
        regime = "elastic"
    else:
        delta = f_tr / (3.0 * shear + material.hardening_modulus)
        beta = 1.0 - 3.0 * shear * delta / q_tr
        stress = np.empty(6)
        stress[:3] = trial[:3].sum() / 3.0 + beta * s_tr[:3]
        stress[3:] = beta * s_tr[3:]
        kappa = float(state.equivalent_plastic_strain) + delta
        plastic = np.array(state.plastic_strain, dtype=float)
        plastic[:3] += 1.5 * delta * s_tr[:3] / q_tr
        plastic[3:] += 3.0 * delta * s_tr[3:] / q_tr
        tangent = _plastic_tangent(material, s_tr, q_tr, beta)
        regime = "plastic"
    f_conv = _von_mises(stress) - material.flow_strength(kappa)
    work = float(q_tr * delta - 1.5 * shear * delta * delta)
    return MaterialUpdate(
        stress=stress,
        tangent=tangent,
        state=MaterialState(plastic, kappa, stress),
        delta_lambda=float(delta),
        yield_value=float(f_conv),
        regime=regime,
        plastic_work=work,
    )
