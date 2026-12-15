# Small-strain plasticity (schema 1.13)

This page documents the J2 plastic solid solve: what it computes, the
input contract, the result contract, and its explicit applicability limits.

## What it solves

Small-strain associative J2 (von Mises) plasticity with isotropic linear
hardening on the structured axis-aligned hex8 block of
[schema 1.11](model-format.md) (`anf.solid`). The material update is an
exact closed-form radial return with `delta_lambda = f_tr / (3G + H)`; the
tangent used by the global Newton iteration is the consistent (algorithmic)
tangent of that return, which preserves quadratic convergence. `H = 0` is
legal and gives perfect plasticity.

The solve is load-stepped with the [nonlinear beam](nonlinear-beam.md)
chassis discipline: total-load equilibrium at every level, full Newton
steps with a displacement-blowup safeguard and a stall counter, level
halving retry, the end-state rule (a final level committed short of the
request is a clear `non_converged`) and rollback to the last true
equilibrium. Per-Gauss-point states commit only at converged levels.

```python
from anf.nonlinear import solve_plastic_solid

result = solve_plastic_solid(document)
result.status                     # "converged" / "non_converged"
result.displacement               # last committed (or rolled-back) state
result.reactions
result.gauss_stress               # (elements, 8, 6) engineering Voigt
result.gauss_equivalent_plastic_strain
```

The material-point API is importable on its own for integration into other
loops:

```python
from anf.materials import J2Material, MaterialState, update_small_strain

material = J2Material(young_modulus=..., poisson_ratio=...,
                      yield_stress=..., hardening_modulus=...)
state = MaterialState.initial()
update = update_small_strain(material, strain_increment, state)
update.stress, update.tangent, update.state, update.regime
```

## Input contract (schema 1.13)

`problem_type: "plastic_solid"`. The model domain is the schema 1.11 solid
block (mesh extents and segment counts, face supports, prescribed nodal
displacements, face pressure, body force and nodal loads) with the material
block extended to

```json
"material": {"kind": "j2", "young_modulus": 1.0e6, "poisson_ratio": 0.3,
             "yield_stress": 250.0, "hardening_modulus": 1000.0}
```

`hardening_modulus` defaults to `0.0` (perfect plasticity). The analysis
block follows the nonlinear chassis: `steps` (uniform level ladder),
`residual_tolerance` (default 1e-8), `max_iterations` (default 30) and
`max_halvings` (default 8). **The level ladder scales loads and prescribed
displacement values together** — one physical loading program per
declaration.

## Result contract

- `status`, `failed_level`, `levels`: the committed ladder; on failure the
  arrays are the rolled-back last equilibrium, never a mid-iteration state.
- `displacement`, `reactions` (rows of `f_int - lambda R` on constrained
  DOFs).
- Gauss-point fields, element-major with eight points per element:
  `gauss_stress`, `gauss_plastic_strain` (engineering Voigt) and
  `gauss_equivalent_plastic_strain`.
- Energy bookkeeping: `strain_energy` (elastic), `plastic_work` (exact
  algorithmic increment work — its excess over the path work closes
  first-order in the ladder) and `external_work` (ladder trapezoid). These
  are parallel record quantities, not gates.
- `history` (per-level iterations, safeguard cuts, residual),
  `input_hash`, `verification_status` (`solved_unverified`).

## Applicability limits (explicit)

- **Small strain only.** The update consumes engineering small strains;
  mixing it with Green-Lagrange or other finite-strain measures is out of
  scope (acceptance J4). Large displacements belong to the nonlinear beam
  path; finite-strain plasticity to future work.
- **Isotropic hardening only.** No kinematic hardening (no Bauschinger
  effect: the reverse yield radius is `sigma_y0 + H kappa`), no nonlinear
  hardening laws, no plane-stress J2.
- **Load control cannot pass a limit point.** Perfect-plastic collapse
  fails clearly with rollback (`non_converged`); softening and snap-through
  need arc length, which is not part of this module.
- **Hex8 full-integration locking is inherited** from the solid block:
  slender bending-dominated and nearly incompressible (`nu -> 0.5`) regimes
  are over-stiff; no B-bar or reduced-integration correction is applied.
- **Numerical analysis only.** Results do not constitute material
  identification or engineering limit-load certification; material
  parameters are inputs, never fitted outputs.

## Verification anchors

The battery (frozen before implementation; see the validation record)
checks: uniaxial tension/unload/reverse segments against the closed form,
reverse-yield isotropy, the exact plastic-work identity, consistent-tangent
finite differences and elastic-limit continuity at the material point;
element tangent/rigid-mode checks through the public hex8 operators; and at
the solid level elastic parity with the linear solver, the closed-form
uniform plastic load-displacement curve, the perfect-plastic limit load
(`sigma_y0 * A`) with end-state failure and bit-identical rollback,
step-path independence for proportional loading and the first-order
algorithmic energy bookkeeping.
