# Solid blocks

Schema 1.11 `solid_block` solves the linear elastic static response of one
structured axis-aligned hexahedral block with fully integrated 8-node Hex8
elements. The declaration is a versioned SI document; the result is an
in-memory Python object with no artifact, CLI or MCP surface.

```python
from anf.solid import recover_solid_field, solve_solid

result = solve_solid(document)
result.displacement     # [ux, uy, uz] per node, prescribed rows backfilled
result.reactions        # (K u - f) on fixed rows, zero on free rows
field = recover_solid_field(result)
field.gauss_stress      # per-element 8 Gauss-point Voigt stresses, Pa
field.corner_stress     # per-element 8 corner stresses, never averaged
```

## Element and integration

The element is the 8-node trilinear isoparametric hexahedron with the
corner numbering bottom-face counter-clockwise seen from +z (nodes 1-4) and
the top face carrying the same natural-coordinate signs (node 5 above
node 1). Strains use the engineering Voigt order
`[eps_x, eps_y, eps_z, gamma_xy, gamma_yz, gamma_xz]`; nodal DOFs are
`[ux, uy, uz]`. Stiffness uses a full 2x2x2 Gauss rule (weights 1, points
+-1/sqrt(3)); the isotropic 3D constitutive matrix needs `-1 < nu < 0.5`
and `E > 0`. The element formula carries **no stabilization or tunable
coefficient**: "Full" in `Hex8Full` refers to the integration rule only,
and the known locking limitations below stay explicit rather than
corrected. Element geometry is rejected for a wrong coordinate shape,
non-finite entries, coincident nodes or a Gauss-point Jacobian
determinant at or below `1e-12 * (largest node distance)^3`.

## Mesh, supports and loads

The mesh is one block at the origin: extents `lx/ly/lz`, uniform segment
counts `nx/ny/nz` from 1 to 99, at most 600 nodes (1800 DOFs). The basis
is the identity: no `orientation` or `origin` field exists. Supports are
zero-displacement component sets on the six named faces (`x_min` ...
`z_max`, each at most once; face unions are legal) plus per-node
prescribed displacements keyed by 1-based decimal node indices; a
prescribed DOF overlapping a face-supported DOF is rejected. Loads are
nodal forces in a `{"force": [fx, fy, fz]}` envelope, face pressures in
Pa, and one uniform body force in N/m^3. **Positive pressure acts against
the outward normal** (it presses into the solid); the consistent nodal
load of each face integrates `N_i * (-p * n_out)` with the exact 2x2
face rule, so `sum(f) = -p * A * n_hat` holds to rounding.

## Solve semantics and failure codes

The solve inherits the schema 1.8 semantics verbatim: a Jacobi-scaled
spectral stability gate (`lambda_min > 64 eps n_free lambda_max`), an
unscaled dense solve, the 1e-8 free-DOF relative residual gate with the
effective right-hand side `f_free - K_fc g`, reactions from the fixed
rows of `K u - f`, and the energy bracket order of the flat-field
solver. A fully prescribed block is a legal degenerate case that skips
the solve and returns exact zeros. Pass an
`anf.backends.scipy.SparseSolve` as `sparse=` for the structural-gated
sparse direct path; an unstable system can surface as
`relative_residual_exceeded` on the sparse path where the dense path
stops at `unstable_or_ill_conditioned`. Models beyond the node cap are
outside the declaration envelope (design-time fixtures reach the
internal entry; users cannot).

## Stress recovery and labels

`recover_solid_field(result)` evaluates stresses per element at the eight
Gauss points (with a von Mises scalar) and at the eight corners. Rows are
element-major with eight points each, so row `i` carries the label
`(element i // 8, point i % 8, positions[i])`. **Stresses are never keyed
by node id alone and never averaged across elements**: a shared mesh node
legitimately carries different corner values from each adjacent element
(the validation record keeps a measured spread as evidence), and the
result contract deliberately offers no undefined "nodal stress".

## Declared locking limitations

Fully integrated hexahedra lock in two documented regimes; the gates
below only make the limitation *visible*, they promise no accuracy:

- **Slender bending (shear locking)**: a cantilever at L/h = 10, nu = 0.3
  undershoots the Euler-Bernoulli deflection by 35.2% at one element
  through the height, improving to 10.1% at 20 x 4. Refined thickness
  direction or future mitigated elements are the remedy; the Timoshenko
  reference (kappa = 5/6) sits 0.8% above Euler-Bernoulli for that
  geometry.
- **Near-incompressible bending (volumetric locking)**: the same
  cantilever's error grows from 30.5% at nu = 0.3 to 91.6% at
  nu = 0.4999, and at nu = 0.4999 on the finer 20 x 4 mesh the residual
  gate trips outright (`relative_residual_exceeded`) — a measured failure
  boundary, not a bug to fix. A displacement-dominated family stays flat
  over the swept range (nu <= 0.495), which documents the boundary of
  that observation without a class-level claim.

Approach nu = 0.5 expecting visible error growth and possible numerical
failure. See the [validation record](validation.md) for the frozen
anchor values and the [release policy](release-policy.md) for what the
`solved_unverified` status means.
