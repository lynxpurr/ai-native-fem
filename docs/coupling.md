# Coupled stiffened plates

Schema 1.10 `stiffened_plate` solves the linear static response of one
rectangular plate stiffened by eccentric beam ribs. Each rib is a frame3d
line whose nodes coincide with the plate mesh nodes along a mesh row or
column and whose centroid sits at `z = e` along the field normal; the
interface is an exact multi-point constraint, never a penalty factor. The
declaration is a versioned SI document in the identity field basis; the
result is an in-memory Python object with no artifact, CLI or MCP surface.

```python
from anf.coupling import assemble_coupled_structure

result = assemble_coupled_structure(document)
result.displacement           # field-axis [u, v, w, beta_x, beta_y] per node
result.recovery              # one InterfaceReport per rib
report = result.recovery[0]
report.beam_displacement    # (nb, 6): the rib line displacement
report.end_actions           # (nb - 1, 2, 6): the member end actions
report.tie_force              # (nb, 6): the force transferred into the line
```

## The interface: six exact rows per coincident node

The plate keeps the released field DOFs `[u, v, w, beta_x, beta_y]` with
`u(z) = u0 - z*beta_x`; the beam carries the six field-axis components
`[u, v, w, theta_x, theta_y, theta_z]` per node. Six exact linear rows tie
each coincident node (the rigid arm evaluated at `z = e`, two in-plane
rotation equalities, and the drilling stitch):

| Row | Tie | Meaning |
| --- | --- | --- |
| `u_B = u_P - e*beta_x_P` | arm | axial translation of the line |
| `v_B = v_P - e*beta_y_P` | arm | transverse translation |
| `w_B = w_P` | arm | vertical translation |
| `theta_x_B = beta_y_P` | rotation | torsion of the line follows the plate twist |
| `theta_y_B = -beta_x_P` | rotation | vertical bending follows the plate curvature |
| `theta_z_B = slope((v - e*beta_y))` | stitch | drilling follows the eccentric line |

The stitch is a forward difference along the rib axis; the **last node uses
a positive-oriented backward difference**, so a rigid drilling field
`v = omega*x` maps to `+omega`. Flipping that orientation leaves every
member block untouched but injects a spurious torsional mode into the tied
system (the free-system rigid-mode count then reads five instead of six),
so the orientation is part of the frozen tie semantics. A y-rib stitches
`-d/dy (u - e*beta_x)` through the same construction.

Schema 1.10 is an identity-field-basis declaration: the field axes are
global XYZ, no `orientation` block exists, and a laminate material stays in
schema 1.9.

## The condensation (constraint ADR)

All beam DOFs are slaves. The coupled system is assembled by exact
elimination, `K_cond = K_plate + T^T K_beam T`: the rib blocks scatter into
the touched plate DOFs and the beam DOFs disappear from the system. Penalty
factors are rejected outright (a stiffened penalty is a mechanism, not a
constraint), and a Lagrange saddle point doubles the system while carrying a
zero diagonal block: it is kept only as a design-time cross-check test, not
as a product path. The plate side follows the schema 1.8 field path exactly;
a model with no rib would be bit-identical to `solve_flat_field` at the same
mesh, supports and loads, which is a frozen test anchor.

## Rib theory

The rib theory defaults to `timoshenko`: the independent (v, theta) pair
absorbs the plate line shear `w,x - beta_x` along the line, which is the
only convergent tie. An `euler` rib is accepted explicitly and records its
deviation: its internal `theta = v'` constraint manufactures curvature of
order `gamma13/dx` at fine meshes, measured at `0.42% -> 0.90%` centre
deflection from 12x12 to 24x24 (monotone growth, a recorded row, not a
convergence promise). `shear_correction` (default 5/6) is valid only with
`timoshenko`.

## Supports, loads, limits and recorded rows

Supports and loads are identical to schema 1.8: `bending` is `clamped` or
`hard_simply_supported`, `inplane_mount` is `minimal`, `edge_fixed` or
`prescribed_only`, per-node prescribed values are allowed (a DOF already
fixed by the support pattern is rejected), loads are global-XYZ nodal
forces plus a uniform pressure along `+e3`.

- **One rib direction per model.** Crossing `x` and `y` ribs are rejected
  (`unsupported_constraint`): resolving tie conflicts at line intersections
  needs interface machinery and an independent reference beyond the tested
  domain. Duplicate lines are rejected. 1..16 ribs, one rectangle, 360 mesh
  nodes, 1800 total DOFs.
- **The q4_full locking is inherited from the plate.** With a rib attached,
  `q4_full` locks to `24.7%` of the independent reference deflection at
  `a/h = 100` (recorded; no gate - use `mitc4_rectangle`, which requires
  `hard_simply_supported` edges and reaches `99.2%`, gated at `>= 98%`).
- **Equivalent-EI is a recorded-only comparison.** Smearing the rib into
  the plate bending stiffness `D22` deviates `34.7%` from the coupled
  response on the anchor family (mostly membrane-action smearing), so the
  old smeared model serves as a secondary record, never a gate.
- **Drilling magnitudes are not universally asserted.** The stitching makes
  `theta_z` a dependent quantity: on the symmetric mid-line rib it is a
  structural zero (`~1e-17` rad), an asymmetric off-centre rib runs
  `~1e-5` rad. Both are legitimate; only the identities are gated.
- **Timoshenko is the default and the reference rib.** The independent
  Ritz reference carries the rib as `kGA` shear; an euler reference would
  burn `rz` into the bending term and is not modelled.
- **No beam-solid coupling, no curved shells, no multi-interface.** The
  tie is the coincident rigid offset only; multi-point constraint DAGs,
  free drilling and pinning (`theta_z = 0`) are rejected by design (the
  pinning row manufactures `~1/h` spurious strain on linear fields).

The residual gate stays at `1e-8` on the effective right-hand side and the
result stays `solved_unverified`. The tests reproduce the frozen design
anchors through the public entry and the normalized internal entry: the tie
rows are binary exact against analytic inputs, the free tied system has
exactly the six plate rigid modes, the condensation matches an explicit
Lagrange saddle solve, the interface reconstruction is exact and the tie
force rows equal the attached members' end actions; the FE centre
deflections agree with the independent Ritz reference across three
eccentricities, monotone mesh convergence, the off-centre rib and the
orthotropic plate, and the 1800-DOF two-rib scale case balances. See the
[validation record](validation.md).