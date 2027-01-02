# Linearized elastic buckling

Schema 1.6 adds linearized elastic bifurcation analysis for planar `truss2d` and
`frame2d` models. The declared nodal load is the **reference preload**; the
solver returns the positive load factors at which the linearized stiffness
becomes singular, together with the corresponding buckling modes.
`lambda_cr * f_ref` is the critical physical load.

Schema 1.17 adds the zig-zag laminated plate (`laminated_plate_zz`) with the
same linear bifurcation reading: `anf.zigzag.solve_laminated_plate_zigzag_buckling`
returns `PlateZigZagBucklingResult` with the critical compressive line load per
classified half-wave mode, and the result serializes as a
`buckling-results-v1.17` artifact directory; see
[Zig-zag laminated plates](#zig-zag-laminated-plates-schema-117) below and
[Zig-zag buckling analysis](methods.md#zig-zag-buckling-analysis).

This is a linear elastic bifurcation analysis. It is not a capacity, a safety
factor or a post-buckling path, and it does not account for imperfections,
yielding or contact. Install the prerelease wheel with the `sparse` extra to provide SciPy
for the eigensolver.

```sh
python -m pip install "./ai_native_fem-0.1.0a24-py3-none-any.whl[sparse]"
```

The analysis is a Python interface; the CLI and MCP do not expose it.

## Conventions

- Axial force `N` is positive in tension. The geometric stiffness is
  `K_g = N * integral H'(x)^T H'(x) dx`, so compression lowers the stiffness and
  can produce a positive critical factor; tension cannot.
- Only the axial-force contribution is included. Moment-gradient, shear and
  lateral-torsional terms are out of scope, so the result is meaningful for
  members whose preload is predominantly axial.
- Modes are normalized with `phi^T K phi = 1`, and the largest-magnitude
  component of each mode is positive for reproducible display. Repeated factors
  are meaningful as a subspace, not as individual vectors.
- The preload must be a stable linear static state. A mechanism or an
  ill-conditioned preload is rejected before any factor is reported.

## Model

Schema 1.6 uses the schema 1.1 model block (no `density`), a nodal preload and a
buckling analysis block:

```json
{
  "schema_version": "1.6",
  "problem_type": "planar_structure",
  "units": {"length": "m", "force": "N", "stress": "Pa"},
  "model": {
    "nodes": {"base": [0, 0], "tip": [2, 0]},
    "members": {"col": {"kind": "frame2d", "i": "base", "j": "tip", "elements": 16,
                        "young_modulus": 210e9, "area": 0.01, "second_moment": 1e-6}},
    "supports": {"base": {"ux": 0, "uy": 0, "rz": 0}}
  },
  "loads": {"nodal": {"tip": {"fx": -1000.0}}},
  "analysis": {"type": "buckling", "modes": 4}
}
```

- `loads` must contain nodal forces only. `uniform_transverse`, `member_line`,
  self-weight and support displacements are rejected (`unsupported_load` or
  `unsupported_constraint`).
- Supports must be zero displacements.
- End releases and connection springs (schema 1.3) are not supported in 1.6;
  the axial-force extraction needs continuous members.
- `modes` defaults to 4 and is limited to 20. The mesh limits remain 200 nodes,
  400 segments and 600 DOFs.

## Solve

```python
from pathlib import Path
from anf.stability import solve_buckling, solve_preload

model = Path("examples/buckling/cantilever-column.json").read_bytes()
preload = solve_preload(model)
print(preload.axial_forces[:3], preload.relative_residual)

result = solve_buckling(model)
print(result.critical_factor, result.factors)
print(result.modes.shape, result.residuals)
```

`solve_preload(model)` returns the preload equilibrium (`displacement`,
`reactions`, per-segment `axial_forces`, `relative_residual`).
`solve_buckling(model, modes=None)` returns:

| Field | Meaning |
| --- | --- |
| `factors` | positive load factors, ascending |
| `critical_factor` | `factors[0]` |
| `modes` | K-orthonormal modes on all DOFs, one column per factor |
| `residuals` | per-mode eigenpair residual |
| `axial_forces` | reference-preload axial forces, tension positive |
| `preload_residual` | preload static residual |
| `dof_labels`, `diagnostics`, `versions`, `input_hash` | context for the run |

The result carries no artifact; use the model declaration and `input_hash` to
reproduce a run. A `repeated_factor:<index>` diagnostic marks factors that are
equal within `1e-8` relative; only the subspace is meaningful there.

## Failures

Input errors raise `ModelValidationError`: `unsupported_schema`,
`unsupported_analysis`, `unsupported_load`, `unsupported_member`,
`unsupported_constraint`, `no_free_dofs` and `invalid_value` (mode count).

Numerical failures raise `BucklingError` with a `code`:

| Code | Meaning |
| --- | --- |
| `unstable_preload_model` | the preload static solve failed (mechanism or ill-conditioning) |
| `buckling_mechanism` | the free stiffness is singular or not positive definite |
| `buckling_no_positive_factor` | the reference load produces no compression |
| `buckling_not_converged` | an eigenpair exceeds the residual gate |

A failed solve returns no partial result. Without SciPy the call reports
`backend_unavailable`.

## Verification

Independent Euler anchors and the measured errors with the shipped solver:

| Case | Analytic load | 16-element error | 32-element error |
| --- | --- | ---: | ---: |
| fixed-free | `pi^2 E I / (4 L^2)` | 1.29e-7 | 8.11e-9 |
| pinned-pinned | `pi^2 E I / L^2` | 2.06e-6 | 1.29e-7 |
| fixed-fixed (guided) | `4 pi^2 E I / L^2` | 3.28e-5 | 2.06e-6 |

The halving error ratio is 15.6-16.0 (fourth-order convergence). Scaling the
reference load by 0.5, 1 and 2 gives factors 2:1:0.5 with the physical critical
load invariant to `1e-12`. The preload residual stays below `2.3e-14`, the
eigenpair residual below `5.1e-11`, and `K_g` is negative semidefinite in
compression and positive semidefinite in tension within `1e-10` of the matrix
scale. A tension-only model and a zero preload both raise
`buckling_no_positive_factor`.

## Limits

- Linear, small-displacement, planar `truss2d`/`frame2d` only, within the
  600-DOF cap; the eigensolve is dense and takes about 2.3 s at that size.
- Axial-force geometric stiffness only; members under significant bending
  preload or lateral-torsional buckling need a different formulation.
- No nonlinear capacity, post-buckling path, imperfection sensitivity, shells,
  3D frames, lateral-torsional buckling or empirical reduction factors. Plates
  enter through the zig-zag laminated family (schema 1.17, below).
- The schema 1.6 result carries no artifact, and no CLI or MCP entry ships in
  the first release; the schema 1.17 result below does serialize.
- The result is a bifurcation factor for the declared reference load, not a
  design code check.

## Zig-zag laminated plates (schema 1.17)

Schema 1.17 is the linear buckling surface of the zig-zag laminated plate
family: the schema 1.15 envelope (a bottom-to-top stack of 2..8 equal-thickness
cross-ply plies, `lx`/`ly`, `nx >= 2`, `ny >= 1`, the 2400-DOF cap) without
`density`, exactly one load — the in-plane compressive line load `compression_nx`
in N/m along `e1`, compression positive — and a `buckling` analysis block with
`modes` from 1 to 20 (default 3):

```json
{
  "schema_version": "1.17",
  "problem_type": "laminated_plate_zz",
  "units": {"length": "m", "force": "N", "stress": "Pa"},
  "model": {
    "lx": 0.4, "ly": 0.3, "nx": 8, "ny": 6,
    "material": {"kind": "laminate", "plies": [
        {"angle_deg": 0, "thickness": 0.002,
         "material": {"kind": "orthotropic", "young_modulus_1": 25e9,
                      "young_modulus_2": 1e9, "poisson_ratio_12": 0.25,
                      "shear_modulus_12": 0.5e9},
         "transverse_shear_13": 0.5e9, "transverse_shear_23": 0.2e9},
        {"angle_deg": 90, "thickness": 0.002,
         "material": {"kind": "orthotropic", "young_modulus_1": 25e9,
                      "young_modulus_2": 1e9, "poisson_ratio_12": 0.25,
                      "shear_modulus_12": 0.5e9},
         "transverse_shear_13": 0.5e9, "transverse_shear_23": 0.2e9},
        {"angle_deg": 0, "thickness": 0.002,
         "material": {"kind": "orthotropic", "young_modulus_1": 25e9,
                      "young_modulus_2": 1e9, "poisson_ratio_12": 0.25,
                      "shear_modulus_12": 0.5e9},
         "transverse_shear_13": 0.5e9, "transverse_shear_23": 0.2e9}]}
  },
  "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal"},
  "loads": {"compression_nx": 1000.0},
  "analysis": {"type": "buckling", "modes": 3}
}
```

- `supports.bending` is `hard_simply_supported`; `inplane_mount` is `minimal`
  or `prescribed_only`. The supports must leave the uniform pre-buckling
  shortening `u_x = eps_0 x` realizable, so `ux0` may be prescribed on the
  x = 0 column only: `clamped`, `edge_fixed` and a prescribed `ux0` anywhere
  else are `unsupported_constraint` (they would turn part of the declared
  compression into a support reaction). Every prescribed value must be zero.
- The analysis is a Python interface with a dense eigensolver; install the
  `sparse` extra.

```python
from pathlib import Path

from anf.zigzag import load_zigzag_buckling_result
from anf.zigzag import save_zigzag_buckling_result
from anf.zigzag import solve_laminated_plate_zigzag_buckling

model = Path("cross-ply-plate.json").read_bytes()
result = solve_laminated_plate_zigzag_buckling(model)
print(result.mode_count, result.half_waves, result.critical_loads)
print(result.spurious_mode_count, result.truncated, result.diagnostics)

directory = save_zigzag_buckling_result(result, Path.cwd(), "buckling-plate")
restored = load_zigzag_buckling_result(directory)
assert restored.input_hash == result.input_hash
```

`solve_laminated_plate_zigzag_buckling(model, modes=None)` accepts a validated
declaration or the raw document and returns:

| Field | Meaning |
| --- | --- |
| `critical_loads` | critical compressive line load `N_cr` per classified half-wave mode, N/m |
| `half_waves` | the `m` of each classified mode, ascending |
| `modes` | full-layout mode shapes with `"node3/uy1"` labels, one column per classified mode, largest component positive |
| `residuals` | per-mode eigenpair residual `||K phi - lambda G phi|| / (||K phi|| + lambda ||G phi||)` |
| `spurious_mode_count` | membrane ghosts of the ascending spectrum before the first classified mode |
| `truncated`, `diagnostics` | whether every `m = 1..modes` was classified; `buckling_truncated`, `buckling_unclassifiable_modes` |
| `prebuckling_ply_stresses`, `preload_residual` | per-element per-ply `sigma_x0` (Pa, compressive) and the pre-buckling free-DOF residual |
| `dof_labels`, `versions`, `input_hash`, `model` | context for the run |

The solve runs the pre-buckling membrane state first (`u_x = eps_0 x`, `u_y = 0`,
the declared compression as consistent end-line loads), recovers `sigma_x0` per
element and ply, assembles the geometric stiffness `K_g` and solves
`K phi = lambda G phi` with `G = -K_g`; `lambda * compression_nx` is the
critical line load. The pre-buckling state must balance within the chassis
residual `1e-8` and every returned eigenpair within `2e-7`.

**A declaration returns the honest empty result.** Both schema bending rules
pin the boundary `w` ring, and the classifier — the strip calibre of the
validation battery — reads the bottom and top node rows of `w(x)`. A row with
zero range has neither a y-symmetry correlation nor a half-wave structure, so
such a mode is unclassifiable and skipped. On the example above (819 DOFs,
2.8 s) the two print lines read

```text
0 () []
671 True ('buckling_truncated', 'buckling_unclassifiable_modes')
```

The pre-buckling leg is the analytic uniform membrane field (`sigma_x0`
-245 098 Pa in the 0° plies, -9 804 Pa in the 90° ply; preload residual
3.5e-15), and `spurious_mode_count` counts every membrane ghost of the scanned
spectrum (671 of 706 modes above the geometric floor) because no mode was
classified. The classified capability — `N_cr` per half-wave `m` — is the
battery's, through the internal entry with free end rows; the ghost filter's
`w` share is thickness-normalized, so none of this depends on the unit system.
A classifier for pattern-mounted plates is a separate design block.

The result serializes as a `buckling-results-v1.17` artifact directory —
`manifest.json` (published last) and `arrays.npz` with `critical_loads`,
`modes`, `residuals` and `prebuckling_ply_stresses`. The manifest carries the
revalidatable declaration envelope (`compression_nx` included), the input
hash, mode count, half-wave numbers, ghost count, diagnostics, versions, DOF
labels, array metadata and the SHA-256 of the array file. The loader
revalidates the envelope, the input hash, the DOF label order, the
model-derived array shapes and the digest, and rejects non-finite values,
non-positive critical loads, negative residuals, tensile pre-buckling stresses
and unknown diagnostics with `ZigZagBucklingArtifactError`.

Input errors raise `ModelValidationError` (`unsupported_schema`,
`unsupported_analysis`, `unsupported_load`, `unsupported_constraint`,
`no_free_dofs`, `invalid_value`). Numerical failures raise
`ZigZagBucklingSolveError` with a `code` and return no partial result:

| Code | Meaning |
| --- | --- |
| `buckling_no_free_dofs` | the supports fix every DOF |
| `unstable_preload_model` | the pre-buckling solve failed or its free-DOF residual exceeds `1e-8` |
| `non_finite_geometric`, `asymmetric_geometric` | the geometric stiffness guards |
| `buckling_mechanism` | the free stiffness is singular or not positive definite |
| `buckling_not_converged` | the eigenpairs are not finite or one exceeds the residual gate |
| `buckling_no_positive_factor` | no mode of the spectrum carries geometric work |
| `backend_unavailable` | SciPy is not installed |
