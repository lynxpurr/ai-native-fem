# Declarative models and result artifacts

The Python application API accepts schema 1.0 for static cantilever bending and
rectangular plate bending. [Model schema](../schemas/model-v1.json) ·
[Result schema](../schemas/result-v1.json)

## Run a model

```python
from pathlib import Path

from anf.application import run_analysis
from anf.artifacts import load_result, save_result
from anf.model import canonical_input_hash, validate_model

doc = {
    "schema_version": "1.0",
    "problem_type": "cantilever_bending",
    "units": {"length": "m", "force": "N", "stress": "Pa"},
    "model": {"length": 2, "young_modulus": 210e9, "second_moment": 1e-6},
    "loads": {"tip_force": 1000},
    "analysis": {"type": "static"},
}

model = validate_model(doc)
result = run_analysis(model, {"reference": "cantilever.closed-form.v1"})
directory = save_result(result, root=Path.cwd(), name="cantilever")
restored = load_result(directory)
assert restored.input_hash == canonical_input_hash(model)
print(restored.verification_status, restored.arrays["deflection"][-1])
```

`validate_model` accepts a mapping or a UTF-8 JSON string or bytes up to 1 MiB.
The returned `ModelSpec.to_dict()` includes the defaults used in the analysis.
Input errors expose `path` (a JSON Pointer), `code`, and `message` on
`ModelValidationError`. For example, `"length": "mm"` under `units` raises
`unsupported_unit` at `/units/length`. Use a fresh artifact name each time
you run the example.

All six top-level fields are required. Use the explicit SI units shown above
and `analysis.type = "static"`. Objects accept only declared fields, and JSON
keys must be unique. Numbers must be representable as finite floats.
Integer-valued mesh counts such as `8.0` normalize to integers. Each model is
self-contained data.

| Problem | Required model fields | Defaults and limits | Loads |
| --- | --- | --- | --- |
| `cantilever_bending` | `length` (m), `young_modulus` (Pa), `second_moment` (m⁴) | `elements=8`, range 1–200. Euler–Bernoulli Hermite beam with a fixed root. | `tip_force` (N) and `uniform_load` (N/m) each default to 0. |
| `rectangular_plate` | `lx`, `ly`, `thickness` (m), `young_modulus` (Pa), `poisson_ratio` (dimensionless, strictly between −1 and 0.5) | `nx=ny=8`, at least 2 each and `3*(nx+1)*(ny+1) <= 1800`. `shear_factor=5/6`, `support="clamped"`, `formulation="q4_full"`. | Required uniform `pressure` (Pa). |

Dimensions, modulus, second moment and shear factor must be positive.
`q4_full` also supports `hard_simply_supported`. Choose `mitc4_rectangle`
explicitly for an axis-aligned rectangle with `hard_simply_supported` edges.
See the [validation record](validation.md) for the tested plate domains and
the thin Q4 locking case.

## Interpret the outcome

`run_analysis` solves once. Use `backend="scipy"` in the options mapping to select
the [optional sparse solver](sparse.md). Omit `options` or set `reference` to null to
evaluate only the free-DOF residual. To compare against a reference, pass an ID
from `anf.verification.REFERENCE_REGISTRY`. The input SHA-256 matches the
existing verification report for the physical SI inputs. Key order and
equivalent default values share a fingerprint. The reference and execution
versions appear separately in the result.

| Solve status | Verification status | Meaning |
| --- | --- | --- |
| `solved` | `verification_passed` | The residual and applicable independent reference checks passed. |
| `solved` | `verification_failed` | An independent comparison failed. The result arrays and report remain available. |
| `solved` | `solved_unverified` | The residual passed. See report checks and warnings for reference availability and applicability. |
| `numerical_failure` | `not_run` | The solve or numerical gate failed. Inspect the diagnostic and report. |

The free-DOF relative residual limit is `1e-8`. See the [reference domains and
report fields](verification.md).

## Read or save a result directory

`save_result(result, root, name)` takes an existing caller-controlled directory
and one new directory name. The name can contain Unicode characters and
interior spaces. Use a single path component that is valid on Windows and
POSIX. The writer creates the destination exclusively and publishes
`manifest.json` last. An interrupted destination can be inspected as a partial
write. Pick a fresh name for a retry. `load_result(directory)` raises
`ArtifactError` for incomplete, invalid or unsafe artifacts.

The manifest records the normalized model, input fingerprint, solve and
verification status, versions, reference ID, report and diagnostics.
Solved results include strain energy in J, the dimensionless residual,
array metadata and the SHA-256 of `arrays.npz`. Numerical failures contain
only `manifest.json` with empty array metadata and null result measurements.

| Model | Array | Shape | Unit and location |
| --- | --- | --- | --- |
| Beam | `x`, `deflection`, `slope` | `(elements+1,)` | m, m, rad at nodes |
| Beam | `root_force`, `root_moment` | `(1,)` each | N and N·m at the root |
| Plate | `x`, `y` | `(nx+1,)`, `(ny+1,)` | m along the respective coordinate axis |
| Plate | `deflection`, `beta_x`, `beta_y` | `(ny+1, nx+1)` | m, rad, rad at nodes |
| Plate | `reaction_force`, `reaction_moment_x_dof`, `reaction_moment_y_dof` | `(ny+1, nx+1)` | N, N·m, N·m, conjugate to `w`, `beta_x`, `beta_y` |

Plate grids use `[y, x]` indexing. The `beta` components follow the shear
convention `grad(w) - beta`. Reaction moments follow the associated generalized
DOFs. See the [method notes](methods.md) for signs and boundary conventions.

Schema 1.7 adds `spatial_structure` declarations with `frame3d` members; use
`anf.model.validate_frame3d_model` and `anf.elements.frame3d.solve_frame3d`.
The result is returned in memory and is not an artifact.

Schema 1.8 adds `flat_plate_field` declarations; use
`anf.model.validate_flat_field_model` and `anf.fields.solve_flat_field`. The
result is returned in memory and is not an artifact.

Schema 1.9 adds `laminated_plate` declarations; use
`anf.model.validate_laminated_plate_model` and
`anf.laminates.solve_laminated_plate`. The material block is a laminate stack
(1..64 plies with inline materials, per-ply orientations and optional
`transverse_shear_13`/`transverse_shear_23`); the model-level thickness is
derived from the ply stack; does not exist as a field. The result is
returned in memory and is not an artifact.

Schema 1.10 adds `stiffened_plate` declarations; use
`anf.model.validate_stiffened_plate_model` and
`anf.coupling.assemble_coupled_structure`. The model carries the schema 1.8
homogeneous plate material plus a required `stiffeners` array of 1..16
single-direction eccentric beam rib lines (inline frame3d-style sections,
timoshenko default or euler theory); the field basis is the identity (no
`orientation` field exists) and a laminate material stays in schema 1.9. The
result is returned in memory and is not an artifact.

Schema 1.11 adds `solid_block` declarations; use
`anf.model.validate_solid_model` and `anf.solid.solve_solid`. The model is
one structured axis-aligned block at the origin (extents `lx/ly/lz`,
uniform segment counts `nx/ny/nz` from 1 to 99, 600-node / 1800-DOF cap,
identity basis with no `orientation` or `origin` field) with an isotropic
material (`-1 < nu < 0.5`). Supports are face component sets plus per-node
prescribed displacements; loads are nodal force envelopes, face pressures
(positive against the outward normal) and one uniform body force. The
result and the `anf.solid.recover_solid_field` stress field are returned
in memory and are not artifacts.

Schema 1.12 adds `nonlinear_structure` declarations; use
`anf.nonlinear.validate_nonlinear_structure_model` and
`anf.nonlinear.solve_load_steps`. The model reuses the planar structure
fields (named nodes, `truss2d`/`frame2d` members without subdivisions or
end connections, zero-restraint supports) and accepts conservative nodal
loads only (`fx`/`fy`, `mz` at frame nodes). The analysis block carries
the load levels and iteration budget (`steps`, `residual_tolerance`,
`max_iterations`, `max_halvings`) and is part of the canonical input hash.
The result is returned in memory and is not an artifact.

Schema 1.13 adds `plastic_solid` declarations; use
`anf.nonlinear.validate_plastic_solid_model` and
`anf.nonlinear.solve_plastic_solid`. The model reuses the schema 1.11
solid-block fields with the J2 material block (`kind: "j2"`,
`yield_stress`, `hardening_modulus` defaulting to 0 = perfect
plasticity). The analysis block follows schema 1.12 (`steps`,
`residual_tolerance`, `max_iterations`, `max_halvings`) and the level
ladder scales loads and prescribed displacement values together; the
options are part of the canonical input hash. The result carries the
per-Gauss-point stress, plastic strain and equivalent plastic strain
fields and is returned in memory, not an artifact.

Schema 1.14 adds continuation control to `nonlinear_structure`
declarations; use `anf.nonlinear.validate_continuation_model` and
`anf.nonlinear.follow_equilibrium_path`. The model reuses the schema 1.12
fields verbatim (named nodes, `truss2d`/`frame2d` members, zero-restraint
supports, conservative nodal loads); the analysis block carries a
`control` object — `type: "arc_length"`, `arc_length`, optional
`min_arc_length`/`max_arc_length` (defaulting to a fixed step),
`target_load_factor` (default 1.0), `max_steps` (default 500), and the
1.12 chassis fields `residual_tolerance`, `max_iterations`,
`max_halvings`. The control block is part of the canonical input hash.
The result is an in-memory path record — one entry per committed step
carrying the load factor, arc length, load increment, iteration count,
residual, constraint residual and the full displacement — and is not an
artifact.

Schema 1.15 adds `laminated_plate_zz` declarations; use
`anf.model.validate_laminated_plate_zz_model` and
`anf.zigzag.solve_laminated_plate_zigzag`. The model is one coplanar
rectangle (`lx`/`ly`, element counts `nx >= 2` and `ny >= 1`, a 2400-DOF
cap; a one-element-wide row is the strip calibre of the
cylindrical-bending battery) with a bottom-to-top stack of 2..8
equal-thickness cross-ply plies at exactly 0 or 90 degrees, inline
isotropic or orthotropic materials and per-ply transverse shear moduli.
Supports are a bending rule (`clamped` or `hard_simply_supported`), an
in-plane mount (`minimal`, `edge_fixed` or `prescribed_only`) and per-node
prescribed values over the 25 zig-zag DOF names (`ux0..ux3`, `cx1..cx7`,
`uy0..uy3`, `cy1..cy7`, `w` — the hats exist up to the interior interfaces
of the actual ply count). The result carries per-ply surface stresses and
transverse shear and is returned in memory, not an artifact;
`anf.zigzag.recover_zz_field` returns the `ZZField` through-thickness
profiles of a solve (also in memory).

Schema 1.16 adds the free-vibration `laminated_plate_zz` declarations; use
`anf.model.validate_laminated_plate_zz_modal_model` and
`anf.zigzag.solve_laminated_plate_zigzag_modal`. The model block is the
1.15 envelope with one required addition: every ply states its `density`
in kg/m^3 (a modal declaration carries mass). The analysis block is
`{"type": "modal", "modes": n}` with `n` from 1 to 20 (default 6); the
loads block is empty (the 1.4 precedent) and every prescribed support
value must be zero (the 1.6 precedent). The solve returns the in-memory
`PlateZigZagModalResult` — mass-normalized physical modes over the
full-layout DOF labels (`"node3/uy1"`), frequencies, per-mode eigenpair
residuals and `spurious_mode_count`, the leading ghost prefix of the
ascending spectrum (membrane modes whose mass-weighted `w` kinetic share
is below 0.05, counted before the first returned mode). The result
serializes as a versioned `modal-results-v1.16` artifact directory —
`anf.zigzag.save_zigzag_modal_result` publishes the manifest last and
`anf.zigzag.load_zigzag_modal_result` revalidates the declaration, the
input hash, the DOF label order, the array shapes and the array digest;
no CLI or MCP surface ships with this schema.

Schema 1.17 adds the linear-buckling `laminated_plate_zz` declarations;
use `anf.model.validate_laminated_plate_zz_buckling_model` and
`anf.zigzag.solve_laminated_plate_zigzag_buckling`. The model block is
the 1.15 envelope unchanged (buckling carries no mass, so no `density`);
the loads block carries exactly one entry, the in-plane compressive line
load `compression_nx` in N/m (compression positive); the analysis block
is `{"type": "buckling", "modes": n}` with `n` from 1 to 20 (default 3)
and every prescribed support value must be zero. The supports must leave
the uniform pre-buckling shortening realizable: `ux0` may be fixed on the
x = 0 column only, so `bending` is `hard_simply_supported` (`clamped` and
`inplane_mount: edge_fixed` are `unsupported_constraint`, as is a
prescribed `ux0` off that column). The solve returns the in-memory
`PlateZigZagBucklingResult` — the critical compressive line load per
classified half-wave mode with its `half_waves`, the full-layout modes,
per-mode eigenpair residuals, `spurious_mode_count` (the leading ghost
prefix of the ascending spectrum), the recovered pre-buckling stresses
and `preload_residual`. The classifier is the strip calibre and both
schema bending rules pin the rows it reads: a declaration returns the
honest empty-truncated result (`mode_count` 0, `truncated` true, the
`buckling_unclassifiable_modes` diagnostic when bending-dominated modes
were present), and the classified capability is the battery's. The share
is thickness-normalized, so it does not depend on the unit system. The
result
serializes as a versioned `buckling-results-v1.17` artifact directory —
`anf.zigzag.save_zigzag_buckling_result` publishes the manifest last and
`anf.zigzag.load_zigzag_buckling_result` revalidates the declaration, the
input hash, the DOF label order, the array shapes, the array digest and
the value ranges (finite arrays, positive critical loads, nonnegative
residuals, compressive pre-buckling stresses, the diagnostics vocabulary);
no CLI or MCP surface
ships with this schema.

The reader checks model-derived array names, shapes, units and positions,
then compares member lengths and NPY headers before loading numeric data.
Arrays use C-order little-endian float64 in NPY 1.0 members of a single-volume
ZIP, with stored or deflated data and complete local headers. The manifest
limit is 1 MiB, the archive and expanded data limits are 64 MiB each, and
the reader allows at most 32 members, 1,000,000 elements per array and
10 KiB per NPY header. Members stay in memory and the loader disables pickle.
Source distributions include the JSON schemas. Installed wheels provide the
same validation and analysis through the Python modules.
