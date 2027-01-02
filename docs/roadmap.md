# Research roadmap

The package covers beams, rectangular plates, planar and spatial frames,
composite, laminated and stiffened plates, solid blocks, geometrically
nonlinear statics and small-strain plasticity. The sections below record
the capabilities by version and outline future research. See
[CONTRIBUTING](../CONTRIBUTING.md) for contributions.

## Maintenance iteration

- Reproducible cantilever, thick-plate convergence and thin-plate locking examples.
- Wheel and source distribution installation tests on Linux Python 3.11/3.12
  and Windows Python 3.12.
- Dependency advisory checking and reviewed dependency/Actions update PRs.
- Fine-mesh beam conditioning investigated: on very fine cantilever meshes the
  free-DOF residual gate reaches the floating-point cancellation floor of the
  residual computation itself — a rounding bound, not a solver divergence. The
  declared model-size cap keeps solves where the residual gate stays meaningful;
  analytical displacement and force balance remain the cross-checks.

The 0.1.0a3 prerelease includes verification reports and rectangular MITC4.
Both public distributions were downloaded, checked against the approved CI
build and installed again.
[Prerelease](https://github.com/lynxpurr/ai-native-fem/releases/tag/v0.1.0a3) ·
[Release policy](release-policy.md)

## Versioned models and results in 0.1.0a4

The [0.1.0a4 release notes](releases/0.1.0a4.md) describe the shared analysis
workflow for the existing beam and rectangular plate solvers. Use versioned
SI model files and JSON/NPZ result artifacts from
[Python](model-format.md) or the [installed command line](cli.md).
[Mesh convergence reports](convergence.md) record each mesh, reference
comparison and failure for replay. The [optional local MCP server](mcp.md)
exposes these operations over stdio.

## Planar structures and research workflow in 0.1.0a5

The [0.1.0a5 release notes](releases/0.1.0a5.md) add the R2 structural statics
and research workflow:

- Schema 1.1 planar truss and Euler–Bernoulli frame statics with dense
  assembly, prescribed displacements, reactions and local member-end actions.
- Schema 1.2 named load cases, self-weight, trapezoidal member loads and
  explicit linear combinations, with member force envelopes.
- Schema 1.3 frame end releases and rotational springs.
- An optional SciPy sparse backend with the same fingerprints and verification
  semantics as the dense solver.
- Cantilever parameter grids and local finite-difference sensitivity with
  checkpoint/resume and retained failures.
- Native mesh documents for planar members and uniform rectangular plates,
  plus deterministic line and rectangle generation. External mesh formats
  remain unsupported.

The CLI and MCP accept schema 1.0 and 1.1 single-solve declarations. Schema
1.2/1.3 batch runs, parameter studies and native mesh import are Python
interfaces. The package stays small-displacement outside the planar frame family:
3D beam-solid coupling, shells and unstructured or imported solid meshes
are not included. Geometric nonlinearity is included for planar truss/frame
models under conservative nodal loads (schema 1.12); nonlinear materials
are included for small-strain J2 plasticity on the solid block (schema
1.13, associative flow, isotropic linear hardening, closed-form radial
return). Arc-length path following, follower loads, finite-strain
formulations and kinematic hardening remain out. Harmonic and transient
dynamics are Python-only (see below).

## Modal analysis in 0.1.0a6

The [0.1.0a6 release notes](releases/0.1.0a6.md) add schema 1.4 planar
consistent-mass modal analysis:

- `assemble_mass` for `truss2d`/`frame2d`, including transverse translational
  inertia and the Hermite frame mass.
- Dense generalized eigensolver within the 600-DOF planar cap, mass-normalized
  modes, frequencies, residuals and rigid-mode classification.
- Versioned modal artifacts with DOF labels and truncation diagnostics.
- Python-only access through the `sparse` extra; the CLI and MCP do not expose
  mode analysis.

Plate mass matrices, shear deformation, rotary inertia and a sparse modal path
remain separate designs.

## Forced dynamics in 0.1.0a7

The [0.1.0a7 release notes](releases/0.1.0a7.md) add planar harmonic response
and linear Newmark transients:

- complex amplitude/phase harmonic loads, direct per-frequency factorization and
  magnitude/phase results with conditioning diagnostics;
- uniform transient grids, `constant`/`ramp`/`harmonic` presets, nonzero initial
  state, complete `u`/`v`/`a` and energy histories with summary peaks;
- versioned response artifacts and explicit frequency, step and DOF-time
  budgets.

Reaction recovery, response spectra, modal damping ratios, nonlinear Newmark,
array or table force histories, variable time steps and a modal-superposition
harmonic path remain separate designs.

## Elastic buckling in 0.1.0a8

Schema 1.6 adds linearized elastic bifurcation for planar trusses and frames:

- the declared nodal load is the reference preload, and the solver reports
  positive load factors, K-orthonormal modes and eigenpair residuals;
- the geometric stiffness uses the axial preload only (tension positive), with
  Euler anchors for fixed-free, pinned-pinned and fixed-fixed columns;
- mechanisms, tension-only states and non-converged eigenpairs are rejected
  instead of producing a factor.

Nonlinear capacity, post-buckling paths, imperfection sensitivity, plate/shell
and lateral-torsional buckling, result artifacts and CLI/MCP entries remain
separate designs.

## Offline result viewer in 0.1.0a9

`anf view` exports a standalone HTML report for saved schema 1.0/1.1 static
artifacts and schema 1.4 modal artifacts. The static report shows the original
and deformed meshes, fields, loads, and supports. The modal report adds mode
selection, frequencies, relative residuals, and illustrative playback.

## Transient displacement history in 0.1.0a10

`anf view` also exports a standalone HTML report for saved schema 1.5 transient
artifacts. The report shows the saved translation or rotation of one degree of
freedom against absolute time and marks the first sample at the absolute peak.
Batch results, frequency response and buckling still require separate artifact
views.

## Optional local service in 0.1.0a11

`anf-service` serves the static analysis entry point over loopback HTTP/JSON.
One job runs at a time in an isolated worker process, up to 16 wait, and each
job ends `succeeded`, `failed` or `cancelled` with a saved artifact or a
diagnostic. The service needs no extra, binds `127.0.0.1` only and requires a
per-run bearer token. The CLI and the MCP server run without it. Batch load
cases, modal, harmonic, transient and buckling analyses, studies and parameter
grids remain out of its scope.

## Maintenance release in 0.1.0a12

0.1.0a12 fixes worker cleanup in the MCP server on Windows: each tool call runs
in a worker process, and the server now starts the real interpreter so a
timeout or cancellation ends the worker and removes its staging directory. It
also records the verified mesh range of the beam model: the 1e-8 free-DOF
residual gate is met up to 124 elements, and the 200-element limit is a
model-size cap rather than a verified accuracy range. No API or schema changes.

## Spatial frames in 0.1.0a13

Schema 1.7 adds two-node spatial frame members with six global DOFs per node.
Euler and exact-interpolated Timoshenko bending are selectable per member,
St. Venant torsion uses an explicit `j` that is independent of the mass polar
moment `ip`, and local `rx`/`ry`/`rz` releases or rotational springs are
condensed at the member ends. The static result stays in memory. Distributed
loads, offsets, warping, 3D dynamics and artifacts remain out of scope.

## Flat composite fields in 0.1.0a14

Schema 1.8 adds one coplanar rectangular composite field: a bilinear Q4
plane-stress membrane with an isotropic or orthotropic material and a rotated
material axis, combined with the plate bending block on the same nodes. The
five field-axis DOFs per node are `[u, v, w, beta_x, beta_y]` with no drilling
DOF, the membrane uses full 2x2 Gauss integration and keeps its documented
parasitic-shear limitation, and membrane forces and plate moments stay
separate labels. The static result is in memory. Non-coplanar assemblies,
drilling DOFs, general quadrilaterals, bending-extension coupling, laminates,
eccentric stiffeners, separate `G13`/`G23`, edge tractions, body forces and
artifacts remain out of scope.

## Laminated plates in 0.1.0a15

Schema 1.9 adds one coplanar rectangular laminated plate: a bottom-to-top
stack of 1..64 constant-thickness plies with inline isotropic or orthotropic
materials, per-ply orientations in `[-180, 180)` degrees and optional
separated transverse shear moduli, solved by the fully coupled FSDT element
(`K_mb = -integral(B_m^T C B_b)`, unsymmetric layups keep the coupling
matrix). The reported moments are kappa-conjugate (`M = -C eps0 + D kappa`,
reducing to the schema 1.8 `D kappa` for symmetric stacks) and per-ply
stresses are constitutive recoveries at the ply surfaces. A single scalar
shear factor multiplies the 2x2 shear integral, the default `q4_full`
formulation shear-locks on thin plates (an explicit limitation; use
`mitc4_rectangle`), and the total thickness is derived from the ply stack.
The static result is in memory. Interlaminar three-dimensional equilibrium,
variable-thickness stacks, folded geometry, thermal or moisture loads,
angle-ply closed-form references and artifacts remain out of scope.

## Stiffened plates in 0.1.0a16

Schema 1.10 adds eccentrically stiffened rectangular plates: 1..16 beam ribs
of a single direction, each a frame3d line at height `z = e` whose nodes
coincide with the plate mesh nodes, tied by six exact rigid-offset
multi-point constraint rows per node (three arm translations, two in-plane
rotation equalities and the drilling stitch, with the last node
positive-oriented). All beam DOFs are slaves and the coupled system
assembles by exact elimination `K_cond = K_plate + T^T K_beam T` (no penalty
factors; the Lagrange form is a design-time cross-check only), so a model
with no rib is bit-identical to the schema 1.8 solver. The rib theory
defaults to timoshenko (an euler rib records its mesh-refinement
deviation). The result is in memory with a per-rib interface recovery. A
laminate plate stays in schema 1.9; crossing rib directions, duplicate
lines, beam-solid coupling, curved shells and multi-interface constraint
DAGs remain out of scope.

## Solid blocks in 0.1.0a17

Schema 1.11 adds one structured axis-aligned hexahedral block of fully
integrated 8-node Hex8 elements under small-strain linear elasticity:
uniform segment counts (600 nodes / 1800 DOFs cap), an isotropic material,
face supports, per-node prescribed displacements, nodal forces, face
pressures and a uniform body force. The solve inherits the schema 1.8
semantics verbatim (stability gate, unscaled dense solve, residual gate,
fixed-row reactions, energy bracket order) with an optional
structural-gated sparse backend. `recover_solid_field` returns per-element
Gauss-point and corner stresses with their own labels — never averaged
across elements. Shear and volumetric locking stay explicit: the slender
and near-incompressible record rows with their visibility gates document
the limitation, and nu approaching 0.5 has a measured residual-gate
failure boundary. Imported meshes, mixed cell types, orthotropic or
laminated 3D and any stabilization coefficient remain out of scope.

## Geometrically nonlinear statics in 0.1.0a18

Schema 1.12 adds geometrically nonlinear statics for planar truss and
frame models under conservative nodal loads:

- length-corrected corotational members whose deformation measures are the
  chord stretch and the relative end rotations, objective to machine
  precision under rigid rotation, with the curvature bulge keeping bent
  members free of spurious membrane locking;
- load-stepped full-step Newton with a displacement safeguard, level
  halving and rollback to the last committed equilibrium; a final level
  committed short of the request is a clear non-convergence;
- an in-memory result with a per-level iteration history and member end
  actions that never claims verification.

Follower loads, member line loads, end releases, 3D members, finite strain
and arc-length path following remain separate designs.

## Small-strain J2 plasticity in 0.1.0a19

Schema 1.13 adds small-strain associative von Mises plasticity with
isotropic linear hardening on the schema 1.11 solid block:

- an exact closed-form radial return whose consistent (algorithmic)
  tangent keeps the global Newton iteration quadratically convergent;
- the nonlinear-beam chassis discipline — total-load equilibrium per
  level, safeguarded steps, halving and rollback — with per-Gauss-point
  state commit and rollback;
- an in-memory result with Gauss-point stress and plastic-strain fields
  and energy bookkeeping.

Finite strain, kinematic hardening, plane-stress J2 and arc-length path
following remain separate designs.

## Arc-length continuation in 0.1.0a20

Schema 1.14 adds continuation control to the planar nonlinear models:

- the spherical (Crisfield) constraint on the nonlinear-frame residual
  metric with the model-derived load scale
  `psi = ||S K0^-1 R||` (no user knob), satisfied to machine precision
  at every committed step;
- a secant predictor (tangent first step) that keeps its direction
  through load-factor turning points, and a quadratic corrector with the
  cosine root rule — a negative discriminant fails the step;
- grow-only step-size adaptivity with failure-triggered shrinking,
  halving retry and rollback; arc length makes no load-target promise
  (a healthy trace that exhausts its step budget ends `converged`);
- an in-memory per-step path record and the finite-strain research
  record (`docs/research/nonlinear-formulation.md`).

Follower loads, bifurcation branch switching, plastic-softening tracing
and the finite-strain combination remain separate designs.

## External benchmark comparison in 0.1.0a21

The benchmark layer turns published benchmark observations into a
registered, replayable contract:

- a case key (publication, revision, test id, variant) with observables
  in units, physical locations and sign conventions, a reconstruction
  fidelity statement and a selection rule frozen before solving;
  diagnostic variants carry their own identity and never claim accuracy;
- a named catalogue that rejects unsupported physics deterministically
  (thermal, curved shells, skew and perforated geometries, plate
  vibration) instead of approximating it;
- repeated-frequency spectra compared through reference-side clusters
  with count-preserving monotone assignment, and path events (crossings
  and peaks) extracted from committed continuation steps with bracketing
  evidence — a verdict needs a unique match under the declared rule, and
  ambiguity declines while listing every candidate.

No NAFEMS case is registered in this release: the accepted design
requires source cards citing the original P18 (TNSB rev 3) and NNB
(rev 1) editions before any target values and thresholds freeze, and the
exploratory review numbers set no gates. The registry ships empty and
the two designed slots stay marked candidate.

## Registered benchmark cases in 0.1.0a22

The first three cases enter `BENCHMARK_REGISTRY` under the amended
source basis (public republications plus independent derivation; the
originals are not in hand and were not purchased):

- FV2, the pin-ended double cross: sixteen frequencies in four theory
  clusters (multiplicity 1/7/1/7) against the Euler–Bernoulli closed
  form derived in the methods record, corroborated by four independent
  public republications to better than `3e-5`;
- NL7, the Lee frame: loaded-node deflection at load factor 18.552 on
  the descending branch past the first turn and at 31.887 on the final
  rise, registered from the published `d` values with per-case rounding
  budgets.

The committee finite-element target columns of FV2 remain unregistered
(single open source).

## Teacher datasets and projection POD in 0.1.0a23

The data line opens with the teacher inside the repository: the released
mitc4 plate solver generates frozen-grid datasets recorded in a manifest
contract (stable-field digests, environment block, machine-readable
parameter-stratified folds with no randomness, failed samples kept and
never fitted). `fit_pod` selects the smallest rank whose worst
validation-fold per-point projection error meets the frozen `1e-4` —
energy fractions are recorded in parallel and are never the criterion —
and `evaluate_rom` projects an FEM deflection field with prior
`isfinite` box checks (`not_fit` > `outside_domain` >
`reconstructed`). The layer deliberately contains **no
parameter-to-field prediction operator**: that question, and the neural
surrogates behind it, is the next gate's. The verdict vocabulary stays
disjoint from the verification four states, and the 1e-4 threshold is a
teacher-consistency figure, not physical accuracy.

## Predictive POD surrogates in 0.1.0a24

Parameter-to-field prediction arrives on the 0.1.0a23 contracts:
snapshots are normalized by the Kirchhoff bending scale `q·lx⁴/(E·t³)`
before the SVD (the raw variant fails by three orders of magnitude —
archived design probes), the rank is selected on the validation fold in
physical space with a train-only selection SVD, and two numpy-only
regressors compete on the coefficients: a fixed-dictionary ridge and a
manual-backprop `tanh(8)` MLP with frozen hyperparameters. Acceptance
bounds were frozen from probe measurements before implementation
(ridge ≤ 6e-2, MLP ≤ 1.5e-2 worst per-point on the test fold, rel-L2 in
parallel); pressure is analytic through the scale (exact zero field at
q=0, exact sign flip for negative q, deterministic rejection on
overflow). Predictions are versioned `pod-prediction-v1`, always carry
`is_estimate: true` and never impersonate verified solutions; weights
and bases are never distributed — everything fits on site, numpy only.

## Zig-zag laminated plates in 0.2.0

Schema 1.15 opens the post-0.1.0 surface with one coplanar rectangular
zig-zag laminated plate: the in-plane displacements expand through the
thickness as the smooth global cubic plus free piecewise-affine hats of
the interior interfaces (2..8 equal-thickness cross-ply plies at exactly
0 or 90 degrees, `2n + 7` DOFs per node, a 2400-DOF cap, `ny = 1` the
strip calibre of the cylindrical-bending battery). The frozen battery
binds the thick domain — tau profile shape L2 <= 12% at a/h = 4 for the
palindromic pair (measured 10.71/8.81%), w_hat <= 5% (worst 3.52%) and
recovered sigma_z <= 2% (0.90/0.61%) — while the thin-end tau
degradation (479% at a/h = 100) is a documented family limitation,
recorded per cell, not a gate. The transverse normal stress is an
equilibrium recovery (integrated from the traction-free top face,
closed on the loaded bottom face by the applied pressure), never a
constitutive output: the constitutive value blows up in the thin limit.
The module ships an in-memory result with no artifact, CLI or MCP
surface; see [Zig-zag laminated
plates](methods.md#zig-zag-laminated-plates).

## Zig-zag modal analysis in 0.3.0

Schema 1.16 opens the modal surface of the zig-zag family: the same
element as the 1.15 statics with a consistent mass (the companion
assembly on the same Gauss skeleton, per-ply densities, rotary inertia
included, no reduction), a dense constrained generalized eigensolve under
the family's 2400-DOF cap, and the ghost classifier on the mass-weighted
`w` kinetic energy share — membrane ghosts of the ascending spectrum
count in `spurious_mode_count` (a leading prefix below 0.05 before the
first returned physical mode, physical modes above 0.9) and are never
returned. The frozen battery covers the two palindromic stacks
([0/90/0] at nx = 91, [0/90/90/0] at nx = 79 — the cap-conforming
maxima) over a/h {4, 10, 20, 50, 100} against a clean-room elastodynamic
strip reference: omega_1 closed loop within 0.5% (1.5% at a/h = 100,
measured worst +1.04%), the mode-shape z-profile closure within 3e-2 at
a/h = 4 and 5e-3 beyond (measured worst 2.74e-2), eigenpair residuals
(the 1.4 exact form) within 2e-8/2e-7 by calibre. Asymmetric stacks are
out of scope — the B-coupled membrane component admits no isolating pin
mount (a support-isolation limit of the eigenproblem, recorded in the
SPEC, not a discretization defect). Results serialize as versioned
`modal-results-v1.16` artifacts through the family module (manifest
published last, arrays digest-checked, the reader pinning schema 1.16);
no CLI or MCP surface. See [Zig-zag modal
analysis](methods.md#zig-zag-modal-analysis).

## Zig-zag buckling analysis in 0.4.0

Schema 1.17 opens the linear buckling surface of the zig-zag family: the
same element as the 1.15 statics with the geometric stiffness of the
recovered pre-buckling membrane state (the declared `compression_nx` as
consistent end-line loads under the y-symmetric uniform idealization,
`sigma_x0` per element and ply, `K_g = integral sigma_x0 G^T G dV`), a
dense generalized eigensolve `K phi = lambda G phi` with `G = -K_g` under
the family's 2400-DOF cap, and the strip-calibre classifier — the
thickness-normalized `w` share at 0.2 as the ghost filter (the share
does not follow the length unit), the bottom/top-row correlation at 0.8
as the y-symmetry test, the bottom-row half-wave count as `m`. The
frozen battery covers the two palindromic stacks ([0/90/0] at nx = 91,
[0/90/90/0] at nx = 79) over a/h {4, 10, 20, 50, 100} against a
clean-room initial-stress strip reference: the m = 1 critical load within
1.5% thick, 0.5% at a/h 10 and 20, 1.5% at 50 and 5% at 100 (measured
worst +2.42%), the m = 2 / m = 3 closures within 2.5% / 1.5% / 5.5%,
eigenpair residuals within 2e-7 and the pre-buckling stress recovery
within 1e-9 of the analytic uniform field. Both schema bending rules pin
the boundary `w` ring the classifier reads, so a declaration returns the
honest empty result (`mode_count 0`, `truncated` true, the
`buckling_unclassifiable_modes` diagnostic when bending-dominated modes
are present) and the supports must leave the uniform shortening
realizable (`ux0` fixed on the x = 0 column only); the classified
capability is the battery's through the internal entry, and a classifier
for pattern-mounted plates is a later design block. Results serialize as
versioned `buckling-results-v1.17` artifacts through the family module
(manifest published last, arrays digest-checked, the reader revalidating
the envelope, the input hash, the DOF labels, the array shapes and the
value ranges); no CLI or MCP surface. See [Zig-zag buckling
analysis](methods.md#zig-zag-buckling-analysis) and [the buckling
guide](buckling.md#zig-zag-laminated-plates-schema-117).

## Plate research

The rectangular MITC4 implementation covers hard simply supported edges under
uniform pressure. The fully integrated Q4 remains the default and provides a
locking comparison. Extending MITC4 to clamped edges or general quadrilaterals
requires separate derivation and independent verification.

Additional material models, shells and higher-order formulations require separate
source review, mathematical specification and validation before inclusion.

## Planned research

- **Advanced nonlinearity.** Follower loads for post-limit response on
  the continuation chassis (arc-length path following shipped with
  0.1.0a20); the finite-strain program per the research record.
- **Registered benchmark cases.** Further catalogue slots (NL5, NL1,
  R0003) follow their own design questions (FV2 and NL7 registered in
  0.1.0a22 under the amended source basis); the committee FE target
  columns of FV2 wait on a second open source.
- **Beyond small strain.** Finite-strain formulations and kinematic
  hardening, extending the corotational members and the J2 module.
- **Refined elements.** MITC4 for clamped edges and general quadrilaterals
  with independent verification.
- **Data and surrogates.** Neural-operator experiments (FNO, DeepONet)
  against the same frozen dataset/fold/metric contracts as the shipped
  ridge and MLP baselines (prediction itself shipped with 0.1.0a24),
  including training and data-generation cost in every comparison.

## Convergence to 0.1.0

The prerelease chain (0.1.0a3 through 0.1.0a24) closes with v0.1.0, the
first non-prerelease version: the documented interface and schema surfaces
freeze there under the [release policy](release-policy.md#stable-releases),
bugfixes ride 0.1.x, and surface changes wait for 0.2.0. The planned-research
entries above are candidates for that later work, not for the frozen surface.
