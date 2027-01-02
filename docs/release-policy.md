# Release policy

## Review the candidate

Start a feature pull request against `develop`. Review the full diff and any
new commits against the public baseline. Update the
[exact file inventory](../.github/workflows/release-files.json) when paths
change. Its groups list repository-only files, installed Python sources,
licenses, and additional sdist files such as tests and examples. Review any
new model data or third-party resources individually before adding them.

Record the origin and distribution rights of each changed path, including any
third-party material or dependency and its license obligations. Keep detailed
source cards and review receipts in the maintainer's internal records. Review
the proposed public refs and run a secret scan before publication. GitHub
secret scanning and push protection and the dependency-advisory workflow
remain part of the checks.

Review numerical evidence independently. For a new or changed method, record
the independent reference, tested domain, error budget and observed errors.
Keep the installed regression suite and examples passing. A passing suite
does not establish source rights. See the
[method notes](methods.md) and [validation record](validation.md).

## Supported interfaces

| Entry point | Scope |
| --- | --- |
| `anf.Beam`, `anf.BeamResult`, `anf.solve_cantilever` | Linear Euler–Bernoulli bending of a cantilever in one plane, with a tip force and/or uniform line load. |
| `anf.Plate`, `anf.PlateResult`, `anf.solve_plate` | Linear Reissner–Mindlin bending under uniform pressure on axis-aligned rectangles. The default `q4_full` supports clamped and hard simply supported edges and can lock on thin plates. `mitc4_rectangle` requires hard simple support. |
| `anf.verification.verify_cantilever`, `verify_plate`, `evaluate_checks`, `input_parameters` | Opt-in verification with report schema 1.0, an input fingerprint and applicability checks. Automatic MITC4 reports check the residual and leave successful solves `solved_unverified`. |
| `anf.verification.VerificationReport`, `VerificationCheck`, `ReferenceKind`, `ReferenceRecord`, `REFERENCE_REGISTRY` | Report serialization and the bundled read-only reference registry described in the [verification guide](verification.md). |
| `anf.elements.Truss2D`, `anf.elements.Frame2D`, `anf.structures.solve_structure` | Linear elastic planar truss and Euler–Bernoulli frame statics with dense assembly, prescribed displacements and local member-end actions. [Planar structure guide](frame2d.md) |
| `anf.elements.Frame3D`, `anf.model.validate_frame3d_model`, `anf.elements.frame3d.solve_frame3d`, `anf.sections.Section` | Linear elastic spatial frame statics for schema 1.7: Euler–Bernoulli and Timoshenko members with per-member local axes, `Section.from_circle` constants, rotational end releases and springs (translational rejected), exact condensation of released DOF and local end actions in the result contract. Results are returned as Python objects; there is no artifact, CLI, MCP or viewer surface in this version. [Spatial frame guide](frame3d.md) |
| `anf.model.validate_model`, `canonical_input_hash`, `anf.application.run_analysis` | Static SI declarations, normalized fingerprints and a shared solve entry point. [Beam and plate 1.0](model-format.md) · [Planar structure 1.1](frame2d.md#model-schema-11) |
| `anf.artifacts.save_result`, `load_result` | Write and read versioned result manifests and numeric NPZ arrays. [Result 1.0](model-format.md#read-or-save-a-result-directory) · [Result 1.1](frame2d.md#results-and-sign-convention) |
| `anf validate`, `anf solve`, `anf inspect`, `anf view` | Validate a declaration, write a static analysis result, inspect an artifact or export an offline static, modal, or transient result report. [CLI guide](cli.md) |
| `anf.studies.StudySpec`, `run_convergence`, `anf.reporting.write_report` | Beam and plate mesh studies with replayable JSON, Markdown, SVG and per-mesh results. [Convergence guide](convergence.md) |
| `anf.mesh_io.MeshDocument`, `import_mesh`, `validate_topology`, `anf.meshing.generate_supported_mesh` | Bounded native meshes, deterministic line/rectangle generation and explicit SI model bindings. [Native mesh guide](mesh-io.md) |
| `anf.parameter_studies.ParameterGrid`, `run_parameter_study`, `finite_difference_sensitivity` | Cantilever parameter grids and local finite differences with checkpointed samples, JSON and SVG. [Parameter studies](parameter-studies.md) |
| `anf.dynamics.assemble_mass`, `MassMatrix`, `solve_modes`, `ModalResult`, `ModalSolveError`, `ModalArtifactError`, `anf.application.run_modal` | Consistent-mass planar modal analysis for schema 1.4 trusses and frames, with mass-normalized modes, frequencies and residuals. Requires the `sparse` extra; Python only. [Modal guide](modal.md) |
| `anf.dynamics.save_modal_result`, `load_modal_result` | Versioned modal artifacts with the model fingerprint, DOF labels, array digest, truncation diagnostics and read-only reload. [Modal guide](modal.md#artifacts) |
| `anf.dynamics.harmonic_response`, `transient_response`, `HarmonicResult`, `TransientResult`, `HarmonicSolveError`, `HarmonicArtifactError`, `NewmarkSolveError`, `TransientArtifactError`, `anf.application.run_harmonic`, `run_transient` | Harmonic response and linear Newmark transients with Rayleigh damping for schema 1.5 planar trusses and frames, with backward-error checks and declared frequency, step and DOF-time budgets. Requires the `sparse` extra; Python only. [Forced-response guide](forced-response.md) |
| `anf.dynamics.save_harmonic_result`, `load_harmonic_result`, `save_transient_result`, `load_transient_result` | Versioned harmonic and transient response artifacts with the model fingerprint, DOF labels, array digest and diagnostics; loading rejects a changed digest or input hash. [Forced-response guide](forced-response.md#artifacts) |
| `anf.stability.solve_preload`, `solve_buckling`, `PreloadResult`, `BucklingResult` | Linearized elastic buckling for schema 1.6 planar trusses and frames. The declared nodal load is the reference preload; the solver returns positive load factors, K-orthonormal modes and eigenpair residuals. Requires the `sparse` extra; Python only, with no result artifact. [Buckling guide](buckling.md) |
| `anf.fields.solve_flat_field`, `anf.fields.FlatPlateFields`, `anf.fields.FieldLayout`, `anf.materials.PlaneStressMaterial`, `MaterialInputError`, `MaterialUpdate`, `reduced_stiffness`, `rotated_stiffness`, `voigt_rotations`, `stability_violation` | Linear static membrane plus plate bending on one coplanar rectangle (schema 1.8), with an isotropic or orthotropic plane-stress material and a rotated material axis, nodal forces, uniform pressure and prescribed displacements. In-memory result with separate membrane-force and plate-moment labels; no artifact, CLI or MCP surface. [Flat field kinematics](field-kinematics.md) |
| `anf.laminates.solve_laminated_plate`, `anf.laminates.LaminatedPlate`, `anf.laminates.Ply`, `Laminate`, `laminate_abd`, `ply_transverse_shear` | Linear static FSDT analysis of one rectangular laminate (schema 1.9) with 1..64 constant-thickness plies, per-ply inline isotropic or orthotropic materials and orientations, optional separated G13/G23, nodal forces, uniform pressure and prescribed displacements. Fully coupled membrane-bending element (`B != 0`), kappa-conjugate moments and per-ply surface stresses in an in-memory result; no artifact, CLI or MCP surface. [Laminated plates guide](laminates.md) |
| `anf.coupling.assemble_coupled_structure`, `anf.coupling.StiffenedPlate`, `anf.coupling.InterfaceReport`, `anf.constraints.MPCConstraint`, `anf.constraints.RigidOffset` | Linear static analysis of one rectangular plate with 1..16 eccentric single-direction beam ribs (schema 1.10), tied by exact rigid-offset multi-point constraints and condensed exactly into the plate field (no penalty factors). Isotropic or orthotropic plate materials, nodal forces, uniform pressure, prescribed displacements, timoshenko (default) or euler rib theory. In-memory result with per-rib interface recovery (beam displacement, member end actions, tie force rows); no artifact, CLI or MCP surface. [Coupled plates guide](coupling.md) |
| `anf.solid.solve_solid`, `anf.solid.SolidResult`, `anf.solid.recover_solid_field`, `anf.solid.SolidBox`, `anf.elements.hex8.Hex8Full`, `anf.model.validate_solid_model`, `anf.model.canonical_solid_input_hash` | Linear elastic static analysis of one structured axis-aligned hexahedral block (schema 1.11) with fully integrated 8-node Hex8 elements: face supports, per-node prescribed displacements, nodal forces, face pressures (positive against the outward normal) and a uniform body force; the schema 1.8 solve semantics with an optional structural-gated sparse backend; per-element Gauss and corner stress recovery that never averages across elements. Shear and volumetric locking are declared limitations with recorded visibility gates. In-memory result; no artifact, CLI or MCP surface. [Solid blocks guide](hex8.md) |
| `anf.nonlinear.solve_load_steps`, `anf.nonlinear.NonlinearBeamModel`, `anf.nonlinear.NonlinearResult`, `anf.nonlinear.IterationHistory`, `anf.nonlinear.validate_nonlinear_structure_model`, `anf.nonlinear.canonical_nonlinear_input_hash` | Geometrically nonlinear static analysis of planar truss/frame models under conservative nodal loads (schema 1.12): length-corrected corotational members with machine-precision objectivity, load-stepped full-step Newton with a displacement safeguard, rollback to the last true equilibrium on non-convergence (a final level delivered short is a failure, not a shrunken success) and an unwrapped-rotation ambiguity warning for the one-turn branch limit. In-memory result; no artifact, CLI or MCP surface. [Nonlinear 2D frames guide](nonlinear-beam.md) |
| `anf.nonlinear.solve_plastic_solid`, `anf.nonlinear.PlasticSolidModel`, `anf.nonlinear.PlasticSolidResult`, `anf.nonlinear.validate_plastic_solid_model`, `anf.nonlinear.canonical_plastic_solid_input_hash`, `anf.materials.J2Material`, `anf.materials.MaterialState`, `anf.materials.update_small_strain`, `anf.elements.hex8.hex8_gauss_strain_operators` | Small-strain associative J2 plasticity with isotropic linear hardening (H = 0 legal) on the solid block (schema 1.13): exact closed-form radial return with the consistent tangent, immutable material states, load-stepped Newton with the level-initial-imbalance residual, end-state failure past limit points and bit-identical rollback of the per-Gauss-point states. In-memory result; no artifact, CLI or MCP surface. [Small-strain plasticity guide](small-strain-plasticity.md) |
| `anf.nonlinear.follow_equilibrium_path`, `anf.nonlinear.ContinuationModel`, `anf.nonlinear.ContinuationResult`, `anf.nonlinear.ContinuationStep`, `anf.nonlinear.ArcLengthOptions`, `anf.nonlinear.validate_continuation_model`, `anf.nonlinear.canonical_continuation_input_hash` | Arc-length continuation over the corotational planar models (schema 1.14): the spherical Crisfield constraint on the nonlinear-frame metric with a model-derived load scale, a secant predictor, a quadratic corrector with the cosine root rule, grow-only adaptivity with failure-triggered shrinking and rollback; traces equilibrium paths past limit points with no load-target promise (a healthy step-budget end is `converged`). In-memory path record; no artifact, CLI or MCP surface. [Methods: arc-length continuation](methods.md) |
| `anf.benchmarks.BenchmarkCase`, `BENCHMARK_REGISTRY`, `CATALOGUE`, `require_supported`, `compare_spectrum`, `extract_path_events`, `compare_path_observation`, `PathQuery`, `BenchmarkReport` | Registered external benchmark cases over the released modal and continuation results: a frozen case key (publication/revision/test id/variant, selection rule declared before solving, `@diagnostic-` variants without verdict eligibility), a named catalogue with deterministic rejection of unsupported physics, repeated-frequency cluster comparison with count-preserving monotone assignment, and path event queries whose verdict needs a unique match — ambiguity lists every candidate and stays `solved_unverified`. Schema 1.2 comparison reports separate solve completion from the verdict; the first three cases are registered — the FV2 modal spectrum against a derived closed form and the NL7 Lee-frame branch deflections against corroborated public reference points. Python only; no CLI or MCP surface. [Benchmark guide](benchmarks.md) |
| `anf.rom.GridSpec`, `generate_dataset`, `DatasetManifest`, `SampleRecord`, `assign_folds`, `field_digest`, `fit_pod`, `PodBasis`, `evaluate_rom`, `ProjectionReport`, `GeneratedDataset`, `DEFAULT_SPLIT_PATTERN`, `DEFAULT_THRESHOLD`, `PLATE_MITC4_HSS_V1` | Teacher datasets and projection POD over the released plate solver (schema 1.3 reports): one approved family (`plate_mitc4_hss.v1`, deterministic `unsupported_model_family` rejection otherwise), a frozen dataset manifest with stable-field digests (wall clocks excluded), machine-readable parameter-stratified three-way folds with no randomness, failed teacher samples kept and never fitted, rank selection as the smallest validation-fold per-point error meeting the frozen 1e-4 (energy fractions recorded in parallel, never the criterion), and projection evaluation of an FEM snapshot with prior `isfinite` box checks (`not_fit` > `outside_domain` > `reconstructed`; NaN cannot slip through), zero-load `not_applicable` rows and the energy-floor `scaled_absolute` branch. No prediction operator — parameter-to-field prediction is out of scope by design; the ROM verdicts stay disjoint from the verification four states. Demo datasets regenerate on the fly via `scripts/data_generation`; no data or basis files ship. Python only; no CLI or MCP surface. [ROM data guide](rom-data.md) |
| `anf.rom.fit_surrogate`, `predict_field`, `SurrogateModel`, `FieldPrediction`, `FEATURE_NAMES`, `RIDGE_LAMBDAS`, `MLP_HIDDEN`, `MLP_EPOCHS`, `MLP_LR_GRID`, `MLP_SEED`, `RULE_VERSION`, `SELECTION_CALIBER`, `SCHEMA_VERSION`, `ENERGY_FLOOR`, `ENERGY_METRICS`, `VERDICTS`, `MLP_MOMENTUM` | Predictive POD surrogates on the ANF-022 frozen contracts (schema 1.4 payloads, `pod-prediction-v1`): snapshots normalized by the Kirchhoff bending scale `q·lx⁴/(E·t³)` before the SVD, rank selected on the validation fold in physical space with a train-only selection SVD (1e-4 frozen), final basis and regressor refit on train+validation, test fold untouched by selection. Two numpy-only regressors — a fixed-dictionary ridge (validation-fold λ) and a manual-backprop `tanh(8)` MLP (seed-0 init for weights only, frozen 20000-epoch cap recorded as always hit) — under pre-implementation frozen test-fold bounds (ridge ≤ 6e-2, MLP ≤ 1.5e-2 worst per-point, rel-L2 ≤ 2e-2 in parallel). Pressure is analytic (exact proportionality, exact zero field at q=0, exact sign flip, deterministic rejection on overflow); verdicts share the projection vocabulary with `isfinite` first; every payload pins `is_estimate: true` and stays disjoint from the verification four states. Weights and bases never ship — `scripts/surrogates` fits on site and writes nothing. Python only; no CLI or MCP surface. [Surrogate guide](rom-surrogate.md) |
| `anf.zigzag.solve_laminated_plate_zigzag`, `anf.zigzag.PlateZigZagResult`, `anf.zigzag.ZigZagLayout`, `anf.zigzag.recover_zz_field`, `anf.zigzag.ZZField`, `anf.model.validate_laminated_plate_zz_model`, `anf.model.canonical_laminated_plate_zz_input_hash` | Linear static zig-zag laminated plate analysis of one coplanar rectangle (schema 1.15): in-plane displacements expanded through the thickness as the smooth global cubic plus free hats of the interior interfaces (2..8 equal-thickness cross-ply plies at exactly 0 or 90 degrees, `2n + 7` DOFs per node, a 2400-DOF cap, `ny = 1` the strip calibre), bending rules with an in-plane mount and per-node prescribed values, nodal forces and uniform pressure, per-ply surface stresses and transverse shear (constitutive recovery at the element centre) and the equilibrium-recovered `ZZField` through-thickness profiles — `sigma_z` integrated from the traction-free top face, never the constitutive value. In-memory result; no CLI or MCP surface. [Zig-zag laminated plates](methods.md#zig-zag-laminated-plates) |
| `anf.zigzag.solve_laminated_plate_zigzag_modal`, `anf.zigzag.PlateZigZagModalResult`, `anf.zigzag.ZigZagModalSolveError`, `anf.zigzag.save_zigzag_modal_result`, `anf.zigzag.load_zigzag_modal_result`, `anf.zigzag.zigzag_element_mass`, `anf.model.validate_laminated_plate_zz_modal_model`, `anf.model.canonical_laminated_plate_zz_modal_input_hash` | Free-vibration modal analysis of the zig-zag laminated plate family (schema 1.16, the 1.15 envelope plus a required per-ply density, no loads, zero-only prescriptions, `modes` 1..20 default 6): the consistent mass as the companion assembly of the stiffness element on the same Gauss skeleton, rotary inertia included, a dense constrained generalized eigensolve, the ghost classifier on the mass-weighted `w` kinetic energy share (`spurious_mode_count`, a leading prefix below 0.05, physical modes above 0.9), mass-normalized modes over the full-layout DOF labels and the 1.4-family eigenpair residual, sign convention and error codes. Versioned `modal-results-v1.16` artifacts through the family module (manifest published last, arrays digest-checked, schema pinned to 1.16); no CLI or MCP surface. [Zig-zag modal analysis](methods.md#zig-zag-modal-analysis) |
| `anf.zigzag.solve_laminated_plate_zigzag_buckling`, `anf.zigzag.PlateZigZagBucklingResult`, `anf.zigzag.ZigZagBucklingSolveError`, `anf.zigzag.save_zigzag_buckling_result`, `anf.zigzag.load_zigzag_buckling_result`, `anf.zigzag.zigzag_element_geometric`, `anf.model.validate_laminated_plate_zz_buckling_model`, `anf.model.canonical_laminated_plate_zz_buckling_input_hash` | Linear buckling of the zig-zag laminated plate family (schema 1.17, the 1.15 envelope with the single load `compression_nx`, zero-only prescriptions, `modes` 1..20 default 3, supports that keep `ux0` free off the x = 0 column): the geometric-stiffness companion of the stiffness element, the force-controlled pre-buckling path under the y-symmetric uniform membrane idealization, a dense constrained eigenproblem with uy free, the strip-calibre classifier (`spurious_mode_count`, a leading ghost prefix below the 0.2 `w` share) and the 1.6-chassis error codes. The pattern-mounted declaration face returns the honest empty-truncated result; the classified capability is the internal-entry strip battery. Versioned `buckling-results-v1.17` artifacts through the family module (manifest published last, arrays digest-checked, schema pinned to 1.17); no CLI or MCP surface. [Zig-zag buckling analysis](methods.md#zig-zag-buckling-analysis) |
| `anf-mcp --workspace PATH` | Optional local stdio server for capabilities, validation, solves, studies and artifact inspection. [MCP guide](mcp.md) |
| `anf.service.Service`, `ServiceError`, `anf-service --workspace PATH --port PORT` | Optional loopback HTTP/JSON service for queued static analyses with a per-run bearer token. Ships in the base installation and needs neither the `mcp` nor the `sparse` extra; the CLI and MCP server run without it. [Local service guide](local-service.md) |

The base installation uses NumPy 2.x and includes the Python, CLI and
local-service workflows. The local service adds no dependency of its own.
The `mcp` extra installs the MCP Python SDK and AnyIO to enable the
stdio server. The `test` extra supplies pytest and build tooling. These
dependencies and the optional SciPy backend are installed separately. The same
SciPy extra enables modal, forced-response and buckling analysis. Retain their
applicable license files when redistributing a complete environment. See
[NOTICE](../NOTICE).
List API and report-schema migration instructions in the release notes when
behavior changes. The verification guide documents the preserved default Q4
fingerprint and the distinct MITC4 fingerprint.

## Capture candidate evidence

The three required installation jobs build a wheel and sdist from the exact
Git tree and check their file lists, source and license bytes, package
metadata, SHA-256 digests and wheel `RECORD`. Each package is installed in
its own clean environment outside the checkout. The jobs run the installed
test suite and the beam, plate, parameter-study and local-service examples.
The suite exercises the planar structure declarations, F1–F4 cases, and
result inspection through the installed Python, CLI and MCP entry points.
The jobs exercise the MCP extra. The suite first runs without SciPy. Each
installation then adds the `sparse` extra and runs the complete suite again,
covering the sparse backend
and the modal, forced-response and buckling solvers. The dependency-advisory
workflow audits the resolved test, MCP and sparse dependencies. After the
checks pass, each job uploads both
packages, `SHA256SUMS` and `release-manifest.json`. The manifest records the
commit, tree, version, checked paths, package hashes, installed dependencies
and CI run and attempt. For pull requests, it also records the base and
head SHAs alongside the actual tested merge commit. The manifests record
versions for Linux Python 3.11 and 3.12 and Windows Python 3.12.

To rehearse locally from the repository root with Python 3.11 or 3.12:

```bash
python -m pip install "build>=1.2,<2"
python .github/workflows/release-evidence.py build dist
```

Use a fresh output directory. Record the PR checks against the candidate head,
then compare its tree with the squash commit on `develop`. Review any tree
differences and validate the resulting tree. Keep the post-merge installation
matrix and advisory run links with the receipt.

## Publish and verify the downloads

1. Promote the integrated changes through a pull request from this
   repository's `develop` to `main`, using a merge commit. Record the
   reviewed source, numerical evidence, version, API migrations and passing
   checks. Select one successful installation job from the push workflow on
   the exact `main` commit for the release assets. Keep its CI manifest
   independently of the public downloads, along with the full matrix and
   advisory run links. Archive this evidence before Actions artifacts expire.
2. Create a new `v<version>` tag on that commit. Record the tag object SHA
   (`git rev-parse "refs/tags/<tag>"`) and its peeled commit and tree.
   Upload that job's wheel, sdist and `SHA256SUMS` to the new GitHub Release.
   Record the release URL, asset names and digests.
3. Download the three assets from their public release URLs without
   credentials into an empty directory. From a checkout of the public tag,
   run the verifier with the saved CI manifest and tag object SHA:

   ```bash
   python .github/workflows/release-evidence.py verify-download downloads \
     --manifest /path/to/approved/release-manifest.json \
     --tag "$TAG" --tag-object "$EXPECTED_TAG_OBJECT" \
     --receipt /path/to/new/download-receipt.json
   ```

   Set `TAG` and `EXPECTED_TAG_OBJECT` from the release record.
   The verifier checks the saved build identity and hashes before installing
   both packages again. Record the public URLs and download receipt with the
   generation and CI evidence. Candidate or local rehearsal evidence and
   public download evidence are retained as separate records.

Keep issued tags and assets fixed. If a release must be withdrawn, record the
affected version and digests, explain the problem and point users to a known
good version. Publish any fix using a new version and new assets.

## Stable releases

A stable release is a non-prerelease version number for which the freeze
policies in this section are in effect. The trove classifier stays
`Development Status :: 4 - Beta`; a stable 0.x number is not a
production-maturity claim.

Entry conditions: the prerelease chain is green with per-version anonymous
download re-verification; the [validation record](validation.md) covers the
shipping version; the supported-interfaces audit above is complete; and this
section is in place.

Freeze policy for stable 0.1.x: bugfixes only. The documented surfaces — the
supported-interfaces table above, the model schemas 1.0 through 1.14 and their
artifact contracts — do not gain, lose or change meaning within 0.1.x; such
changes land in 0.2.0. A bugfix that restores documented behaviour (including
relaxing an erroneous rejection) is allowed and records a before/after
accept-reject pair in the release notes; behaviour outside the documented
surface is a defect and may be fixed.

Marking: a stable draft is created with the prerelease flag explicitly false
and published from it; the release evidence records `isPrerelease` and
`isDraft` both false for the published release.
