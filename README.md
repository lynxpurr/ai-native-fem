# AI-Native FEM (ANF)

ANF is a Python research package for finite element analysis of
Euler–Bernoulli cantilevers, rectangular Reissner–Mindlin plates, planar
trusses and frames, six-DOF spatial frames, flat composite fields,
laminated and stiffened plates, solid blocks and geometrically nonlinear
statics for the planar frames, with consistent-mass modal, harmonic and
transient dynamics, linearized elastic buckling for the planar models,
small-strain J2 plasticity on the solid block, arc-length continuation
past limit points for the planar models and an external benchmark
comparison layer. The `v0.1.0a21` research prerelease ships the benchmark
module: registered benchmark cases with pre-declared selection rules,
repeated-frequency cluster comparison, path event queries with abstention
semantics (schema 1.2 comparison reports; no NAFEMS case is registered
yet — the source cards wait on the original editions, so the registry
ships empty and the catalogue rejects unsupported physics
deterministically).
[GitHub prerelease](https://github.com/lynxpurr/ai-native-fem/releases/tag/v0.1.0a21) ·
[Release notes](docs/releases/0.1.0a21.md)

## What AI-native means here

The package is built so that an agent — or a careful human — can compute,
check and reproduce every result without reading the source first.

- **One declaration, three interfaces.** A versioned JSON model produces
  the same fingerprints and results through the Python API, the `anf`
  command line and the local MCP server; an optional loopback HTTP service
  queues the same solves as managed jobs.
- **Verification is a first-class output.** Every solve reports
  `verification_status` separately from completion, analytical anchors and
  tested ranges live in the validation record, and known weak regimes
  (thin-plate shear locking, slender or nearly incompressible solids) are
  documented limitations rather than surprises.
- **Evidence you can replay.** Results are versioned artifacts — a JSON
  manifest with the input fingerprint and verification report plus NPZ
  arrays — and mesh studies save a replayable report of every solve,
  including the failures.
- **A small, inspectable core.** NumPy is the only required dependency;
  the SciPy sparse/dynamics path and the MCP/service extras are opt-in.

## Install

Create and activate a virtual environment with Python 3.11 or newer.
Download `ai_native_fem-0.1.0a21-py3-none-any.whl` from the prerelease and
run this command from the directory containing the wheel.

```sh
python -m pip install "./ai_native_fem-0.1.0a21-py3-none-any.whl"
```

The base installation provides the Python API and the `anf` command. Pip
installs NumPy as a dependency.

## Solve a cantilever

### Python

```python
from anf import Beam, solve_cantilever

model = Beam(length=2, young_modulus=210e9, second_moment=1e-6)
result = solve_cantilever(model, tip_force=1000)
print(result.deflection[-1])  # approximately 0.0126984 m
```

### Command line

Get the example inputs from the matching source distribution on the release
page or the `v0.1.0a21` tag. Run these commands from the directory containing
`examples/`. Choose a fresh output directory each time you solve.
[Tagged cantilever input](https://github.com/lynxpurr/ai-native-fem/blob/v0.1.0a21/examples/models/cantilever.json)

```sh
anf validate examples/models/cantilever.json --json
anf solve examples/models/cantilever.json --reference cantilever.closed-form.v1 --output beam-result --json
anf inspect beam-result --json
```

Expect `verification_passed` for the analytical comparison with the bundled
cantilever reference. The result directory contains a JSON manifest with the
input fingerprint and verification report, plus the numeric arrays in
`arrays.npz`. [CLI guide](docs/cli.md) · [Model and result format](docs/model-format.md) ·
[Offline result viewer](docs/viewer.md)

## Solve a planar frame

Schema 1.1 describes planar truss and frame models. This example uses the
bundled portal frame.

```python
from pathlib import Path
from anf.application import run_analysis

result = run_analysis(Path("examples/structures/portal.json").read_bytes())
print(result.solve_status, result.verification_status)
print(result.arrays["node_ux"])
```

`anf validate`, `anf solve` and `anf inspect` accept the same schema 1.1
declaration. Named load cases, combinations, end releases and rotational
springs use schema 1.2/1.3 through `anf.application.run_load_cases`; these
batch workflows are Python-only.
[Planar structure guide](docs/frame2d.md) · [Load cases](docs/load-cases.md) ·
[Frame joints](docs/frame-joints.md)

Install `ai-native-fem[sparse]` and pass `{"backend": "scipy"}` as the
`options` argument to `run_analysis` to select the optional sparse solver. The
default remains dense. [Sparse guide](docs/sparse.md)

## Solve a three-dimensional frame

Schema 1.7 adds six-DOF spatial frame members with Euler-Bernoulli or
exact-interpolated Timoshenko bending, St. Venant torsion, rotational end
releases/springs and an in-memory result. Validate with
`anf.model.validate_frame3d_model` and solve with
`anf.elements.frame3d.solve_frame3d`; these entries are Python-only.
[Frame3D guide](docs/frame3d.md) · [Examples](examples/frame3d)

## Run a modal analysis

Schema 1.4 adds material density and a modal analysis type. Install the
`sparse` extra for SciPy.

```python
from pathlib import Path
from anf.application import run_modal

result = run_modal(
    Path("examples/structures/modal-cantilever.json").read_bytes(),
    {"count": 3},
)
print(result.frequencies_hz)
print(result.dof_labels)
```

A free planar model has three rigid modes; a supported model must have none.
Requesting more modes than the free DOF count returns the available modes with
`truncated` set. Modal artifacts store the model fingerprint, labels, arrays and
diagnostics. [Modal guide](docs/modal.md)

## Run a forced-dynamics analysis

Schema 1.5 adds harmonic response and linear Newmark transients for the planar
models. Install the `sparse` extra for SciPy.

```python
from pathlib import Path
from anf.application import run_harmonic, run_transient

harmonic = run_harmonic(
    Path("examples/dynamics/harmonic-cantilever.json").read_bytes()
)
tip = harmonic.dof_labels.index(("input", "tip", "uy"))
print(harmonic.frequencies_hz, harmonic.magnitudes[tip], harmonic.phases_deg[tip])

transient = run_transient(
    Path("examples/dynamics/transient-cantilever.json").read_bytes()
)
print(transient.times_s[-1], transient.global_peaks["displacement"])
```

The harmonic path solves `(K - w^2 M + i w C) U = F` per frequency with
Rayleigh damping and reports complex displacement, magnitude and phase. The
transient path integrates `M a + C v + K u = f` with the average-acceleration
Newmark method on a uniform grid and stores the full `u`/`v`/`a` history, the
energy series and summary peaks. [Forced-response guide](docs/forced-response.md)

## Run a buckling analysis

Install the prerelease wheel with the `sparse` extra to run schema 1.6 elastic buckling.
Use the examples from the matching source distribution or tag. The declared
nodal load is the
reference preload; the solver returns the positive load factors and modes, so
`critical_factor * reference load` is the critical physical load.

```python
from pathlib import Path
from anf.stability import solve_buckling, solve_preload

model = Path("examples/buckling/cantilever-column.json").read_bytes()
preload = solve_preload(model)
print(preload.axial_forces[:3], preload.relative_residual)

result = solve_buckling(model)
print(result.critical_factor, result.factors, result.residuals)
```

The geometric stiffness uses the axial preload only, with tension positive, so
compression lowers the stiffness and tension produces no positive factor. The
result is a linear elastic bifurcation factor, not a capacity or a post-buckling
path. [Buckling guide](docs/buckling.md)

## Solve a solid block

Schema 1.11 `solid_block` solves the linear elastic static response of one
structured axis-aligned hexahedral block with fully integrated 8-node Hex8
elements. Validate with `anf.model.validate_solid_model` and solve with
`anf.solid.solve_solid`; these entries are Python-only.

```python
from anf.solid import recover_solid_field, solve_solid

result = solve_solid(document)
print(result.displacement.shape, result.reactions.shape)

field = recover_solid_field(result)
print(field.gauss_stress.shape, field.corner_stress.shape)
```

Stresses are recovered per element at the Gauss points and the corners and
are never averaged across elements. Fully integrated hexahedra lock in
slender bending-dominated and nearly incompressible regimes; the gates
make that limitation visible instead of correcting it.
[Hex8 guide](docs/hex8.md) · [Example](examples/solids/pressure_body_block.py)

## Run a geometrically nonlinear analysis

Schema 1.12 `nonlinear_structure` solves planar truss and frame models with
length-corrected corotational members under conservative nodal loads.
Load-stepped full-step Newton iterations with a displacement safeguard and
level halving re-equilibrate the total load at every level, and a
non-converged run rolls back to the last committed equilibrium instead of
returning a mid-iteration state.

```python
from anf.nonlinear import solve_load_steps

result = solve_load_steps(document)
print(result.status, result.levels)
print(result.member_end_actions[:1])
```

The kinematics are objective: a rigid rotation of the whole model leaves
the state unchanged to machine precision. Load control cannot trace past a
limit point, and the solver reports that as non-convergence instead of
shrinking the final load. [Nonlinear guide](docs/nonlinear-beam.md)

## Trace past limit points with arc length

Schema 1.14 adds continuation control to the same model domain: the
spherical arc-length method with a secant predictor traces the
equilibrium path past limit points and snap-through, rolling back to the
last committed equilibrium on failure and making no load-target promise
(a healthy trace that exhausts its step budget ends `converged`). Get
the entry points from the matching source distribution or the
`v0.1.0a21` tag.

```python
from anf.nonlinear import follow_equilibrium_path

result = follow_equilibrium_path(document)
print(result.status, result.stopped_by, len(result.steps))
print(result.load_factors[-1], result.steps[-1].constraint_residual)
```

The result carries one record per committed step (load factor, arc
length, load increment, iterations, residual, constraint residual,
displacement snapshot). [Methods: arc-length
continuation](docs/methods.md) · [Finite-strain research
boundary](docs/research/nonlinear-formulation.md)

## Solve an elastoplastic solid

Schema 1.13 `plastic_solid` adds small-strain J2 plasticity on the solid
block: associative von Mises flow with isotropic linear hardening, an
exact closed-form radial return and the consistent tangent that keeps the
global Newton iteration quadratically convergent.

```python
from anf.nonlinear import solve_plastic_solid

result = solve_plastic_solid(document)
print(result.status, result.failed_level)
print(result.gauss_equivalent_plastic_strain.shape)
```

Per-Gauss-point states commit only at converged levels and roll back with
the level; perfect plasticity (`hardening_modulus: 0`) is legal and
collapse fails clearly with a rolled-back state. The material-point update
`anf.materials.update_small_strain` is importable on its own.
[Plasticity guide](docs/small-strain-plasticity.md)

## Mesh studies and local MCP

- Run a mesh convergence study to compare explicit grids and save a replayable
  report with the result from each solve. [Convergence guide](docs/convergence.md)
- Import native planar-member or rectangular meshes, or generate supported grids.
  [Native mesh guide](docs/mesh-io.md)
- Scan cantilever parameters or estimate local sensitivities from Python.
  [Parameter studies](docs/parameter-studies.md)
- Use a local stdio MCP client to validate models, solve them, run studies,
  and inspect artifacts. [MCP guide](docs/mcp.md)

Install the wheel with the `mcp` extra to enable the server.

```sh
python -m pip install "./ai_native_fem-0.1.0a21-py3-none-any.whl[mcp]"
```

Configure your client to launch `anf-mcp --workspace PATH`. Use an existing
writable directory for the local artifacts.

## Run the local HTTP service

The base installation also ships an optional loopback service for queued
analyses. Start it explicitly with `anf-service --workspace PATH --port 0`,
read the one-line JSON ready message, and send JSON requests under `/api/v1`
with the per-run bearer token from the workspace. The CLI and MCP server run
without it, and the service needs no extra.
[Local service guide](docs/local-service.md)

## Supported models and verification

- **Cantilever.** One-plane Euler–Bernoulli bending under a tip force, uniform
  line load, or both.
- **Plate.** Reissner–Mindlin bending of an axis-aligned rectangle under
  uniform pressure. The default `q4_full` supports clamped and hard simply
  supported edges. Select `mitc4_rectangle` explicitly for hard simple support.
- **Flat composite field.** Schema 1.8 `flat_plate_field`: a Q4 plane-stress
  membrane with an isotropic or orthotropic material and a rotated material
  axis, combined with the plate bending block on one coplanar rectangle under
  nodal forces, uniform pressure and prescribed displacements. Python only,
  with an in-memory result and separate membrane-force and plate-moment labels.
  [Flat field kinematics](docs/field-kinematics.md)
- **Laminated plates.** Schema 1.9 `laminated_plate`: first-order
  shear-deformation statics of one rectangular laminate with 1..64
  constant-thickness plies, per-ply inline isotropic or orthotropic materials
  and orientations, optional separated transverse shear moduli, and the fully
  coupled membrane-bending element (`B != 0` supported). Python only, with an
  in-memory result, kappa-conjugate moments and per-ply surface stresses.
  [Laminated plates guide](docs/laminates.md)
- **Stiffened plates.** Schema 1.10 `stiffened_plate`: eccentric beam ribs of
  one direction (1..16) tied exactly to the coincident plate mesh nodes by
  rigid-offset multi-point constraints (no penalty factors), all beam DOFs
  eliminated by exact condensation, with the timoshenko rib theory as the
  default and a per-rib interface recovery (beam displacement, member end
  actions, tie force rows). Python only, with an in-memory result.
  [Coupled plates guide](docs/coupling.md)
- **Planar structures.** Linear elastic `truss2d` and Euler–Bernoulli
  `frame2d` members with nodal loads, uniform transverse member loads,
  prescribed supports, reactions and local member-end actions (schema 1.1).
  Schema 1.2 adds named cases, self-weight, trapezoidal member loads and
  explicit combinations. Schema 1.3 adds end releases and rotational springs.
  Batch runs are Python-only.
- **Optional sparse backend.** Install the `sparse` extra to solve schema 1.0
  to 1.1 models with SciPy. The default remains dense, and the CLI, MCP and
  schema 1.2/1.3 batch workflows stay dense.
- **Modal analysis.** Schema 1.4 planar `truss2d`/`frame2d` models with density,
  consistent mass, mass-normalized modes, frequencies and modal result
  artifacts. Requires the `sparse` extra; Python-only. [Modal guide](docs/modal.md)
- **Forced dynamics.** Schema 1.5 planar models with Rayleigh damping, complex
  harmonic loads, linear Newmark transient presets, versioned response
  artifacts and bounded frequency/step budgets. Requires the `sparse` extra;
  Python-only. [Forced-response guide](docs/forced-response.md)
- **Elastic buckling.** Schema 1.6 planar models with a nodal preload,
  axial-force geometric stiffness, Euler anchors and positive load factors.
  Requires the `sparse` extra; Python-only. [Buckling guide](docs/buckling.md)
- **Spatial frames.** Schema 1.7 two-node six-DOF members with Euler or
  exact-interpolated Timoshenko bending, St. Venant torsion, local end
  releases and rotational springs. Python only, with an in-memory result.
  [Frame3D guide](docs/frame3d.md)
- **Solid blocks.** Schema 1.11 structured axis-aligned hexahedral block
  with fully integrated Hex8, face supports, prescribed displacements,
  pressures and body force, and a per-element Gauss/corner stress recovery
  that is never averaged. Python only, with an in-memory result.
  [Hex8 guide](docs/hex8.md)
- **Geometrically nonlinear statics.** Schema 1.12 length-corrected
  corotational planar trusses and frames under conservative nodal loads,
  load-stepped Newton with safeguard, halving and rollback, and schema
  1.14 spherical arc-length continuation past limit points over the same
  domain. Python only, with in-memory results (per-level history for load
  control, a per-step path record for continuation).
  [Nonlinear guide](docs/nonlinear-beam.md)
- **J2 plasticity.** Schema 1.13 small-strain associative von Mises
  plasticity with isotropic linear hardening on the solid block:
  closed-form radial return, consistent tangent, per-Gauss-point commit
  and rollback. Python only, with an in-memory result.
  [Plasticity guide](docs/small-strain-plasticity.md)

Use SI units. Dense assembly limits model size, and fine meshes can be
poorly conditioned. The direct Python solvers raise `ArithmeticError` on
numerical failure. For CLI or declarative runs, read the solve status and
diagnostics. [Methods and limits](docs/methods.md)

Check `verification_status` separately from solve completion. In the thin
Q4 shear-locking example, the CLI solve completes with exit code `0` and
reports `verification_failed`. Automatic MITC4 reports check the equilibrium
residual and report `solved_unverified` after a successful solve. The
validation record documents the independent MITC4 comparisons and tested
ranges. [Verification guide](docs/verification.md) · [Validation record](docs/validation.md)

## Status and roadmap

The package advances as a line of research prereleases — `v0.1.0a2`
through `v0.1.0a21` so far — where each capability family is designed,
verified and released behind its own gate: schemas 1.0–1.14, from the
verified cantilever and MITC4 baseline through planar and spatial
structures, modal, forced-dynamics and buckling analyses, composite,
laminated and stiffened plates, solid blocks, geometric nonlinearity,
J2 plasticity and external benchmark comparison. Negative results stay published as documented limitations.
Every release passes the same bar: independent verification anchors,
three-platform install matrices and an anonymous download re-verification
before announcement. [Validation record](docs/validation.md) ·
[Release policy](docs/release-policy.md)

Planned research lines, in rough order of dependence:

- Follower loads and the finite-strain program — the research boundary
  to finite strain is recorded in the
  [formulation research note](docs/research/nonlinear-formulation.md).
- Finite-strain formulations and kinematic hardening beyond the
  small-strain isotropic J2 module.
- Refined element formulations: MITC4 for clamped edges and general
  quadrilaterals with independent verification.
- Public datasets, reduced-order models and neural surrogates evaluated
  against the same independent verification anchors as the direct
  solvers.

[Roadmap by version](docs/roadmap.md)

## Development and contribution

From a source checkout with a virtual environment active, install the test
dependencies and run the suite.

```sh
python -m pip install -e ".[test,sparse]"
python -m pytest
```

Reproduce the analytical comparisons and see the planned research.
[Runnable examples](examples/README.md) · [Roadmap](docs/roadmap.md)

The project uses the MIT license. See the contribution and security guides
for source requirements and reporting.
[License](LICENSE) · [Notice](NOTICE) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
