# Prototype validation record

The initial 33 physical/validation cases were run on Linux x86-64 using installed
wheels, with Python 3.11.15 / NumPy 2.4.6 and Python 3.12.13 / NumPy 2.5.5. They
remain unchanged. Version 0.1.0a2 adds regression cases for NumPy scalar overflow,
input normalization, load-scale-independent residuals, numeric range failures
and rejection of non-finite or unbalanced solutions: 67 cases in total, passing
in both Linux environments. CI builds distributions and
runs tests against the installed wheel outside the checkout.
This record covers the tested prototype and the additions through 0.4.0. It
does not certify another development version of ANF. See [methods](methods.md) for
equations and restrictions.

The beam tests compare tip displacement, slope and root reactions against the
integrated differential equation for tip and uniform loads on multiple meshes.
Element stiffness is checked against the standard closed matrix and two rigid
motions. For the plate, tests check three rigid modes, positive remaining
element eigenvalues, load balance, symmetry and homogeneous boundary values.

The free-DOF residual gate of 1e-8 is met by the shipped cantilever beam up to
124 elements in a local sweep of four length/rigidity combinations with the
dense and SciPy backends. At larger meshes the relative residual rises just
above the gate and the first failing size lies between 125 and 136 elements
depending on the beam and backend. The declared 200-element model limit is a
size cap, not a verified accuracy range: beyond the gate the solver still
returns a result and the verification report records the failure instead of
claiming accuracy. The gate itself is unchanged; the sweep is kept with the
release evidence.

For a square hard simply supported plate with sides 1 m, E=70 GPa, nu=0.3,
pressure 1000 Pa and k=5/6, center deflections are:

| Thickness / side | Mesh | FE deflection (m) | Continuous mode reference (m) | Relative error |
|---|---|---:|---:|---:|
| 0.2 | 4 × 4 | 8.01359278e-8 | 9.56331888e-8 | 16.20% |
| 0.2 | 8 × 8 | 9.12192845e-8 | 9.56331888e-8 | 4.62% |
| 0.2 | 16 × 16 | 9.44891705e-8 | 9.56331888e-8 | 1.20% |
| 0.005 | 8 × 8 | 5.56313372e-5 | 5.07047234e-3 | **98.90%** |

The continuous reference retains odd sine modes through index 31. The thin
plate row exposes severe shear locking. It is a negative result, not an
acceptable engineering accuracy claim. No numerical stabilization, fitted
coefficient or reference-output substitution is used to conceal it.

The [verification API](verification.md) reports the 16 × 16 thick case and
the thin locking case with their observable, reference and error.

## Rectangular MITC4

The [plate tests](../tests/test_mitc4.py) run both `q4_full` and
`mitc4_rectangle` on 1 m × 1 m and 2 m × 1 m hard simply supported plates.
Each formulation uses four thicknesses and three uniform meshes, for 48 plate
solves. The material, shear factor and pressure match the Q4 cases above.

MITC4 center-deflection errors relative to the continuous Reissner–Mindlin
series are shown below. Each axis retains odd indices through 255. Across the
eight geometry and thickness combinations, the largest relative change from
index 127 to 255 is `1.35e-7`.

| `lx` × `ly` (m) | Thickness (m) | 4 × 4 | 8 × 8 | 16 × 16 |
|---|---:|---:|---:|---:|
| 1 × 1 | 0.2 | 1.012% | 0.213% | 0.052% |
| 1 × 1 | 0.05 | 2.204% | 0.493% | 0.121% |
| 1 × 1 | 0.01 | 2.295% | 0.514% | 0.126% |
| 1 × 1 | 0.005 | 2.297% | 0.515% | 0.126% |
| 2 × 1 | 0.2 | 0.868% | 0.411% | 0.108% |
| 2 × 1 | 0.05 | 1.394% | 0.580% | 0.151% |
| 2 × 1 | 0.01 | 1.430% | 0.593% | 0.154% |
| 2 × 1 | 0.005 | 1.431% | 0.593% | 0.154% |

The MITC4 errors decrease on both refinement steps in each row and stay below
3% on 16 × 16. For the 0.005 m square on 8 × 8, the same series gives 98.90%
error for Q4 and 0.515% for MITC4. With both formulations the tests require a
free-DOF relative residual at most `1e-8`, relative vertical force imbalance
below `1e-7`, and relative difference between external work and twice the strain
energy below `1e-7`.

Square and rectangular MITC4 elements at two thicknesses have three rigid
body modes and nine positive stiffness modes. Tests check symmetry and
pressure-load conservation, and check that constant curvature produces zero
assumed shear and the exact bending energy within a relative tolerance of
`1e-12`. The energy check integrates the bending contribution directly at
Gauss points so the thin-plate result is insensitive to cancellation between
assembled shear stiffness entries.

## Planar structures, sparse and parameter studies

Version 0.1.0a5 adds planar truss/frame statics, load cases, an optional sparse
backend, cantilever parameter studies and native mesh input. The new checks use
independent closed forms and the same residual gates as the existing solvers.

- **Planar statics** ([`tests/test_frame2d.py`](../tests/test_frame2d.py)). A
  2 m frame cantilever with `EI=210 kN·m²` and a `-1000 N` tip force matches
  `w=PL³/(3EI)=-1.26984127e-2 m` and `theta=PL²/(2EI)=-9.52380952e-3 rad`,
  with 1000 N root force and 2000 N·m root moment, at relative tolerance
  `1e-8`. An axial bar chain, a simply supported beam under 500 N/m
  (`5wL⁴/(384EI)=-1/120 m` at midspan) and a portal frame integrated by the
  unit-load force method are checked at the same order. Rigid translation and
  rotation, node renumbering, nonzero prescribed displacement and explicit
  mechanism failure are separate cases. Mechanisms report
  `unstable_or_ill_conditioned` and write no solved arrays.
- **Load cases and joints** ([`tests/test_load_cases.py`](../tests/test_load_cases.py),
  [`tests/test_joints.py`](../tests/test_joints.py)). Self-weight, a
  trapezoidal member load and an explicit combination reproduce the closed-form
  beam response; `member_forces` returns the expected axial, shear and moment
  diagrams. The documented spring example gives 1125 N and 875 N vertical
  reactions, a 500 N·m spring moment and zero moment at the released end.
  Spring stiffness limits approach the released and rigid cases.
- **Sparse** ([`tests/test_sparse_parity.py`](../tests/test_sparse_parity.py)).
  Dense and SciPy results agree at relative tolerance `1e-8` (absolute `1e-6`
  for force arrays and `1e-10` for displacement and rotation), with the same
  input hash, ordering and verification status. The free-DOF relative residual
  stays at most `1e-8`. Singular systems are reported, not regularized.
- **Parameter studies** ([`tests/test_parameter_studies.py`](../tests/test_parameter_studies.py)).
  The four analytic cantilever derivatives for `P`, `E`, `I` and `L` agree
  within `5e-6` relative. Each sampled solve agrees with the analytic tip
  deflection within `2e-9` relative and keeps the `1e-8` residual gate. The
  tests execute 33 samples and four step ratios; incomplete stencils return an
  unavailable result instead of zero.
- **Native meshes** ([`tests/test_mesh_io_v1.py`](../tests/test_mesh_io_v1.py)).
  Node renumbering, rigid translation and rotation, unit conversion and sparse
  projection preserve the physical model and input hash. The rectangular MITC4
  projection stays inside the existing 1% reference gate; the 2 m × 1 m,
  0.01 m thick, 8 × 8 plate is 0.593% from the continuous reference, and the
  thin Q4 locking case remains a failed comparison. Corrupt counts, duplicate
  IDs, unknown cells, undefined sets and over-budget documents are rejected.

## Modal analysis

Schema 1.4 modal analysis is checked by
[`tests/test_modal.py`](../tests/test_modal.py),
[`tests/test_modal_mass.py`](../tests/test_modal_mass.py) and
[`tests/test_modal_artifacts.py`](../tests/test_modal_artifacts.py). The
independent frequency anchors are:

- fixed-free axial rod: `omega_n = (2n-1) pi / (2L) * sqrt(E/rho)`;
- simply supported Euler–Bernoulli beam: `omega_n = (n pi / L)^2 *
  sqrt(EI/(rho A))`;
- cantilever Euler–Bernoulli beam: `omega_n = (beta_n L)^2 *
  sqrt(EI/(rho A L^4))`.

Observed relative errors at 16 elements, E=210 GPa, rho=7850 kg/m³, A=0.01 m²,
I=1e-6 m⁴, L=2 m:

| case | mode 1 | mode 2 | mode 3 |
|---|---:|---:|---:|
| cantilever frame | 1.31e-7 | 5.11e-6 | 3.98e-5 |
| axial rod | 4.02e-4 | 3.62e-3 | 1.01e-2 |

The cantilever gate is `1e-4`; the axial-rod gate is `2e-2` at 16 elements and
the 8→16 sequence must decrease. A free planar frame has exactly three rigid
modes; the first two frequencies are zero and the third is about `2.24e-5 Hz`,
inside the `1e-3 Hz` rigid check. Elastic eigenpair residuals stay at most
`1e-9`; rigid modes use the matrix-scaled residual with a `1e-8` gate.
Renumbering preserves frequencies, a requested count beyond the available modes
sets `truncated` without zero padding, and a nonzero modal support is rejected.
Artifacts round-trip the model, labels, arrays and diagnostics; changed digests,
extra files, non-finite arrays and unsupported schemas are rejected.

For schema 1.5 forced dynamics, the SDOF complex response matches the analytic
amplitude and phase to `1e-15`, the 16-element cantilever static limit matches
`FL^3/(3EI)` to `1e-12`, and a 40-mode Euler–Bernoulli series agrees within
`2e-5` up to twice the first frequency. Newmark step and free-vibration
solutions match their closed forms with the halving ratio in `[3.5, 4.5]`;
undamped energy drift stays below `1e-10`, damped energy never increases, the
nonzero initial state matches its analytic decay, and summary peaks and energy
are bitwise identical to recomputation from the stored arrays. Undamped exact
resonance is rejected rather than reported as a finite amplitude.

For schema 1.6 buckling, the fixed-free, pinned-pinned and fixed-fixed Euler
loads converge at fourth order: 16-element errors are `1.29e-7`, `2.06e-6` and
`3.28e-5`, and the halving ratio is `15.6`–`16.0`. Scaling the reference load
leaves the physical critical load invariant to `1e-12`; the preload residual
stays below `2.3e-14` and the eigenpair residual below `5.1e-11`. `K_g` is
negative semidefinite under compression and positive semidefinite under tension,
and tension-only or mechanism states are rejected without a factor.

At integration commit `27718fc`, CI installed the wheel and source distribution
separately on Linux Python 3.11 and 3.12 and Windows Python 3.12. For each
package, the full suite reported 464 passed and 68 skipped before installing
SciPy and 546 passed with the `sparse` extra.
[CI installation logs](https://github.com/lynxpurr/ai-native-fem/actions/runs/45922487091)

The offline viewer is exercised with beam, plate, planar structure, and modal
artifacts. Its checks cover saved values and units, model-derived DOF order,
damaged artifacts, and distinct static and modal display semantics. The modal
reader accepts empty selections and both byte orders for stored float64 arrays.

The transient view is checked with a saved schema 1.5 history whose samples at
0.5, 0.75 and 1 s reproduce the signed translation and rotation columns and
the first sample at each absolute peak. An inconsistent time axis, DOF label
order or saved peak is rejected before a report is written. The reader keeps
the time grid saved by the solver, including a last sample that rounds away
from the declared end time and repeated times at a large absolute offset.

At integration commit `eeeebb9`, CI installed the wheel and source distribution
separately on Linux Python 3.11 and 3.12 and Windows Python 3.12. For each
package, the full suite reported 487 passed and 68 skipped before installing
SciPy and 569 passed with the `sparse` extra.
[CI installation logs](https://github.com/lynxpurr/ai-native-fem/actions/runs/46002027608)

The optional local service is checked with raw HTTP/1.0 requests over real
loopback sockets: the Host, Origin and bearer-token gates, malformed and
oversized bodies, unknown routes and methods, queue saturation, cancellation
of queued and running jobs, restart on the same port, single-instance startup,
and the absence of the service from the CLI and MCP imports. The job-state
invariants are exercised through timeouts, worker failures, numerical failures
and disconnected clients.

At integration commit `c8fb92d`, CI installed the wheel and source distribution
separately on Linux Python 3.11 and 3.12 and Windows Python 3.12. For each
package, the full suite reported 575 passed and 70 skipped before installing
SciPy and 658 passed and 1 skipped with the `sparse` extra.
[CI installation logs](https://github.com/lynxpurr/ai-native-fem/actions/runs/46278063004)

At integration commit `c6eb4d5`, CI installed the wheel and source distribution
separately on Linux Python 3.11 and 3.12 and Windows Python 3.12. For each
package, the full suite reported 576 passed and 70 skipped before installing
SciPy and 659 passed and 1 skipped with the `sparse` extra; the additional
test covers the interpreter choice for MCP workers.
[CI installation logs](https://github.com/lynxpurr/ai-native-fem/actions/runs/47133982044)

## Flat composite field

Schema 1.8 `flat_plate_field` combines the Q4 plane-stress membrane with the
plate bending block on one coplanar rectangle. The tests reproduce the frozen
design anchors through the public entry: the constant-strain patch interior
error `6.78e-21 m` with residual `3.02e-17`; the uniaxial closed forms at
`theta = 0` and `theta = 90`; the rotation invariants including the signed
`Qbar16` cross-check; exactly six rigid modes for one combined element in both
formulations; the degeneration against the public `anf.plate.solve_plate` for
`q4_full` and `mitc4_rectangle`; the superposition and the separated labels;
the nonzero prescribed-displacement reaction and energy; and the `4x1` to
`64x16` parasitic-shear convergence from 28.5% to 98.8% of the Timoshenko
estimate.

At the 1800-DOF cap (19x17 elements, 360 nodes) the dense path reports a
free-DOF residual of `7.34e-13` and a backward error of `2.01e-18`, and the
sparse path a residual of `3.86e-13`; the two displacement fields differ by
`4.7e-18 m`. The dense solve took 7.7 s and the sparse solve 0.05 s on the
development machine, so the declared size cap is a memory and conditioning
limit rather than a runtime guarantee.

The generalized bending block matches the public `anf.plate.plate_element` to
one ulp (`1.1e-16` relative) for both formulations, with a bitwise-identical
unit-pressure load vector; the solve-level degeneration is the `1e-10` relative
check above. The fully integrated Q4 membrane remains too stiff in in-plane
bending, and the result stays `solved_unverified`.

## Spatial frames

Schema 1.7 spatial frames are checked by the installed test suite in
`tests/test_frame3d.py` and the two tag examples. The anchors cover the
cantilever closed forms, superposition and axis reversal, six rigid modes,
skew torsion, an L-frame with bending/torsion coupling, a simply supported skew
beam, Timoshenko thick and slender limits, torsion frequencies with `j != ip`,
spring/release condensation and the 6-DOF Schur algebra.

At 600 DOF the scaled free-DOF residuals are `3.87e-9` (tip force), `6.08e-9`
(tip moment) and `6.16e-9` (two members, 49+50 segments), all below the
unchanged `1e-8` gate; the 10:1 length-ratio model is rejected by the inherited
stability gate. The sparse backend re-measures `6.96e-9` worst (`1.44x` margin),
and the 49-element L-frame gives `5.31e-9`. Timoshenko end-load displacements
reproduce the closed form to machine precision; the circle and `j != ip`
rectangle 16-element torsion-frequency errors are `4.02e-4`. The 400-segment cap
cannot bind under the 100-node/600-DOF limit and is kept as a guard.

At integration commit `82483fad`, CI installed the wheel and source distribution
separately on Linux Python 3.11 and 3.12 and Windows Python 3.12. For each
package, the full suite reported 661 passed and 74 skipped before installing
SciPy and 747 passed and 2 skipped with the `sparse` extra.
[CI installation logs](https://github.com/lynxpurr/ai-native-fem/actions/runs/47502491570)

## Laminated plates

Schema 1.9 `laminated_plate` solves one rectangular laminate with the coupled
FSDT element. The tests reproduce the frozen design anchors through the public
entry and the normalized internal entry: the ABD degeneration of a single
isotropic ply is bit-exact against `t Qbar` and `t^3/12 Qbar` with the two
summation forms agreeing to `1.4e-16` relative on a mixed four-ply stack;
reversing the ply order negates the coupling matrix exactly and a
mirror-symmetric stack zeroes it exactly; the transverse-shear rotation
matches hand-typed components bit-exact; the section coupling closed forms
(Cramer) and the ply sums with the within-ply `t^3/12` term hold to `1e-12`.

One coupled element carries exactly six zero-energy modes with the six rigid
modes annihilating to `2.7e-17` relative; the solved-level constant-curvature
patch pins the coupling-block sign to `2.3e-13` relative against the typed
`eps0 = A^-1 C kappa` field; a single orthotropic ply degenerates to the
public schema 1.8 `solve_flat_field` to `1.2e-14` (centre deflection) and
`6.0e-15` (strain energy) with identical input hashes on the public and
internal paths; per-ply surface stresses recompute bit-exact and the
material-axis view is energy-equivalent to `6.5e-16`. At the 1800-DOF cap
(19x17 elements, 8 plies) the free-DOF residual is `3.8e-13`, the external
work matches twice the strain energy to `1.5e-13` and the reaction sum plus
applied load balances to `1.0e-13` of the applied norm; the frozen 15-case
adversarial battery hits every declared rule with `-180` degrees accepted as
the valid boundary control.

Against an independent analytic modal (Galerkin) reference: the symmetric
[0/90/90/0] Reddy-material plate under uniform pressure agrees to `2.7e-4` at
16x16 with the recorded non-dimensional deflection `wbar = 1.0247`; the
unsymmetric [0/90] plate with the S-1 pointwise in-plane prescriptions agrees
to `2.9e-3` at 12x12 (`wbar = 1.9411`); separated `G13 != G23` softens the
plate by `+18.7%` over the equal-shear control, reproduced by the closed
form; the isotropic single-ply plate matches the classic `0.004062 q a^4 / D`
coefficient to `6.6e-4`; mesh convergence is monotone for both layups
(symmetry `6.2e-3 -> 2.7e-4`, antisymmetry `3.0e-2 -> 1.6e-3`) and the
thickness sweep a/h = 4..100 stays within `5e-3` of the closed form.

Two behaviour notes are frozen rather than hidden: `q4_full` shear-locks at
a/h = 100 to `1.26%` of the closed-form deflection (`mitc4_rectangle` reaches
`99.8%`), and the published higher-order-theory values of Reddy (NASA
CR-3955) serve only as a thin-limit consistency anchor (+0.016% at a/h = 100)
because FSDT with `kappa = 5/6` systematically overpredicts thick-plate
deflections relative to that theory. The result stays `solved_unverified`.

## Stiffened plates

Schema 1.10 `stiffened_plate` solves one rectangular plate with eccentric beam
ribs tied by exact rigid-offset multi-point constraints. The tests reproduce
the frozen design anchors through the public entry and the normalized
internal entry: the tie rows are binary exact against analytic inputs (the
rigid arm, the two rotation equalities and the drilling stitch, with the
y-rib stitch at `-d/dy (u - e beta_x)` and the last node
positive-oriented), zero eccentricity is the identity pattern, and the free
tied system carries exactly the six plate rigid modes with the first
nonzero eigenvalue at `1.4e-7` of `lambda_max`. The condensation matches an
explicit Lagrange saddle solve of the same system to `4.6e-12`; the
interface reconstruction is exact and the tie force rows equal the attached
members' end actions to `3.6e-12` N, with the drilling of the symmetric
anchor case a structural zero (`6.8e-17` rad). The zero-rib degeneration is
bit-identical to the schema 1.8 `solve_flat_field` (displacement, reactions,
energy and residual), the 28-case adversarial battery hits every declared
rule, and an off-mesh rib line is rejected at construction time.

Against an independent coupled FSDT Navier-Galerkin (Ritz) series reference
with analytic 1D integral tables - itself validated against the classic
`0.00406235 q a^4 / D` SS-UDL coefficient to `+5.2e-4` before any FE
anchor - the e-mirror is an exact invariant (reversing the eccentricity
reproduces the centre deflection bitwise), the transposed y-rib agrees to
`3.1e-13`, the three eccentricities `+e`, `0`, `-e` agree to `0.80%` /
`0.72%` / `0.80%`, mesh convergence runs monotone from `9.7%` at 4x4 to
`0.087%` at 24x24, the off-centre rib runs `5.2%` to `0.09%`, and the
orthotropic plate agrees to `0.52%`. The truncation budget of the
reference itself is `6.5e-4` (25 vs 29) and `1.2e-3` (29 vs 39). At the
1800-DOF cap (19x17 elements, two ribs) the residual is `2.9e-12`, the
external work matches twice the strain energy and the reaction sum plus
applied load balances to `1.0e-12` of the applied norm.

Three behaviour rows are recorded rather than promised: `q4_full` with a
rib locks to `24.7%` of the reference (`mitc4_rectangle` reaches `99.2%`,
gated at `>= 98%`), the euler rib deviation grows `0.42% -> 0.90%` from
12x12 to 24x24, and the equivalent-EI smeared model deviates `34.7%` from
the coupled response. The result stays `solved_unverified`.

## Solid blocks

`tests/test_hex8.py` exercises schema 1.11 through the public entry and the
normalized internal entry. The element anchors check the shape-function
identities, the distorted-element linear-gradient patch, the geometry,
material and strain-guard rejections and the 35-case input battery. The
solve anchors check the six rigid modes of the free element and block, the
face-pressure and body-force conservation, the Clapeyron work-energy and
global equilibrium from independently rebuilt loads, the uniaxial
closed-form reaction and stresses, the quadratic Dirichlet exactness and
the trigonometric manufactured solution (O(h^2) displacement, O(h) Gauss
stress, FD row-by-row equilibrium of the closed form), the 3861-DOF dense
scale anchor, the sparse parity, the axis permutation, the fully prescribed
degenerate identity and both solver failure codes. The recovery anchors
check the per-element label counts and the recorded interior-node corner
spread; the locking anchors record the slender shear family and the
near-incompressible family with visibility gates and the nu = 0.4999
residual-gate failure boundary. Over forty anchor values reproduce the
frozen design vectors bit for bit on the design environment; the public
solve is bit-identical to the design probe's dense pipeline on identical
inputs. The result stays `solved_unverified`.


## Nonlinear 2D frames

`tests/test_nonlinear_beam.py` exercises schema 1.12 through the public
entry. The battery freezes the design-record anchors: the end-moment
circular arc at three rotations (fourth-order grid convergence, grid
errors matching the frozen design vectors to twelve significant digits,
with the single-member 3pi/2 rollback row asserted as a recorded
applicability limit), the tip-force elastica against two independent
references (RK4 shooting and first-integral quadrature, cross-checked to
3.6e-15) at five loads, machine-precision rigid-rotation objectivity, the
two-bar von Mises truss closed-form path with the limit-point failure and
rollback (the committed state stays a true equilibrium), the cubic
small-load degeneracy band, the finite-difference directional-derivative
consistency of the consistent tangent with the roundoff floor, step-count
independence, reaction and energy closure, tangent symmetry, the one-turn
branch warning and the contract/failure-code/hash/sparse rows. The frozen
thresholds from the design record execute unchanged. The result stays
`solved_unverified`.

Uniform-pressure rectangles, one-plane cantilever bending, planar truss/frame
statics, cantilever parameter studies, the documented native mesh projections,
schema 1.4 modal analysis, schema 1.5 harmonic and transient forced dynamics,
schema 1.6 linearized elastic buckling, schema 1.7 spatial frame statics
(Euler/Timoshenko, rotational connections), schema 1.8 flat composite field
statics (membrane plus plate bending), schema 1.9 laminated plate statics
(coupled FSDT), schema 1.10 stiffened plate statics (eccentric beam ribs,
exact ties), schema 1.11 solid block statics (fully integrated Hex8 on a
structured axis-aligned block), schema 1.12 geometrically nonlinear
planar frame statics (corotational members under conservative nodal loads)
and schema 1.13 J2 plastic solid statics (small-strain associative
plasticity on the block) are the tested application families.
The tests do not certify arbitrary inputs or engineering use. Dense assembly
also restricts model size; the sparse backend does not remove the declared
limits.

## J2 plastic solids

`tests/test_j2.py` and `tests/test_plastic_solid.py` exercise the
material point and schema 1.13 through the public entries. The battery
freezes the design-record anchors: uniaxial tension/unload/reverse/
reload against the piecewise-linear closed form with the isotropic
reverse-yield radius and the exact plastic-work identity, the
perfect-plasticity plateau, proportional multi-axial radial paths,
finite-difference consistency of the consistent tangent with the
roundoff floor, elastic-limit continuity with the one-sided loading
slope `(4G/3) H/(3G+H)`, the state immutability contract, element
tangent and rigid-mode checks through the public hex8 strain operators
(bit-identical to the stiffness assembly), elastic parity with the
linear solid solver, the closed-form uniform plastic load-displacement
curve, the perfect-plastic limit load with end-state failure and
bit-identical rollback replay, step-path independence for proportional
loading, the iteration budget and the first-order algorithmic energy
bookkeeping. Frozen thresholds execute unchanged; per-Gauss-point
analytic deviations are bounded by the propagated runtime residual gate
(recorded as an implementation-era calibration). Results stay
`solved_unverified`.

## Arc-length continuation

`tests/test_continuation.py` exercises schema 1.14 through the public
entries. The battery freezes the design-record anchors: the von Mises
truss closed-form path at every committed point, the analytic limit
point `Ln^3 = L b^2` and both branch turning points `w = h +- c*`,
rigid-rotation invariance of the whole trace (fixed step sizes keep the
two runs aligned), an in-test displacement-control cross-check on the
moment-resisting shallow arch (an independent control law; a
pin-jointed bar chain is a mechanism, so bending members are the correct
arch model), step independence across halved step sizes, cross-chassis
agreement with the load-stepping solver on the monotone branch, the
spherical-constraint residual at every committed step, conservative
energy closure improving with the step size, rollback and budget
negatives with bit-identical duplicate runs, sparse parity, and the
schema 1.14 validation and hashing contracts. Vertex-resolution,
interpolation and trapezoid readings are calibration bounds (parallel
metrics, no gates). Results stay `solved_unverified`.

## External benchmark comparisons

`tests/test_benchmarks.py` exercises the ANF-029 benchmark layer. The
battery freezes the machinery anchors, all synthetic or analytic:

- registration negatives: a case missing its publication, revision, test id,
  selection rule or reconstruction cannot register; diagnostic variants carry
  their own identity and never claim a verdict;
- count-preserving cluster assignment on synthetic repeated-frequency
  spectra, with spread and worst-member error per cluster, extras trimmed
  from the top of the spectrum, truncated spectra and missing members
  blocking, and undeclared thresholds leaving the comparison unrun;
- path extraction on synthetic committed traces: interpolation of both
  series at each bracketed event, direction and segment filters, exact
  boundary samples, unresolved plateaus, occurrence selection, uniqueness
  demands declining with every candidate listed, and unreachable events on
  converged step-budget traces;
- a real von Mises snap-through trace (the schema 1.14 battery's model)
  feeding the extraction adapter, with every turn a local load-factor
  extremum and crossings interpolating to their targets;
- catalogue rejections for unsupported physics (curved shells, skew and
  perforated geometries, plate vibration, thermal) and designed-but-
  unregistered slots;
- the registered real cases: the FV2 double cross verified against the
  closed form (sixteen frequencies, four clusters, per-cluster error
  bounds), the NL7 Lee frame read on both declared branches with the
  observed deflections and candidate directions, the NL7 eligibility under
  its declared rounding budget, and the closed form itself re-derived
  inside the test (published agreement better than `3e-5`).

The registry is no longer empty: three cases are registered (FV2 modal,
NL7 turn-1 and final-rise continuation) and both catalogue slots flipped
to `supported`. The source basis is the D35 amendment to the accepted
design (D33-7): the original P18 (TNSB rev 3) and NNB (rev 1) editions are
not in hand and will not be purchased, so FV2 registers against the
Euler–Bernoulli closed form [derived in methods.md](methods.md#the-fv2-double-cross-frequencies)
— corroborated by four independent public republications of the theory
column — and NL7 registers as an external comparison of the published
reference points with per-case rounding budgets, corroborated by the
published input deck (reference load `EI/L^2`, RIKS stop 31.887) and the
original Lee, Manuel and Rossow paper citation. The committee
finite-element target columns of FV2 stay unregistered: their only open
source is the DIANA verification manual. If an original edition ever
enters the record, the upgrade lands as a dated bullet on the source
cards, not as a rewrite. The exploratory review computations that
motivated the design ([reviews/nafems-verification.md](../reviews/nafems-verification.md))
register no references and set no thresholds.

## Teacher datasets and projection POD

`tests/test_rom.py` exercises the ANF-022 layer (design D37). The
teacher is the released plate solver itself, so the machine anchors are
contract-level rather than physical:

- the family gate rejects every family but `plate_mitc4_hss.v1`
  deterministically, and grid specs validate (ordering, positivity,
  nonzero pressure scaling, mesh shape);
- regeneration reproduces the manifest digest and the snapshot bytes on
  the same platform and environment; the digest covers stable fields
  only, with wall clocks recorded but excluded;
- the split rederives from the machine-readable rule sample by sample
  with no randomness anywhere; failed samples (construction or solve
  failures at the teacher) keep their codes and folds and never enter a
  basis;
- `fit_pod` selects the smallest rank whose worst validation-fold
  per-point error meets the frozen `1e-4`, training projection error is
  monotone in the rank (Frobenius), and a dataset whose validation fold
  never meets the threshold fails the fit rather than loosening it;
- evaluation covers the verdict precedence (`not_fit` >
  `outside_domain` > `reconstructed`), the `isfinite` guard before box
  checks (a naive comparison admits NaN), zero-load `not_applicable`
  rows with the absolute residual, the energy floor switching to
  `scaled_absolute`, and the report JSON round trip;
- the ROM vocabulary stays disjoint from the verification four states,
  and the generation script regenerates the demo dataset reproducibly
  (skipped in the installed-package legs, which stage only `tests/` and
  `examples/` from the source distribution).

The layer evaluates **projections of FEM snapshots**; the 1e-4 threshold
is a teacher-consistency figure — the teacher itself carries about 1.5e-3
against the continuous series (see the MITC4 record above). See the
[ROM data guide](rom-data.md).

## Predictive POD surrogates

`tests/test_rom_surrogate.py` exercises the ANF-023 layer (design D39)
on the same frozen demo grid (digest-anchored on the platform that ran
it; cross-platform comparisons go through thresholds, not bytes):

- the frozen-grid anchors hold for both regressors: rank 4 under the
  train-only selection caliber (trail `r4 ≈ 7.201e-5`), and the test-fold
  worst per-point error meets the pre-implementation frozen bounds —
  ridge ≤ 6e-2, MLP ≤ 1.5e-2 with the parallel rel-L2 ≤ 2e-2 and the
  truncation-floor anchor `4.328e-5` (the deployed basis floor, asserted
  within a quantified tolerance rather than bitwise);
- pressure semantics are exact where the physics is: prediction at q′
  equals q′/q times the prediction at q to machine precision, a fresh
  teacher solve at q′=2500 on test-fold box parameters agrees within the
  MLP bound, negative q flips the sign exactly, q=0 returns the exact
  zero field, and a finite q that would overflow the prediction is
  rejected deterministically (the reachable envelope at the box corner
  stays finite and is recorded);
- box and NaN semantics mirror the projection layer (`isfinite` first,
  box edges never over-reject, non-finite pressure rejected), the split
  rederives from the manifest rule, and no selection step touches the
  test fold;
- the manual backprop passes a central-difference gradient check at
  sampled entries, same-process refits agree at machine tolerance, and
  the fit guards reject splits without >=3 training or >=1 validation
  samples;
- payloads round-trip as JSON (`allow_nan=False`), pin
  `is_estimate: true`, version as `pod-prediction-v1` (schema 1.4) and
  keep the verdict vocabulary disjoint from the verification four
  states; the demo script fits both regressors on site and writes
  nothing.

The bounds quote the frozen dataset's test fold only; one measured
off-grid interior point sits at 3.6e-2 (inside the ridge bound, outside
the MLP test-fold figure) and is recorded rather than hidden. Every
surrogate number is a teacher-consistency figure under the same
composite chain as above — no physical-accuracy claim is made. See the
[surrogate guide](rom-surrogate.md).

## Zig-zag laminated plates

The `laminated_plate_zz` battery (schema 1.15, `tests/test_zigzag.py`)
compares the element with a clean-room (x, z) elasticity strip — the y
direction eliminated analytically (`sigma_y = 0` calibre), solved per
layer with an exponential-matrix modal formulation whose own physical
gates run inside the test (imposed face and interface conditions to
rounding, central-difference equilibrium strictly inside each layer,
Clapeyron closing with per-layer Gauss quadrature). Four cross-ply
layups — [0/90/0] and [0/90/90/0] (the palindromic pair), [0/90/90]
(non-palindromic) and [0/90] (two-layer minimum) — over a/h in {4, 10,
20, 50, 100} at nx = 64 run through the internal entry with hand-built
normalized inputs (the schema 1.8/1.9 fixture convention): SS strip
ends (w = 0 on both x-end columns) plus the minimal in-plane mount, and
consistent closed-form nodal loads of q(x) = q0 sin(pi x / a).

The frozen thresholds (owner, 2026-12-21) bind the thick domain: tau
profile shape L2 <= 12% at a/h = 4 for the palindromic pair (measured
10.71/8.81%; the research modal-side margin was 9.79/7.44%), w_hat <= 5%
across the grid for the pair (measured worst 3.52%) and recovered
sigma_z <= 2% at a/h = 4 (measured 0.90/0.61%). The sigma_z recovery
integrates the transverse shear divergence from the symmetric difference
across the two element centres flanking the evaluation point — a
within-element difference would lose the curvature term entirely
(bilinear w gives d^2w/dx^2 = 0 inside one element). The public
`anf.zigzag.recover_zz_field` carries the same scheme plus the
`d(tau_yz)/dy` term a two-dimensional plate needs (an ny = 1 strip holds
that term as exactly zero); its uniform-pressure closure lands within
3.4% of -p on nx = 32 plates of both row parities (measured 2.1% at
ny = 3, 3.4% at ny = 2, whose centre line sits on a row edge — the
x-side evaluation takes the row-above edge values, the y-side difference
straddles the line), and its tau_xz and recovered sigma_z profiles match
the clean-room strip reference within the same frozen thresholds. The thin-end tau errors grow large (24% at a/h = 20, 479% at
a/h = 100): the transverse shear is a small difference of two large terms
and the bilinear w-interpolation slope error pollutes it — a documented
family limitation, recorded per cell in the frozen table, not a gate.

The frozen vector table records every battery cell at nx = 64 and is
asserted at a relative 1e-6: the recovery chain amplifies rounding
differences across BLAS builds (the solve diverges ~1e-11, the recovered
sigma_z fields ~2e-8 across runners), so one machine's bitwise
reproducibility is asserted by a deterministic double run instead. The
remaining anchors: the element carries exactly six rigid modes (three
membrane, the w translation and two rotations — `ux = k z, w = -k x` is
exactly representable and shear-free in this kinematics), the
Rayleigh-Ritz refinement chain (strain energy monotonically increasing
and bounded by the reference energy), per-case Clapeyron against an
independently rebuilt load vector, dense/sparse path agreement, and the
schema failure codes of the family convention.

## Zig-zag modal analysis

The `laminated_plate_zz` modal battery (schema 1.16, `tests/test_zigzag.py`)
compares the consistent-mass element with a clean-room elastodynamic (x, z)
strip: the y-invariant plate of infinite extent carries `eps_y = 0` (the
plane-strain Pagano calibre — a different relaxation from the static
battery's `sigma_y = 0` block, whose free transverse node rows belong to
the loaded calibre). The per-layer first-order system `y' = A(w^2) y`
carries the inertia in the two C-quotient diagonals; both faces are
traction-free, and the natural frequencies are the roots of the
determinant of the homogeneous face/interface condition matrix (an
LU-determinant sign scan on a log grid plus `brentq`, bracketed by
`max(40 w_EB, 5)` so the thickness-shear/stretch families — they scale
with h, not a — stay inside the bracket at every a/h). The reference's
own physical gates run inside the test: imposed conditions to rounding, a
central-difference dynamic-equilibrium check with the inertia terms
strictly inside each layer, the Rayleigh identity
`w^2 = int(sig:eps)/int(rho |v|^2)` on the full integral, and the
cross-mode mass orthogonality.

The battery layups are the two palindromic stacks — [0/90/0] at nx = 91
(2392 DOFs) and [0/90/90/0] at nx = 79 (2400 DOFs), each the largest
mesh under the family's 2400-DOF cap — over a/h in {4, 10, 20, 50, 100},
on the static battery's strip mounts (SS strip ends plus the minimal
in-plane mount). Asymmetric stacks are explicitly out of scope: their
B-coupled membrane component `u0(x) = U0 cos(lx)` is nonzero at every pin
candidate, so no mount isolates the family root (the corner mount splits
the coupled mode, a midspan mount lets it escape below the root, and no
mount leaves an exact zero-energy translation).

The frozen thresholds (owner, 2026-12-24, design record D45-5): omega_1
closed loop at 0.5% for a/h in {4, 10, 20, 50} and 1.5% at a/h = 100
(measured worst +0.176%/+1.04%); the mode-shape z-profile closure
(best-fit scale at x = a/4, the reference normalized to max-|coefficient|
= 1) at 3e-2 for a/h = 4 and 5e-3 beyond (measured worst 1.80e-2/2.74e-2
at a/h = 4, with a 1.1x margin known thin at [0/90/90/0]); the FEM
eigenpair residual (the 1.4 exact form) at 2e-8 for a/h <= 20 and 2e-7
beyond (thin strips pencil-condition the spectrum, measured worst
2.9e-8); ghost separation with the mass-weighted `w` kinetic share
(ghosts below 0.05 in the leading prefix, physical modes above 0.9,
measured ~1e-7-scale shares for ghosts and 0.998-1.000 for the returned
modes). The spurious counts are frozen exactly (3/3/2/1/1 and 3/3/3/1/1
across the grid).

The frozen vector table (eigenvalues on both sides, the closure ratio and
the profile closure) is asserted at a relative 1e-6; the per-mode
residuals and the reference gate levels are roundoff-dominated and are
gated, not frozen, and one machine's bitwise reproducibility is asserted
by a deterministic double run. The remaining anchors: an independently
scattered (K, M) pair reproduces the solver's frequencies bitwise (the
research machine's own assembly defense, ported), the returned modes'
kinetic shares recompute above 0.9 from an independently scattered mass
matrix, the mass element is symmetric positive definite with the w-only
field integrating to the element mass exactly, and the schema failure
codes follow the family convention (density required, loads rejected,
zero-only prescriptions, the 2400-DOF cap, mode count bounds).

## Zig-zag buckling analysis

The `laminated_plate_zz` buckling battery (schema 1.17,
`tests/test_zigzag.py`) compares the geometric-stiffness element with a
clean-room initial-stress (x, z) strip reference: the per-layer system of
the zig-zag equilibrium under a pre-buckling strain is integrated by the
matrix exponential with the constants of the full 3D compliance inverse,
both faces are traction-free and the interfaces carry the zig-zag
continuity conditions; the critical strain of a half-wave family is the
shallowest compressive root of the determinant over all sign-change
brackets (a scan from one end alone takes the second root of the
thickness-shear family at a/h = 4 and misreports m = 3 there). The
reference's own physical gates run inside the test: the face and
interface conditions to rounding, a central-difference initial-stress
equilibrium check strictly inside each layer, and the Rayleigh identity
of the initial-stress problem.

The battery layups are the two palindromic stacks — [0/90/0] at nx = 91
(2392 DOFs) and [0/90/90/0] at nx = 79 (2400 DOFs), each the largest mesh
under the family's 2400-DOF cap — over a/h in {4, 10, 20, 50, 100}, on
the static battery's strip mounts with the declared compression applied
as consistent end-line loads under the y-symmetric idealization (uy = 0
on the pre-buckling path, uy free in the eigenproblem). Asymmetric stacks
are out of scope (the 1.16 support-isolation limit), as are shear loading
and post-buckling.

The frozen thresholds (owner, 2026-12-29, design record D47-5): the m = 1
closed loop `N_cr(FEM) / N_cr(reference) - 1` at 1.5% for a/h = 4, 0.5%
for a/h in {10, 20}, 1.5% at 50 and 5.0% at 100 (measured worst +2.42% at
100); the m = 2 and m = 3 closures at 2.5% for a/h in {10, 20}, 1.5% at
50 and 5.5% at 100, recorded without a gate at a/h = 4 where the
thickness-shear family interleaves (measured worst 5.08%); the reference's
own gates (face/interface residual 1e-9, measured max 2.9e-12; the
segmented equilibrium check 1e-7 at a/h = 4 and 1e-4 beyond, measured max
8.7e-9 at 4; the Rayleigh identity 1e-5, measured max 5.4e-12) with the
thin-limit records 0.980/0.995/0.9987 of the Kirchhoff load at a/h =
50/100/200 and 0.99965 for a single isotropic layer; and the preload-path
equivalence — the recovered per-element per-ply `sigma_x0` within 1e-9 of
the analytic uniform membrane field (measured max 1.1e-10), the preload
free-DOF residual within the chassis 1e-8 (measured max 1.5e-13) and the
classified eigenpair residual within 2e-7 (measured max 9.8e-11). The
classifier semantics are recomputed from the returned mode shapes (the
thickness-normalized `w` share at least 0.2, the bottom/top-row
correlation above 0.8, the bottom-row half-wave count under the 0.05
threshold reproducing `m`). One plate — 0.4 x 0.3 m, 3 x 2 mm plies,
E1 25 GPa, 8 x 6 elements — is solved in SI units and in the battery's
normalized units and must classify identically: on free rows `m = 1, 2, 3`
with the critical loads equal to 1e-6 (57 543 / 228 519 / 507 590 N/m),
and on the declaration face `spurious_mode_count` 671 with both
diagnostics. Before the share was normalized, the SI leg read every mode
as a ghost (share 0.000; `spurious_mode_count` 706 and no
`buckling_unclassifiable_modes` diagnostic), the normalized leg could not
see it because the battery runs at `h = 1`.

The frozen vector table (the critical loads on both legs and the integer
ghost-prefix counts) is asserted at a relative 1e-6 — only loads and
counts are frozen, every derived metric stays under its gate — and one
machine's bitwise reproducibility is asserted by a deterministic double
run. The remaining anchors: an independently scattered (K, -K_G) pair
with the analytic uniform `sigma_0` reproduces the solver's loads per
half-wave and the ghost prefix at a relative 1e-10; the geometric element
is symmetric and negative semidefinite under compression; the schema
failure codes follow the family convention (the loads block, zero-only
prescriptions, the mesh cap, the mode-count bounds) together with the
declaration-face rules pinned after the first cut — the supports must
leave the uniform pre-buckling shortening realizable (`ux0` fixed on the
x = 0 column only; `clamped`, `edge_fixed` and a prescribed `ux0` off
that column are `unsupported_constraint`), and a pattern-mounted plate
that does carry bending-dominated modes returns the empty-truncated result
with the `buckling_unclassifiable_modes` diagnostic and no RuntimeWarning
instead of an `m = 1` label read off a pinned row. The strip battery's
frozen vectors are unchanged by those rules.
