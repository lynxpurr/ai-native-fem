# Mathematical basis and limits

## Beam

For one bending plane, stationarity of
`(1/2) ∫ EI (w'')² dx - ∫ q w dx - P w(L)` defines the model.
The nodal variables are displacement and slope. Cubic Hermite interpolation
enforces their endpoint values. Integrating its curvature products with a
two-point Gauss rule gives the element matrix; the same rule integrates a
uniform line load. The root displacement and slope are zero.

The mathematical reference is D. M. Kochmann's ETH Zurich
[Introduction to Finite Element Analysis, section 12.4](https://ethz.ch/content/dam/ethz/special-interest/mavt/mechanical-systems/mm-dam/documents/Notes/IntroToFEA_red.pdf).
The equations inform this implementation; publication code, figures and teaching
text are not reproduced. Tests use `w(L)=PL³/(3EI)+qL⁴/(8EI)` and the corresponding
root force/moment balance, derived by integrating the differential equation.

## Plate

Let the nodal fields be `w, beta_x, beta_y`, with engineering curvature
`[beta_x,x, beta_y,y, beta_x,y+beta_y,x]` and shear `grad(w)-beta`.
The bending matrix is `Et³/[12(1-nu²)] * [[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]]`.
The shear coefficient is `kGt`, with `G=E/[2(1+nu)]` and default `k=5/6`.
The energy is one half of bending plus shear quadratic forms, minus pressure
work. Four bilinear corner functions interpolate all three fields. Each node
has DOFs `[w, beta_x, beta_y]`. Local nodes run counterclockwise from the lower
left, so the natural-coordinate corners are `(-1,-1), (+1,-1), (+1,+1), (-1,+1)`.
Positive pressure acts in the positive `w` direction. `beta_x` and `beta_y`
are the slope components subtracted from the corresponding derivatives of `w`.
Bending, shear and pressure loads use 2 × 2 Gauss integration.

The default `formulation="q4_full"` evaluates `grad(w)-beta` directly at each
Gauss point. It can severely underestimate thin-plate deflection because of
shear locking. Select `formulation="mitc4_rectangle"` to interpolate the
transverse shear components from the four edge midpoints.

```text
gamma_x_assumed = ((1-eta)/2) gamma_x(0,-1) + ((1+eta)/2) gamma_x(0,+1)
gamma_y_assumed = ((1-xi) /2) gamma_y(-1,0) + ((1+xi) /2) gamma_y(+1,0)
```

Each edge value is the displacement difference divided by edge length, minus
the mean slope component along that edge. The axis-aligned rectangle has a
constant diagonal Jacobian, so the covariant scale for each component cancels
when it is mapped back to physical shear. In the source, ANF's corner order is
3, 4, 1, 2. ANF's `beta_x` is the negative of the paper's `beta_x`, and
`beta_y` has the same sign. The curvature vector changes sign as a whole,
which preserves its energy. See Figure 2 and equations (1)–(7) in
[Bathe and Dvorkin (1985)](https://doi.org/10.1002/nme.1620210213).

Clamping sets all boundary DOFs to zero. Hard simple support sets `w=0` and
the tangential component of beta to zero, with the normal bending moment a
natural boundary condition. `mitc4_rectangle` requires `support="hard_simply_supported"`.
The API builds a uniform axis-aligned mesh from `lx`, `ly`, `nx` and `ny` and
accepts a scalar pressure. For the independent uniform-pressure
reference, sine load modes have coefficient `16q/(pi²mn)` for odd `m,n`.
Minimizing the continuous energy mode by mode gives compliance
`1/(D lambda²)+1/(kGt lambda)`, with `lambda=(m pi/a)²+(n pi/b)²`.
The tests sum these modes directly from the continuous energy described in
[Schöberl's Reissner–Mindlin notes](https://jschoeberl.github.io/iFEM/plates_shells/2_ReissnerMindlin.html).

## Planar truss and frame

A `truss2d` member is a two-node bar with axial strain energy
`(1/2) ∫ EA (u')² dx`. A `frame2d` member adds Euler–Bernoulli bending through
cubic Hermite interpolation of the transverse displacement, so the end
rotations are nodal degrees of freedom. Each node carries `ux`, `uy` and `rz`.
Element matrices and consistent load vectors are formed in local axes and
rotated to global axes before dense assembly. The documented uniform and
linearly varying member loads contribute consistent nodal loads and fixed-end
actions. Prescribed displacements enter the free-system right-hand side, and
reactions come from the assembled force balance.

Schema 1.3 end releases condense the released end rotation out of the element
and retain the corresponding fixed-end moment in the load vector. A rotational
spring adds its stiffness between the beam end rotation and the external node
rotation. Member end actions and station values for axial force, shear and
moment are recovered from the local displacement and the member load. The
formulation is linear, small displacement, planar and rigid-jointed except for
the declared releases and springs; it does not include shear deformation or
3D torsion. See the [planar structure guide](frame2d.md) and
[load case guide](load-cases.md).

## Sparse backend

The optional SciPy backend assembles element triplets in model order, sums
duplicate entries, removes explicit zeros and stores the stiffness in CSR.
The free system is solved in CSC form with SuperLU. Nonzero prescribed
displacements enter as `f_free - K_free,fixed @ u_fixed`, and reactions come
from the original global force balance. Planar structures use diagonal
equilibration and a positive-pivot test on a separate shifted stiffness; the
solve itself uses the unshifted matrix. The free-DOF relative residual limit
remains `1e-8`, and the model fingerprint, result format and verification
checks do not depend on the backend. The dense solver remains the default.
See the [sparse guide](sparse.md).

## Modal analysis

Schema 1.4 forms the generalized eigenproblem `K phi = lambda M phi` on the free
DOFs. The truss uses the 4×4 consistent mass matrix with axial and transverse
translational inertia; it has no transverse stiffness. The frame uses the
Hermite 6×6 consistent mass matrix, including the rotational inertia implied by
the cubic transverse field. Both are rotated to global `ux/uy/rz` and assembled
densely.

Fixed supports are removed from both matrices. A free planar model has three
rigid modes; a supported model must have none. The dense
`scipy.linalg.eigh(K_ff, M_ff)` returns ascending eigenvalues and
mass-normalized modes. Each mode is checked with a relative eigenpair residual:
elastic modes use
`||K phi - lambda M phi|| / (||K phi|| + |lambda| ||M phi||)`, while rigid modes
use `||K phi|| / (||K||_F ||phi||)` because the elastic denominator vanishes.
The solver also checks mass orthogonality and rejects negative eigenvalues,
rigid-mode mismatches and zero-energy modes in supported models. Requesting more
modes than the free DOF count returns the available modes and sets `truncated`;
it never pads zero frequencies.

Modal analysis is available through Python only. It requires the `sparse` extra
(SciPy); a base installation reports `backend_unavailable`. The 600-DOF planar
cap keeps the dense eigensolver practical, and no sparse modal path or plate
mass matrix is included. See the [modal guide](modal.md).

## Spatial frame

A two-node spatial member carries global `[ux, uy, uz, rx, ry, rz]` at each
node. `ex` joins the nodes; `ey` is the reference vector projected perpendicular
to `ex` and `ez = ex × ey`, with local `θz = +dv/dx` and `θy = -dw/dx`. The
axial `EA/L` and St. Venant `GJ/L` blocks are exact; the two bending planes use
Euler–Bernoulli blocks by default. `theory: "timoshenko"` uses the exact
interpolated block with `Φ = 12 EI/(κ G A L²)`, where `κ` comes from
`shear_correction` (default `5/6`). The torsion constant `j` enters only the
stiffness and the mass polar moment `ip` only the consistent mass. Rotational
releases and springs are condensed by a Schur complement on the member-end
rotation and recovered for the end actions; translational connections are not
supported. The free-DOF residual gate is the same `1e-8`; the result is in
memory and has no artifact entry.

## Membrane and flat composite field

`anf.fields.solve_flat_field` combines a bilinear Q4 plane-stress membrane with
the plate bending block on one coplanar rectangle, so in-plane stretching and
transverse bending act on one displacement field. Each node carries the field
axes `[u, v, w, beta_x, beta_y]` with `gamma = grad(w) - beta`, the same slope
convention as the plate, and there is no drilling DOF. The membrane uses full
2x2 Gauss integration and is therefore subject to parasitic shear in in-plane
bending; that limitation is explicit and no reduced integration or incompatible
mode is used. The material is isotropic or orthotropic with an optional
material-axis rotation, `A = t Qbar(theta)` and `D = t^3/12 Qbar(theta)` with
`B = 0`, and one transverse shear modulus `kappa g_trans t` serves the bending
block. Membrane forces and plate moments are reported as separate labels. See
[Flat field kinematics](field-kinematics.md).

## Laminated plates

`anf.laminates.solve_laminated_plate` extends the flat composite field to a
bottom-to-top ply stack (schema 1.9): each ply contributes its rotated
`Qbar(theta_k)` to the section matrices `A = sum Qbar t`,
`C = sum Qbar t zbar` (the classical coupling matrix `B`),
`D = sum Qbar (t zbar^2 + t^3/12)` and the transverse-shear integral
`A_s = sum A_k^T diag(g13, g23) A_k t`. The kinematics stay
`u = u0 - z beta` with `eps(z) = eps0 - z kappa`, so the element carries the
coupling block `K_mb = -integral(B_m^T C B_b)` and the reported moment is the
kappa-conjugate `M = -C eps0 + D kappa`, which reduces to the schema 1.8
`D kappa` for a symmetric stack. A single scalar `shear_factor` multiplies
the whole 2x2 shear block. The `q4_full` formulation shear-locks on thin
plates (an explicit limitation; use `mitc4_rectangle`), per-ply stresses are
constitutive recoveries at the ply surfaces, and a laminate under schema 1.8
is rejected so no declaration can lose the coupling matrix. See
[Laminated plates](laminates.md).

## Coupled stiffened plates

`anf.coupling.assemble_coupled_structure` extends the flat composite field
with 1..16 eccentric beam ribs of one direction (schema 1.10): each rib is a
frame3d line at height `z = e` whose nodes coincide with the plate mesh
nodes, tied by six exact rigid-offset rows per node - three arm translations
(`u_B = u_P - e*beta_x_P` etc.), two in-plane rotation equalities, and the
drilling stitch (the slope of the eccentric line, a forward difference with
the last node positive-oriented backward). All beam DOFs are slaves and the
assembly condenses exactly, `K_cond = K_plate + T^T K_beam T`: no penalty
factor, no multiplier, and the zero-rib degeneration is bit-identical to
the schema 1.8 path. The rib theory defaults to timoshenko (the
independent (v, theta) pair absorbs the plate line shear `w,x - beta_x`;
an euler rib records its mesh-refinement deviation). The result carries
the per-rib interface recovery - beam displacement, member end actions
and tie force rows - alongside the coupled matrix and partition. See
[Coupled stiffened plates](coupling.md).

## Nonlinear 2D frames

The geometrically nonlinear planar frame solver (schema 1.12) uses
length-corrected corotational members: the local member matrix keeps the
linear Euler-Bernoulli form, the axial measure adds the curvature bulge of
the member's own cubic interpolation (which removes the membrane locking
of the plain chord stretch at realistic axial ratios and yields
fourth-order arc-bend convergence), the chord stretch is evaluated as
`(Ln^2 - L^2)/(Ln + L)` term by term so the cancellation floor stays
proportional to the deformation, and the local end rotations are
increments, giving machine-precision rigid-rotation objectivity. The
chassis marches the conservative reference load through uniform levels
with full-step Newton (a displacement-blowup safeguard and a stall
counter instead of residual-monotone line searches, which crawl on the
benign membrane transient of bending predictors), re-equilibrating the
total load each level on a diagonally equilibrated, legitimately
indefinite tangent. The relative 1e-8 convergence gate carries an
`eps * cond` floor model; a failed or short-delivered final level rolls
back to the last true equilibrium instead of reporting a shrunken load as
success. See [Nonlinear 2D frames](nonlinear-beam.md).

## Restrictions

The plate model is limited to homogeneous isotropic, rectangular and
small-displacement cases. The schema 1.8 flat composite field adds the
orthotropic plane-stress membrane on the same rectangle, limited to one
coplanar rectangle, a homogeneous symmetric section, nodal forces, uniform
pressure and prescribed displacements, with no artifact, CLI or MCP surface.
The schema 1.9 laminated plate keeps the same rectangle, supports and loads
with a constant-thickness ply stack (..64 plies, one layup over the field),
per-ply inline materials and a single scalar shear factor; interlaminar
three-dimensional stress recovery, variable-thickness stacks and thermal or
moisture loads are out of scope. The schema 1.10 stiffened plate adds
eccentric beam ribs of a single direction on the same rectangle (crossing
directions and duplicate lines are rejected); beam-solid coupling, curved
shells and multi-interface constraint DAGs stay out of scope.
Planar models are limited to the documented node,
member, support and load forms, with releases and springs only where declared.
Spatial frames are limited to the schema 1.7 node, member, section, support,
nodal-load and rotational-connection forms; distributed loads, offsets,
warping, 3D dynamics and artifacts are not included.
Schema 1.2/1.3 batch runs, parameter studies and native mesh import are Python
interfaces; the CLI and MCP accept single-solve schema 1.0/1.1 declarations.
Parameter studies cover a schema 1.0 cantilever with a tip force, and native
meshes cover planar members and uniform rectangular plates. Modal analysis is
limited to the planar constant-section truss/frame forms with consistent mass,
small displacements and zero supports; it does not include plate mass, shear
deformation, rotary inertia, damping or nonlinearity. The
[validation record](validation.md) lists the tested material, thicknesses,
boundary conditions and loads.

Solid blocks (schema 1.11) solve small-strain linear elasticity on one
structured axis-aligned hexahedral block of fully integrated 8-node Hex8
elements with the same numerical discipline: a Jacobi-scaled spectral
stability gate, an unscaled dense solve, a 1e-8 free-DOF relative residual
gate with the effective right-hand side, fixed-row reactions and the shared
energy bracket order. Face pressures load against the outward normal with
exact 2x2 face quadrature; the stress recovery stays per-element at the
Gauss points and corners without cross-element averaging. Fully integrated
hexahedra lock in slender bending and near-incompressible bending — both
are declared limitations with recorded visibility gates and a measured
residual-gate failure boundary near nu = 0.5. Results require independent review for an
engineering application.

Inputs are stored as finite Python floats and integer mesh counts, including
when NumPy scalar inputs are supplied. The model-size caps limit memory use;
they do not guarantee that every parameter combination is numerically solvable.
Non-finite calculations, a singular constrained system or a free-DOF relative
residual above `1e-8` raise `ArithmeticError`. The residual divides by the actual
free-load norm, with scaling to avoid overflow/underflow; zero load requires
zero free imbalance. Invalid input raises `ValueError`.


## J2 plastic solids

The plastic solid solver (schema 1.13) carries small-strain associative
J2 plasticity on the solid block: additive strain split, von Mises yield
with isotropic linear hardening, and an exact closed-form radial return
with `delta_lambda = f_tr / (3G + H)` — the closest-point projection for
this class needs no local iteration and its normalization is safe by
construction. The global Newton iteration linearizes through the
consistent (algorithmic) tangent in closed form, preserving quadratic
convergence; the elastic branch is the elastic matrix itself. The
chassis is the nonlinear-frame discipline applied to solids: total-load
equilibrium per level, full steps with a displacement-blowup safeguard
and a stall counter, halving retry, the end-state rule (a final level
delivered short of the request — e.g. past a perfect-plastic limit point
— is a failure, not a shrunken success) and rollback to the last true
equilibrium with per-Gauss-point states committed only at converged
levels. The residual is normalized by the level's initial imbalance,
which reduces to the load-increment norm under pure load control and
stays well-defined under prescribed-displacement control. Energy
bookkeeping reports the elastic strain energy, the exact algorithmic
increment work (whose excess over the path work closes first-order in
the ladder) and the trapezoid external work as parallel record
quantities. See [Small-strain plasticity](small-strain-plasticity.md).

## Arc-length continuation

The continuation solver (schema 1.14) traces the equilibrium path of the
corotational planar models past limit points. The constraint is the
sphere `||S du||^2 + psi^2 dlam^2 = dl^2` on the nonlinear-frame residual
metric `S` (rotations folded by the longest member length), with the load
scale `psi = ||S K0^-1 R||` derived from the model's own initial linear
predictor — no user knob. The predictor is a secant along the previous
committed increment (the first step uses the tangent direction), which
keeps its direction through load-factor turning points where the
displacement increment degenerates; the corrector poses the constrained
Newton step as a quadratic in the load-factor increment and picks the
root by the cosine rule, failing the step when the sphere misses the
path. The arc length only grows on fast steps; shrinking is triggered by
actual step failures (halving retry with rollback to the last committed
equilibrium), and the residual is normalized by the step-start predictor
imbalance. Arc length makes no load-target promise: a healthy trace that
exhausts its step budget ends `converged` with
`stopped_by="step_budget"`, while `non_converged` is a solver failure
with the state rolled back. A limit-point tangent singularity is a step
event here — the attempt halves and retries — and the sparse tangent
path skips the SPD structural gate because continuation tangents are
legitimately indefinite. The finite-strain research boundary is recorded
in [Nonlinear formulation research](research/nonlinear-formulation.md).

## The FV2 double cross frequencies

The pin-ended double cross of NAFEMS FV2 — eight 5 m arms at exact 45-degree
diameters on one shared centre node, RECT 0.125 m square section
(E = 200 GPa, nu = 0.3, rho = 8000 kg/m3), outer ends pinned with free
rotations — has a theory column that decomposes exactly into Euler–Bernoulli
arm roots, so the registered reference is derived here rather than
transcribed. For one arm, bending vibration gives

`f = (beta L)^2 sqrt(E I / (rho A)) / (2 pi L^2)`

with `A = 0.015625 m2`, `I = 0.125^4/12 m4` and `L = 5 m`, so the scale is
`sqrt(EI/(rho A))/(2 pi L^2) = 1.148593 Hz`. The centre node carries one
shared rotation, which sorts the arm-pattern space into two families:

- The fully in-phase pattern rotates the centre. Each arm then behaves as a
  pin-ended beam, whose roots `(beta L)^2` are `pi^2` and `(2 pi)^2`. The sine
  arm shapes carry zero end curvature, so they demand no clamping moment, and
  the common end rotation equals the shared node rotation exactly — the
  in-phase combination is unique, so each root contributes one mode.
- Every orthogonal combination holds the centre stationary, so each arm is
  clamped at the centre and pinned at its outer end, with roots
  `(beta L)^2` in `{3.926602313^2, 7.068582746^2}` — the solutions of
  `tan(beta L) = tanh(beta L)`. The clamping moments of the eight arms act
  about the same axis and cancel exactly in the seven-dimensional zero-sum
  subspace of the eight-arm pattern space, so each root contributes seven
  modes. (Centre translations meet the axial stiffness of the collinear
  arms and lie well above this band.)

Multiplying through gives the derived spectrum `11.336246`,
`17.709380` (sevenfold), `45.344984` and `57.389734` (sevenfold) Hz, which
reproduces the P18 theory column as republished by the Abaqus benchmark
guide, the DIANA 10.2 verification manual (table 3.35), FERS and OpenSees
Digital to better than `3e-5` relative. The committee finite-element target
columns (which carry their own reference discretization) are not registered;
see the [benchmark guide](benchmarks.md) and the
[validation record](validation.md).

## Zig-zag laminated plates

`anf.zigzag.solve_laminated_plate_zigzag` (schema 1.15
`laminated_plate_zz`, design record D43) expands the in-plane displacements
through the thickness as the smooth global cubic plus free piecewise-affine
hats of the interior interfaces —
`u_x(z) = ux0 + ux1 z + ux2 z^2 + ux3 z^3 + sum_m cx_m H_m(z)`, the same form
for `u_y(z)`, and `w = w0` (the plate calibre: `eps_z = 0`,
transverse-shear factor 1). Each node carries
`[ux0..ux3, cx1..cx_{n-1}, uy0..uy3, cy1..cy_{n-1}, w]` — `2n + 7` DOFs
(13 for the three-ply stack); the hats make the interface kinks free node
DOFs, so every basis is C0 across the interfaces by construction. Plies are
cross-ply at exactly 0 or 90 degrees with one shared thickness (2..8 plies);
element matrices integrate the weak form exactly — 2x2 Gauss in-plane and
4-point Gauss per layer — with the per-ply rotated in-plane stiffness and
the field-axis transverse-shear block of
`anf.laminates.ply_transverse_shear`. The mesh is one coplanar rectangle
(`nx >= 2`, `ny >= 1`, a 2400-DOF cap; a one-element-wide row is the strip
calibre of the cylindrical-bending battery). The result carries per-ply
surface stresses and transverse shear (constitutive recovery at the
element centre). The transverse normal stress is a separate equilibrium
recovery, never a constitutive output: `anf.zigzag.recover_zz_field`
returns the `ZZField` through-thickness profiles — `tau_xz(z)` and
`sigma_x(z)` constitutive on the centre line, `sigma_z(z)` the equilibrium
recovery integrated from the traction-free top face, whose closure on the
loaded bottom face carries the applied pressure. See the
[model format](model-format.md) and the
[validation record](validation.md).

## Zig-zag modal analysis

`anf.zigzag.solve_laminated_plate_zigzag_modal` (schema 1.16
`laminated_plate_zz`, design record D45) solves the free-vibration problem
`K phi = lambda M phi` of the same zig-zag element as the static 1.15
family: the consistent mass is the companion assembly of
`anf.zigzag.zigzag_element` — `integral of rho_ply (u_x^2 + u_y^2 + w^2) dV`
with `rho * I_3` on the displacement components (no ux/uy/w cross terms),
the same 2x2 in-plane and 4-point per-layer Gauss skeleton, per-ply
densities (a required `density` on every ply) and the rotary inertia of the
through-thickness expansion included automatically (no reduction, no
lumping). The declaration carries no loads (the 1.4 precedent) and every
prescribed support value must be zero (the 1.6 precedent); the analysis
block is `{"type": "modal", "modes": n}` with `n` from 1 to 20 (default 6).

The solve constrains the free DOFs and calls the dense SciPy generalized
eigensolver on the full spectrum (the 2400-DOF cap of the 1.15 family
bounds the cost), then classifies the ascending spectrum by the
mass-weighted `w` kinetic energy share `phi^T M_ww phi / phi^T M phi`:
membrane ghost modes — a leading prefix with a share below 0.05 that
revives in the ux2/cx-rich channels under the static battery's mounts —
are counted in `spurious_mode_count` and never returned; the returned
physical modes (share above 0.9) are mass-normalized, sign-fixed to a
positive largest component and carry the per-mode residual
`||K phi - lambda M phi|| / (||K phi|| + lambda ||M phi||)`. The result
contract is `anf.zigzag.PlateZigZagModalResult`; `dof_labels` are the
full-layout `ZigZagLayout` strings (`"node3/uy1"`), with zero rows on the
constrained DOFs.

The modal battery covers the two palindromic stacks `[0/90/0]` (nx = 91)
and `[0/90/90/0]` (nx = 79) over `a/h` in {4, 10, 20, 50, 100} against a
clean-room elastodynamic strip reference (`A(w^2)` per-layer system,
LU-determinant characteristic scan and `brentq`); asymmetric stacks are
out of scope — their B-coupled membrane component cannot be isolated under
pin mounts (a support-isolation limit, recorded as such in the SPEC). The
result serializes through the family module:
`anf.zigzag.save_zigzag_modal_result` writes the versioned
`modal-results-v1.16` artifact directory (manifest last, arrays
digest-checked) and `anf.zigzag.load_zigzag_modal_result` restores it
after revalidating the declaration, the input hash, the DOF label order,
the array shapes and the digest. See the
[model format](model-format.md), the [modal guide](modal.md) and the
[validation record](validation.md).

## Zig-zag buckling analysis

`anf.zigzag.solve_laminated_plate_zigzag_buckling` (schema 1.17
`laminated_plate_zz`, design record D47) solves the linear bifurcation
problem `K phi = lambda (-K_G) phi` of the same zig-zag element. The
geometric stiffness `anf.zigzag.zigzag_element_geometric` is
`integral of sigma_x0(z) G^T G dV` over the three x-gradients of the
kinematics — the membrane x-gradients of the ux and uy through-thickness
bases and `w,x` — with the pre-buckling stress `sigma_x0` constant per
ply, integrated on the same Gauss skeleton as the stiffness element. The
pre-buckling idealization is the y-symmetric uniform membrane state of
the palindromic cross-ply stacks: the declared `compression_nx` (N/m,
compression positive) enters as consistent end-line loads on the ux basis
of the two x-end columns with every uy DOF held at zero (the plane-strain
strip of the reference), the per-ply traction family
`sigma_0(k) = Qbar_11(k) eps_0` with
`eps_0 = -compression_nx / sum_k Qbar_11(k) h_k` is recovered per element
and ply, and `K_G` is assembled from it. The buckling eigenproblem runs
on the declared supports with uy free (the `u_y,x` geometric term is a
general-plate physics path): `K_G` is negative semidefinite under
compression and cannot serve as the B matrix, so the solve is
`eigh(-K_G, K)` and the largest mu gives the smallest critical load
`lambda = 1/mu`. The analysis block is `{"type": "buckling", "modes": n}`
with `n` from 1 to 20 (default 3); every prescribed support value must be
zero; and the supports must leave the uniform pre-buckling shortening
`u_x = eps_0 x` realizable — `ux0` may be fixed on the x = 0 column only,
so `bending: clamped` and `inplane_mount: edge_fixed` are rejected
(`unsupported_constraint`), as is a prescribed `ux0` off that column.

The classifier is the strip calibre of the battery: a mode is a
candidate when its thickness-normalized `w` share reaches 0.2 (the
membrane ghosts below it form a leading prefix counted in
`spurious_mode_count`). The share is taken on the mode vector with the
`ux_k` / `uy_k` coefficients weighted by `h^k` (they multiply `z^k`, so
a plain Euclidean share would follow the length unit and read every mode
of an SI plate as a ghost); y-symmetric
when the bottom and top node rows of `w(x)` correlate above 0.8, and
labelled `m` by the bottom-row half-wave count under the `0.05 max|w|`
threshold; the first mode labelled for one `m` is its smallest load. The
classifier reads the `j = 0` and `j = ny` rows, and both schema bending
rules pin the boundary `w` ring: a row with zero range has neither a
correlation nor a half-wave structure, so such a mode is unclassifiable
and skipped. A declaration therefore returns the honest empty-truncated
result (`mode_count` 0, `truncated` true, with the
`buckling_unclassifiable_modes` diagnostic when bending-dominated modes
were present); the classified capability is the battery's, through the
internal entry. The result contract is
`anf.zigzag.PlateZigZagBucklingResult`: `critical_loads` (the declared
`compression_nx` times the positive load factor, one per labelled `m`),
`half_waves`, the full-layout modes with `"node3/uy1"` labels and a
positive largest component, the per-mode residuals
`||K phi - lambda G phi|| / (||K phi|| + lambda ||G phi||)`, the
recovered `prebuckling_ply_stresses` and `preload_residual`; the error
codes follow the schema 1.6 chassis. The result serializes through the
family module: `anf.zigzag.save_zigzag_buckling_result` writes the
versioned `buckling-results-v1.17` artifact directory (manifest last,
arrays digest-checked) and `anf.zigzag.load_zigzag_buckling_result`
restores it after revalidating the declaration, the input hash, the DOF
label order, the array shapes, the digest and the value ranges. The
battery covers the two palindromic stacks `[0/90/0]` (nx = 91) and
`[0/90/90/0]` (nx = 79) over `a/h` in {4, 10, 20, 50, 100} against a
clean-room initial-stress (x, z) strip reference (per-layer exponential
matrix with the constants of the full 3D compliance inverse; the
shallowest compressive root of the face/interface determinant over all
sign-change brackets); asymmetric stacks, shear loading and post-buckling
are out of scope. See the
[model format](model-format.md), the [buckling guide](buckling.md) and the
[validation record](validation.md).
