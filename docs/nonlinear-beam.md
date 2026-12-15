# Nonlinear 2D frames

Schema 1.12 `nonlinear_structure` solves the geometrically nonlinear static
response of a planar frame or truss under conservative nodal loads with
load-stepped Newton iterations. The declaration is a versioned SI document;
the result is an in-memory Python object with no artifact, CLI or MCP
surface, and it never claims verification.

```python
from anf.nonlinear import solve_load_steps

result = solve_load_steps(document)
result.status           # "converged" or "non_converged"
result.displacement     # [ux, uy, rz] rows at frame nodes, rolled back on failure
result.reactions        # support rows of the force balance
result.member_end_actions   # per segment: (tension, moment_i, moment_j)
result.history          # IterationHistory per committed level
```

## Members and kinematics

Members are `truss2d` (axial rigidity `E * A`) or `frame2d` (plus bending
rigidity `E * I`, Euler-Bernoulli) between named nodes, exactly as in the
linear structure schema; a node touched only by trusses carries no
rotational DOF. The kinematics are corotational: each member carries a
frame aligned with its current chord, and the deformation measures are the
chord stretch and the end rotations relative to that chord, so a rigid
rotation of the whole model leaves the state unchanged to machine
precision. The axial measure is **length-corrected**: the material stretch
adds the curvature bulge of the member's own cubic interpolation, which
keeps bent members free of spurious membrane locking at realistic axial
ratios and reproduces the circular-arc bend of a constant moment at fourth
order in the member length.

Loads are conservative nodal forces `fx`/`fy` and moments `mz` (moments
only at frame nodes); their directions stay fixed in the global frame.
Follower loads, member line loads, end releases, member subdivision and
prescribed nonzero displacements are out of scope. Supports restrain
`ux`/`uy`/`rz` to zero.

## Solve semantics

The reference load is marched through uniform levels (default 16 steps).
Each level re-equilibrates the **total** load with full-step Newton
iterations; the default acceptance takes the full Newton step, and a
displacement-based safeguard halves it when the step norm exceeds four
times the previous one or a trial state turns non-finite. A level that
fails is retried at halved increments (default budget 8). Convergence is
the relative free-force residual (moments folded into force units by the
longest member length) at the default `1e-8`, on a tangibly equilibrated
solve whose achievable floor is `eps * cond` of the diagonally equilibrated
tangent.

A **non-converged run rolls back**: the returned displacement is the last
committed equilibrium, never a mid-iteration state, `levels` reports what
was actually reached, and `failed_level` names the miss. A run whose final
level only commits short of the final request — subdivision stalling just
below a limit point — is a clear non-convergence, not a shrunken final
load reported as success. Load control cannot trace past a limit point;
that is the arc-length method's territory. The strain energy is the
corotational state function and the external work is the trapezoid
quadrature over the committed levels, so the two agree as the step count
grows.

## Failure codes and applicability

| Code | Meaning |
| --- | --- |
| `singular_tangent_or_mechanism` | the very first tangent solve failed: a free DOF carries no stiffness (mechanism or free body) |
| `degenerate_member` | a member chord collapsed to zero length |
| `non_finite_state` | non-finite tangent spectrum |
| `rotation_branch_ambiguous` (warning) | a member chord left the one-turn `atan2` branch along the path |

A member whose chord rotates past pi (a full fold) is outside the one-turn
branch: the solver tracks unwrapped rotations and flags the result instead
of failing silently, and very coarse meshes at extreme rotations may end
`non_converged` with a rolled-back state — refine the member count rather
than loosening the tolerance. Analysis options are part of the declaration
(`steps`, `residual_tolerance`, `max_iterations`, `max_halvings`) and enter
the canonical input hash; the sparse direct path
(`solve_load_steps(document, sparse=SparseSolve())`) applies the same
structural gate as the linear solvers.

## Example

The clamped beam below bends into a exact circular arc under an end
moment of `pi/2 * EI / L`; with two members the tip lands within `2e-4`
of the analytic position, and the convergence is fourth order in the
member count (eight members reach `7e-7`; the battery in
`tests/test_nonlinear_beam.py` freezes these anchors).

```python
import math

document = {
    "schema_version": "1.12",
    "problem_type": "nonlinear_structure",
    "units": {"force": "N", "length": "m", "stress": "Pa"},
    "model": {
        "nodes": {"a": [0.0, 0.0], "b": [0.5, 0.0], "c": [1.0, 0.0]},
        "members": {
            "ab": {"i": "a", "j": "b", "kind": "frame2d",
                    "young_modulus": 1.0, "area": 1.0e6,
                    "second_moment": 1.0},
            "bc": {"i": "b", "j": "c", "kind": "frame2d",
                    "young_modulus": 1.0, "area": 1.0e6,
                    "second_moment": 1.0}},
        "supports": {"a": {"ux": 0.0, "uy": 0.0, "rz": 0.0}}},
    "loads": {"nodal": {"c": {"mz": 0.5 * math.pi}}},
    "analysis": {"steps": 8},
}
result = solve_load_steps(document)
assert result.status == "converged"
```

## Arc-length continuation

Load control cannot pass a limit point: subdivision stalls just below it
and the run fails clearly with the state rolled back. Schema 1.14 adds
arc-length continuation over the same model domain for tracing the
equilibrium path past limit points and snap-through; see
[Methods: arc-length continuation](methods.md) and
[Model format: schema 1.14](model-format.md). Load control remains the
schema 1.12 entry.
