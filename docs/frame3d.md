# Three-dimensional frames

Schema 1.7 adds linear static spatial frames: two-node members with six
global degrees of freedom per node, Euler-Bernoulli or exact-interpolated
Timoshenko bending, St. Venant torsion and rotational end releases or
springs. Results are returned as Python objects; there is no artifact,
CLI, MCP or viewer entry in this version.

```python
import numpy as np
from anf.elements.frame3d import solve_frame3d
from anf.model import validate_frame3d_model

model = validate_frame3d_model(open("examples/frame3d/cantilever.json", "rb").read())
result = solve_frame3d(model)
print(result.displacement.reshape(-1, 6)[-1])
print(result.relative_residual, result.strain_energy)
```

## Declaration

```json
{
  "schema_version": "1.7",
  "problem_type": "spatial_structure",
  "units": {"length": "m", "force": "N", "stress": "Pa"},
  "model": {
    "nodes": {"root": [0, 0, 0], "tip": [2, 0, 0]},
    "members": {
      "beam": {
        "kind": "frame3d", "i": "root", "j": "tip", "elements": 8,
        "young_modulus": 210000000000, "poisson_ratio": 0.3,
        "section": {"area": 0.02, "iy": 1.6666666666666667e-5,
                    "iz": 6.666666666666667e-5, "j": 4.58e-5,
                    "ip": 8.333333333333333e-5},
        "theory": "euler", "reference_vector": [0, 0, 1]
      }
    },
    "supports": {"root": {"ux": 0, "uy": 0, "uz": 0, "rx": 0, "ry": 0, "rz": 0}}
  },
  "loads": {"nodal": {"tip": {"fz": 1000}}},
  "analysis": {"type": "static"}
}
```

- `nodes` are three finite coordinates with unique positions; every node
  must belong to a member.
- `members` use `kind: "frame3d"`, distinct endpoints, `elements` 1–99 and
  explicit `area`, `iy`, `iz`, `j`, `ip`. No second-order or standard
  section database is provided; `Section.from_circle(diameter)` is the only
  helper.
- `supports` give any of `ux, uy, uz, rx, ry, rz`; zero or a prescribed
  displacement is allowed.
- `loads` only accept global nodal forces `fx, fy, fz` and moments
  `mx, my, mz`. Distributed, member-line and self-weight loads are rejected.
- `analysis.type` must be `static`.
- Limits: 100 mesh nodes, 400 segments, 600 DOFs in total and at most 99
  elements per member. The limits are checked after meshing.

## Section constants and local axes

`j` is the St. Venant torsion constant and enters the stiffness only. `ip`
is the mass polar second moment and enters the consistent mass only. They
are independent inputs: a solid circle has `j == ip`, a general section does
not. The element functions keep the split — `frame3d_local` does not accept
`ip`, `frame3d_mass` does not accept `j`.

`ex` joins member `i` to `j`. The optional `reference_vector` (default
`+Z`) is projected perpendicular to `ex` to give `ey`; `ez = ex × ey`. When
the perpendicular component is below `1e-8` (about `1e-8 rad`), the
reference is replaced deterministically by `+Z`, then `+Y`, then `+X`. The
result records `local_axis_fallback` with the original and actual
references and both angles.

Local DOF order is `[u, v, w, rx, ry, rz]`; `v` is along `ey` (bending with
`iz`), `w` is along `ez` (bending with `iy`), and `θy = -dw/dx`,
`θz = +dv/dx`. Reversing `i` and `j` leaves the physical response unchanged.

## Theory

- `"euler"` (default): Euler-Bernoulli bending with axial and `GJ/L`
  torsion blocks.
- `"timoshenko"`: exact interpolated shear-flexible bending with
  `Φ = 12 EI / (κ G A L²)`; `shear_correction` (default `5/6`) is accepted
  only with this theory. The thin limit tends to Euler; no reduced
  integration is used.

## Rotational end connections

At either member end, a local rotational DOF (`rx`, `ry`, `rz`) can be
released or connected through a linear spring:

```json
"end_connections": {
  "i": {"rx": {"kind": "release"}},
  "j": {"ry": {"kind": "rotational_spring", "stiffness": 1000000.0}}
}
```

Translational releases/springs are rejected. The solver condenses the
rod-end rotation out of the element (Schur complement) and recovers it for
the end actions, rod-end rotations and spring slip; a released DOF has zero
end moment. A release that leaves a zero-energy mechanism makes the global
stability gate report `unstable_or_ill_conditioned` instead of returning a
finite result.

## Results

`Frame3DResult` contains:

- `mesh`: node/member/segment order, coordinates, DOF count and longest
  member.
- `displacement`, `reactions`: global 6N vectors in SI.
- `member_end_actions`: 2×6 local end forces/moments per member, positive
  along the local axes.
- `member_end_rotations`: 2×3 local rod-end rotations, including spring
  slip recovery.
- `local_axes`: `R` and the diagnostic per member.
- `diagnostics`: e.g. `released_dof:<member>:<end>:<dof>`.
- `strain_energy`, `relative_residual`, `backward_error`, `dof_labels`,
  `versions`, `input_hash`.

The free-DOF residual gate is the existing `1e-8` scaled residual; exceeding
it raises `relative_residual_exceeded` and no partial result is returned.

## Verification and limits

The implementation tests cover the design anchors: cantilever closed forms,
superposition and axis reversal, six rigid modes, skew torsion, an L-frame
with bending/torsion coupling, a simply supported skew beam, Timoshenko
thick/slender limits, torsion frequencies with `j ≠ ip`, spring/release
condensation and the 600-DOF residual range. Sparse and dense results agree
within the frozen thresholds.

Not in this version: distributed or member loads, offsets/eccentricity,
warping or section databases, 3D modal/harmonic/transient/buckling entries,
result artifacts, CLI/MCP/viewer. The 400-segment cap cannot bind under the
100-node/600-DOF limit; the check remains as a guard.
