# Flat field kinematics

`anf.fields.solve_flat_field` solves one coplanar rectangular composite field:
a bilinear Q4 plane-stress membrane and the plate bending block share the same
nodes, so in-plane stretching and transverse bending act on one displacement
field. The result is an in-memory `FlatPlateFields` object; schema 1.8 has no
artifact, CLI or MCP surface.

## DOF layout

Each node carries five **field-axis** DOFs `[u, v, w, beta_x, beta_y]`:

- `u`, `v` are the in-plane displacements along the field axes `e1`, `e2`;
- `w` is the displacement along the field normal `e3 = e1 x e2`;
- `beta_x`, `beta_y` are the bending slopes in the shear equation
  `gamma = grad(w) - beta`, the same convention as `anf.plate`.

There is no drilling rotation. A coplanar field absorbs the in-plane rigid
rotation through the `u`, `v` rigid mode, so the node needs no in-plane
rotational DOF. A folded or non-coplanar assembly would need one and is
rejected; no placeholder stiffness is ever added to hide it.

Node numbering is `j * (nx + 1) + i` with `i` along `lx` (`e1`) and `j` along
`ly` (`e2`); element corners run counter-clockwise from the lower-left corner.
The optional `orientation` block (`origin`, `e1`, `e2`) places the field in
global space: the axes must be orthonormal within `1e-12`, and `e3` is derived
as `e1 x e2`, so the frame is right-handed by construction. Nodal forces are
given in global XYZ and are projected onto the field axes; displacements,
reactions and stresses are reported in the field axes and can be mapped back
with `FieldLayout.to_global`.

## Material axis

`material.kind` is `isotropic` (`young_modulus`, `poisson_ratio`) or
`orthotropic` (`young_modulus_1`, `young_modulus_2`, `poisson_ratio_12`,
`shear_modulus_12`). `axis_angle_deg` rotates material axis 1 from `e1` about
`e3`, right-handed, and must lie in `[-180, 180)`; an out-of-range angle is
rejected rather than silently reduced. The rotated stiffness `Qbar(theta)`
follows the second-order tensor transformation, so `Qbar16` is nonzero for
`theta != 0` and the exact uniaxial field carries the shear strain
`gamma = S61 sigma1`. One `transverse_shear_modulus` (default `G12`) serves the
plate block; separating `G13` from `G23` is out of scope.

Stability requires finite positive moduli and `abs(nu12) < sqrt(E1 / E2)`;
anything else is rejected as `invalid_value`.

## Supports and prescribed displacements

`supports.bending` is `clamped` or `hard_simply_supported` with the boundary
rule of `anf.plate`; `mitc4_rectangle` still requires hard simple support.
`supports.inplane_mount` is one of:

- `minimal` (default): `u` and `v` at the lower-left corner and `v` at the
  lower-right corner, which removes the three in-plane rigid modes;
- `edge_fixed`: `u` and `v` on every boundary node;
- `prescribed_only`: no in-plane preset, so the in-plane DOFs come from
  `prescribed` alone.

`supports.prescribed` maps a node to any of `u`, `v`, `w`, `beta_x`, `beta_y`
with a zero or nonzero value, and interior nodes are allowed. A DOF that the
support pattern already fixes is rejected as `invalid_value` instead of being
merged or silently overridden. Prescribed values are applied once through
`f_free - K_fc g`. If a rigid mode survives, the solver reports
`unstable_or_ill_conditioned`; it never adds a diagonal placeholder.

## Loads

`loads.nodal` maps a node to a global XYZ force and `loads.pressure` is a
uniform pressure along `+e3`, which produces a positive `w` deflection. Edge
tractions, body forces, self-weight and non-uniform pressures are out of scope.

## Result labels

`element_membrane_forces` are membrane forces `(Nx, Ny, Nxy) = t * sigma` in
N/m and `element_moments` are plate moments `(Mx, My, Mxy) = Db * kappa` in
N*m/m. They are separate labels and are never merged into one table: a
membrane-only load case reports exactly zero moments and a pure pressure case
reports exactly zero membrane forces. Strains and stresses are recovered at the
element centre in the field axes, with `element_stress_material_axes` as the
material-axis view.

`relative_residual` is the free-DOF Euclidean residual of the effective system
`f_free - K_fc g`, checked against the unchanged `1e-8` gate; `backward_error`
and `scaled_residual` are diagnostics that do not replace it.
`verification_status` stays `solved_unverified`, because the residual gate is a
numerical check and not a verification against an independent reference.

## Known limitation: parasitic shear

The membrane element uses full 2x2 Gauss integration, so an in-plane
bending-dominated problem is too stiff. On the `L/h = 10` cantilever strip of
the design study the tip displacement is 28.5% of the Timoshenko estimate on a
`4x1` mesh and 98.8% on `64x16`, converging monotonically. This is a documented
limitation of the fully integrated Q4 membrane and not an accuracy claim; no
selective reduced integration and no incompatible mode is used, and the bending
side keeps the documented `q4_full` shear-locking behaviour of `anf.plate`.

## Sizes

The mesh is limited to `5 * (nx + 1) * (ny + 1) <= 1800` DOFs (360 nodes), and
`nx`, `ny` are at least 2. Element-level fixtures such as a `1x1` field or the
parasitic-shear refinement study run outside this envelope.
