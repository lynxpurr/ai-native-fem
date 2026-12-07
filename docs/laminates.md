# Laminated plates

Schema 1.9 `laminated_plate` solves the linear static first-order
shear-deformation theory (FSDT) response of one rectangular laminated plate
with the fully coupled membrane-bending element. The declaration is a
versioned SI document; the result is an in-memory Python object with no
artifact, CLI or MCP surface.

```python
from anf.laminates import solve_laminated_plate

result = solve_laminated_plate(document)
result.displacement          # field-axis [u, v, w, beta_x, beta_y] per node
result.element_moments       # kappa-conjugate moments per element centre
result.element_ply_stresses  # per-ply lower/upper surface stresses
```

## Layup order and the z convention

`model.material.plies` is the stack from the bottom ply to the top ply, and
the stack is centred on the mid-plane: `plies[0]` is the bottom ply and
`z = 0` sits at the total-thickness midpoint. The total thickness is the sum
of the ply thicknesses; a model-level `thickness` field does not exist and is
rejected. Each ply carries its own inline isotropic or orthotropic material
block, its orientation `angle_deg` in `[-180, 180)` degrees (right-handed,
counter-clockwise positive, relative to the field `e1` axis; out-of-range
angles are rejected, never reduced) and its thickness. `transverse_shear_13`
and `transverse_shear_23` are optional per ply and default to the ply
material's `G12`. The orientation lives on the ply, not on the material, so
one material block can serve plies at different angles.

The field basis `orientation` follows schema 1.8 with one addition: the basis
must be right-handed (`e3 = e1 x e2` pointing along +Z), because the plies
stack bottom-to-top along `e3` and the uniform pressure acts along `+e3`.

## Kinematics and the reported moments

The kinematics continue the released plate convention `gamma = grad(w) -
beta`, which fixes `u = u0 - z beta_x`, `v = v0 - z beta_y` and
`eps(z) = eps0 - z kappa`. The section resultants are

| Resultant | Definition | Unit |
| --- | --- | --- |
| `element_membrane_forces` | `N = A eps0 - C kappa` | N/m |
| `element_moments` | `M = -C eps0 + D kappa` (kappa-conjugate) | N*m/m |
| `element_shear_forces` | `Q = shear_factor * A_s gamma` | N/m |

`C` is the classical coupling matrix `B = sum Qbar_k t_k zbar_k` of the
layup. For a symmetric layup `C` is exactly zero and `M` reduces to
`D kappa`, matching the schema 1.8 `element_moments` semantics bit for bit.
**Literature values map with a sign flip**: `kappa_ours = -kappa_lit` and
`M_ours = -M_lit` (for example Nettles, NASA RP-1351); `A` and `C` compare
directly. Unsymmetric layups are fully supported: both resultants carry the
coupling contribution, and there is no path that silently drops `B`.

Per-ply stresses are recovered at each element centre on the lower and upper
surface of every ply as `sigma = Qbar_k (eps0 - z kappa)`, in field axes,
with a material-axis view that carries the ply's own rotation. Per-ply
transverse shear `tau = A_k^T diag(g13, g23) A_k gamma` is piecewise constant
and discontinuous between plies. These are constitutive recoveries; the model
does not claim interlaminar three-dimensional equilibrium.

## Supports, loads and limits

Supports and loads are identical to schema 1.8: `bending` is `clamped` or
`hard_simply_supported`, `inplane_mount` is `minimal`, `edge_fixed` or
`prescribed_only`, per-node `prescribed` values are allowed (a DOF already
fixed by the support pattern is rejected), loads are global-XYZ nodal forces
plus a uniform pressure along `+e3`. Unsymmetric layups whose in-plane
boundary follows the published S-1 pattern ("normal free, tangential
constrained") are expressible with `prescribed_only` plus per-point `u`/`v`
prescriptions.

- **Shear locking is explicit.** The default `q4_full` formulation locks on
  thin plates: at `a/h = 100` the centre deflection is about 1.3% of the
  closed-form value. Use `mitc4_rectangle` (which requires
  `hard_simply_supported` edges) for thin plates. No selective reduced
  integration is used.
- **A single scalar shear factor.** `shear_factor` (default 5/6) multiplies
  the whole 2x2 shear integral; per-direction energy-equivalent factors are
  out of scope and the choice directly affects thick-plate deflections.
- **One coplanar rectangle.** Variable-thickness stacks, wedge layups,
  folded geometry, drilling DOFs and eccentric stiffening are rejected;
  eccentric reinforcement belongs to a later feature. Each ply is
  constant-thickness and the same layup covers the whole field.
- **No environmental loads.** Temperature and moisture inputs have no
  declaration surface and are rejected (`unsupported_load` /
  `unsupported_material`).
- **A laminate belongs to schema 1.9.** Schema 1.8 keeps its homogeneous
  material domain: a `kind: laminate` material under 1.8 is
  `unsupported_material`, and there is no ply entry on `anf.plate.Plate`.
  Symmetric and unsymmetric layups both take the same coupled element, so no
  declaration can lose the coupling matrix.
- **Caps.** 1..64 plies, 360 mesh nodes and 1800 total DOFs; the free-DOF
  residual gate stays at `1e-8` and the result stays `solved_unverified`.

## The material layer as a library

`anf.laminates` also exposes the layer itself for direct use:

```python
from anf.laminates import Laminate, Ply, laminate_abd
from anf.materials import PlaneStressMaterial

material = PlaneStressMaterial(140e9, 9e9, 0.3, 4.6e9)
layup = Laminate([Ply(material, angle, 0.000125) for angle in (0.0, 90.0)])
A, C, D, A_s = laminate_abd(layup)   # no shear factor involved
```

`Laminate.abd()` and `Laminate.abd_cubic()` implement the mid-plane and the
interface-cube summation forms of the same matrices; their agreement is a
frozen test anchor. Reversing the ply order negates `C` exactly and a
mirror-symmetric stack zeroes `C` exactly.
