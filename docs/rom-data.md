# Teacher datasets and projection POD

Use the `anf.rom` layer to generate a teacher dataset from the released
plate solver, freeze its contract in a manifest, fit a POD basis with a
validation-fold rank rule, and evaluate an FEM deflection field as a
projection against that basis. Parameter-to-field prediction lives in
the same package now — see [Predictive POD surrogates](rom-surrogate.md)
(`fit_surrogate` / `predict_field`, ANF-023). The layer is a Python
interface; the CLI and MCP do not expose it.

```python
from anf.rom import (PLATE_MITC4_HSS_V1, GridSpec, evaluate_rom, fit_pod,
                     generate_dataset)
from anf.plate import solve_plate
from anf import Plate

spec = GridSpec(family=PLATE_MITC4_HSS_V1,
                thickness=(0.005, 0.02, 0.05, 0.1, 0.2),
                poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0, 1.1))
dataset = generate_dataset(spec)
basis = fit_pod(dataset)

result = solve_plate(Plate(1.0, 1.0, 0.016, 70e9, 0.3, nx=16, ny=16,
                           support="hard_simply_supported",
                           formulation="mitc4_rectangle"), pressure=1000.0)
report = evaluate_rom(basis, dataset.manifest, pressure=1000.0,
                      parameters={"thickness": 0.016, "poisson_ratio": 0.3,
                                  "length_x": 1.0}, result=result)
print(report.verdict, report.pointwise_error, report.energy_error)
```

## The teacher and the manifest

The first approved family is `plate_mitc4_hss.v1`: the released schema 1.0
plate solver with `mitc4_rectangle` elements and hard simply supported
edges — the configuration whose continuous Reissner–Mindlin series
evidence lives in the [validation record](validation.md). Every other
family is rejected deterministically by `GridSpec` with
`unsupported_model_family`. The teacher is the solver itself: each sample
records the public `input_parameters` fingerprint, the solve status and
relative residual, and a float64 little-endian sha256 of the deflection
field. Samples the teacher cannot construct or solve stay in the manifest
with their failure code and never enter a basis.

The `DatasetManifest` is the dataset contract: a content-derived
`dataset_id`, a `dataset_digest` over the **stable fields only** (wall
clocks are recorded but excluded), an environment block
(python/numpy/scipy/anf versions), the frozen parameter box, the mesh and
units, and a machine-readable split rule. Regenerating the same grid on
the same platform and environment reproduces the digest exactly;
cross-platform comparisons go through the digest, never byte equality.

## Folds and the rank rule

Folds are deterministic and parameter-stratified: samples are sorted by
(thickness, poisson ratio, length x) and assigned round-robin from a
frozen pattern — no randomness anywhere, and the folds rederive from the
rule recorded in the manifest sample by sample. `fit_pod` fits on the
training fold, walks candidate ranks, and selects the **smallest rank
whose worst validation-fold per-point projection error meets the frozen
1e-4 threshold**, then refits on train+validation. Energy fractions are
recorded in parallel and are never the criterion: on the design probe
one mode already holds 99.999% of the energy while held-out error stays
in the tens of percent. If no rank qualifies, the fit fails rather than
loosening the threshold. Generalization claims quote the test fold only.

## Projection evaluation — not prediction

`evaluate_rom` **projects an FEM deflection field onto the basis**; the
snapshot is in the signature. It is not a prediction operator;
parameter-to-field prediction is a separate payload family
(`pod-prediction-v1`, [rom-surrogate](rom-surrogate.md)). The report
carries:

| Field | Meaning |
| --- | --- |
| `verdict` | `not_fit` (no manifest, dataset mismatch) > `outside_domain` (non-finite or outside the frozen box) > `reconstructed` |
| `frobenius_error`, `pointwise_error` | Relative projection errors of the field; `field_metric` flips to `not_applicable` for a zero true field, with the absolute residual `max|w_rom|` recorded instead |
| `energy_metric`, `energy_error` | `|0.5·q·∫w_rom − U_fem|` over `\|U_fem\|`; below the frozen floor the metric switches to `scaled_absolute`, and a zero load is `not_applicable` |
| `reasons` | Why a verdict was declined, decidable from the payload alone |

Box checks run `isfinite` first — a naive comparison admits NaN. The
verdict vocabulary is its own and never the verification four states: a
projection report never claims `verification_passed` or
`solved_unverified`, and a ROM output never impersonates a verified
solution.

## What the numbers mean (composite error)

The 1e-4 threshold is a **consistency** threshold against the teacher,
not an accuracy claim against physics: the teacher itself carries about
1.5e-3 relative error against the continuous series at the 16x16 mesh
(see the [validation record](validation.md)), and the MITC4 solve reports
`solved_unverified`. A projection error at the threshold therefore means
"agrees with the teacher's discretization", which is the only claim this
layer makes. The threshold is an empirical pointwise value on the
sampled and audited points, not a uniform error bound.

## Out of scope

Deep-learning frameworks (the surrogate regressors are numpy-only, ANF-023 design D39), GPUs, distributing fitted bases or weights as binary
artifacts, and loading pre-existing weight files are all out of scope;
`scripts/data_generation/generate_plate_dataset.py` regenerates the demo
dataset on the fly and writes only the manifest JSON, and
`scripts/surrogates/fit_surrogate_demo.py` fits both regressors on site
without writing anything. The design records (ANF-022 D37, ANF-023 D39)
govern; the repository inventory registers every file.
