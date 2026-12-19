# Predictive POD surrogates

This layer adds parameter-to-field prediction on top of the [teacher
dataset and projection POD contracts](rom-data.md): `fit_surrogate`
fits a scale-normalized POD basis plus one numpy-only coefficient
regressor, and `predict_field` predicts a deflection field from box
parameters and a pressure. Everything fits on site — weights and bases
are never distributed as files, and no ML framework is pulled in (numpy
only).

## The scale rule, and why it is mandatory

The snapshots are divided by the Kirchhoff bending scale

```text
s = q · lx^4 / (E · t^3)
```

before the SVD. Without it the first mode absorbs the whole amplitude
range (bending scales as t⁻³, nearly five decades over the frozen
thickness axis) and a linear-in-features coefficient regression fails by
three orders of magnitude — the failure and the remedy are archived in
the design probes. After normalization the coefficients are O(1) and
smooth, and the basis needs fewer modes (rank 4 on the frozen demo grid,
versus 5 for the raw basis).

Pressure is never a learned axis: linear statics makes the deflection
exactly proportional to q, so any other pressure goes through the scale
analytically.

## Two regressors, frozen before implementation

| | A — ridge | B — MLP (POD-NN style) |
| --- | --- | --- |
| Regressor | closed-form ridge on a fixed 10-feature dictionary (`1, log t, ν, lx` plus squares and pairwise terms) | `tanh(8)` hidden layer, manual numpy backprop |
| Selection | λ from a fixed grid on the validation fold | learning rate from a fixed grid on the validation fold |
| Randomness | none | seed-0 RNG for weight initialization only; biases start at zero |
| Training | one linear solve | full-batch gradient descent with momentum, fixed 20000 epochs (the cap is always hit and recorded — convergence is not claimed beyond the metrics) |
| Frozen test-fold bound (worst per-point) | ≤ 6e-2 | ≤ 1.5e-2 (measured 5.6e-3; seed band 4.1–7.0e-3) |

The measured ordering (B roughly nine times better than A on the frozen
demo grid) is an observation from this dataset, not a general claim
about either family.

## Selection discipline

The rank is the smallest whose worst validation-fold per-point error —
evaluated in the **physical** field, after multiplying the scale back —
meets the frozen `1e-4` threshold, with the selection SVD computed from
the **training fold only** (the same caliber as `fit_pod`). The final
basis and the final regressor refit on train+validation. The test fold
is touched by no selection step; generalization numbers quote the test
fold only. Failed teacher samples never enter any fit.

## Pressure semantics

| Case | Behaviour |
| --- | --- |
| `q ≠ 0` finite | analytic scaling through `s`; the prediction at `q′` equals `q′/q` times the prediction at `q` exactly |
| `q = 0` | the exact zero field, verdict `reconstructed`, `pressure_handling: "zero"` |
| `q < 0` | allowed; exact sign flip |
| finite `q` whose prediction overflows | deterministic rejection (`non_finite_output`); no JSON payload is produced, so the `allow_nan=False` invariant holds |

## Verdicts, versions and the estimate red line

Predictions share the projection-layer vocabulary — `not_fit` >
`outside_domain` > `reconstructed`, with the `isfinite` check first
because a naive box comparison would wave NaN through — but the payload
family is versioned separately (`rule_version: "pod-prediction-v1"`; the
projection reports are `pod-projection-v1`): `reconstructed` means a
prediction here and a projection truncation there. Every payload carries
`is_estimate: true`; a prediction never impersonates a verified
solution, and the verdicts stay disjoint from the verification four
states.

## The composite error chain

A surrogate number is a teacher-consistency number, nothing more:

```text
prediction vs teacher  ≤  frozen thresholds above
teacher vs continuous solution  ~ 1.5e-3 (16×16 mesh, validation record)
```

No statement in this layer is a physical-accuracy claim. Generalization
bounds quote the frozen dataset's test fold; an arbitrary off-grid
interior point is not covered by them (one measured interior point sits
at 3.6e-2 — inside the ridge bound, outside the MLP test-fold figure;
the docs record it rather than hide it).

## Cost accounting

Every model payload records `generation_s` (summed from the manifest's
per-sample walls), `selection_s`, `train_s` and `inference_s`
(single-sample). Wall-clock figures are interval references and
machine-dependent. Any speed statement must include the training and
data-generation cost.

## Python interface

```python
from anf.rom import GridSpec, PLATE_MITC4_HSS_V1, fit_surrogate, predict_field, generate_dataset

spec = GridSpec(family=PLATE_MITC4_HSS_V1,
                thickness=(0.005, 0.02, 0.05, 0.1, 0.2),
                poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0, 1.1))
dataset = generate_dataset(spec)          # teacher solves, frozen grid
model = fit_surrogate(dataset, regressor="mlp")
prediction = predict_field(model, {"thickness": 0.05, "poisson_ratio": 0.28,
                                   "length_x": 1.0, "pressure": 2500.0})
prediction.verdict                        # 'reconstructed'
prediction.field.shape                    # (289,)
```

`SurrogateModel.to_json()` / `from_json()` round-trip the full payload
(`allow_nan=False`); the demo script `scripts/surrogates/fit_surrogate_demo.py`
prints both regressors' anchors and walls. The design record (ANF-023,
D39) governs; the repository inventory registers every file.
