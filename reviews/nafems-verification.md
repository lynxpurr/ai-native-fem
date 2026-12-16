# Review of NAFEMS benchmarks for ANF

16 December 2026 · [ANF v0.1.0a20](https://github.com/lynxpurr/ai-native-fem/releases/tag/v0.1.0a20) · Design input for review

**Start with FV2 and NL7.** Both fit the released Python interfaces. FV2 tests
whether a comparison preserves a group of repeated frequencies. NL7 tests
whether a comparison identifies the intended equilibrium state. In the NL7
run below, selecting a different crossing changes the verdict even with the
same solver, mesh, tolerance and reference.

These are exploratory computations. They add no registered references,
acceptance thresholds or release claims. The comparison uses the NAFEMS
targets reported in the linked Abaqus benchmark pages. The 1% screen is
illustrative. Check the original edition and corrections before adopting
either case as a release test.

## Decisions for the next design revision

| Priority | Decision to record | Evidence the design should require |
| --- | --- | --- |
| First | What identifies a benchmark observation? | Publication, revision, test ID, variant, source location, units, physical location, sign, observable and selection rule. Keep the reference version separate from the model hash. |
| First | When can a comparison produce a verdict? | A supported model, a usable solution, a unique match under a rule chosen before solving, and an independent reference with a justified error budget. Report all unmatched or ambiguous candidates. |
| First | How should modal and path results be evaluated? | A cluster rule for FV2 and a branch or turning-point rule for NL7. Specify interpolation, missing data and numerical failure behavior. |
| Next | How will a client reproduce a decision? | Solver and dependency versions, normalized input hash, numerical settings, raw observations, comparison rule and version, errors, tolerances, stop reason and warnings. |

Keep the first evaluation at the Python level. [Modal analysis](../docs/modal.md)
and [continuation](../docs/nonlinear-beam.md) have different result types.
The [existing reports](../docs/verification.md) separate solve completion
from independent verification. Preserve that distinction and document the
mapping before extending any report schema, CLI, MCP or saved artifact.

A useful first design review should be able to walk through four outcomes
without inspecting a plot. Show the evidence returned for a complete FV2
spectrum, a missing mode, an ambiguous NL7 request and an explicitly
selected crossing. For each, say whether an accuracy check can run, which
observations survive, and what the caller should do next.

## Comparing frequency groups in FV2

The first and ninth frequencies approach their targets even as modes
10–16 split into two groups.

**Reconstruction.** Use the [FV2 frequency tables](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-fv2.htm)
and [B23 model description](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nfv2x23x.inp)
for the pin-ended double cross. Build eight 5 m radial arms at exact
45-degree intervals with a common center node and rotation. This idealizes
the rounded diagonal coordinates in the example. Restrain both translations
at every outer end and leave the rotations free. Use a square section of side
0.125 m, Young's modulus 200 GPa and density 8,000 kg/m³.

Call `anf.dynamics.solve_modes` with schema 1.4, `frame2d` members and
16 requested modes. Reject a truncated spectrum or unexpected rigid modes.
For this screening calculation, sort the frequencies in Hz and take the
largest absolute relative difference from the corresponding 16 target values.

| Elements per arm | Mode 1 (Hz) | Mode 9 (Hz) | Largest difference across modes 1–16 |
| ---: | ---: | ---: | ---: |
| 4 | 11.33919 | 45.52396 | 0.6234% |
| 8 | 11.33643 | 45.35676 | 0.5088% |
| 16 | 11.33626 | 45.34573 | 0.5470% |
| 24 | 11.33625 | 45.34513 | 0.5491% |

At 24 elements per arm, modes 10–16 split into two at about 57.075 Hz and
five at about 57.390 Hz. The published target assigns 57.390 Hz to all
seven. These runs compared frequencies only. Mode shapes remain unchecked.

**Sensitivity check.** At 16 elements per arm, multiplying E by ten and
dividing I by ten increased axial stiffness at fixed bending stiffness and
mass per length. The largest difference fell to 0.0502%. Check the axial
assumptions behind the reference. The changed model falls outside the
original comparison. At 24 elements per arm, both the tenfold and hundredfold
variants failed the eigenpair residual check in this environment. Retain
these as diagnostic observations and keep the residual limit fixed.

**Proposed tests.** Define clusters from the reference before evaluating a
run. Report multiplicity, spread and frequency errors. If a reference basis
is available, map both bases to common physical degrees of freedom and
compare the subspaces in a documented mass metric. Sign flips, permutations
and orthogonal rotations within a repeated eigenspace should preserve the
result. Removing one member of the cluster should block a complete match.
See the [modal tests](../tests/test_modal.py).

## Identifying the branch in NL7

**Reconstruction.** Follow the [NL7 reference points](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-nl7.htm)
and [Lee frame geometry](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nnl7x22x.inp).
The frame runs from (0, 0) to (0, L) to (L, L), with L = 1.2 m. Pin both
ends. Apply a downward force at (0.2L, L). Use E = 71.74 GPa, area
0.03 × 0.02 m² and second moment `0.03 × 0.02³ / 12` m⁴. Choose the
reference force `EI/L²` so that the load factor is `λ = PL²/EI`. Report
downward displacement as `d = −u_y/L` at the loaded node.

Call `anf.nonlinear.follow_equilibrium_path` with schema 1.14 and explicit
`frame2d` segments. Split the column, short horizontal span and remaining
span into 8, 2 and 6 segments respectively, then double each count. Set
`target_load_factor` to 32, `max_steps` to 2,500 and `min_arc_length` to
one sixty-fourth of the initial arc length. Leave other controls at their
defaults. Preserve committed step order and include the undeformed origin
as step zero. Interpolate linearly within each pair bracketing a target.

| Segments | Initial arc length | Committed steps | First crossing at λ = 18.552, d | Crossing at λ = 31.887, d |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.8 | 121 | 0.407910 | 0.780796 |
| 16 | 0.4 | 213 | 0.401617 | 0.780803 |
| 32 | 0.8 | 292 | 0.401792 | 0.780822 |
| 32 | 0.4 | 584 | 0.401267 | 0.780822 |
| 32 | 0.2 | 1,168 | 0.401167 | 0.780823 |

All five traces stopped on the load factor. In the last trace the first
sampled load maximum was near (λ, d) = (18.55675, 0.40579). Very close to
that turn, a small change in load can move the interpolated displacement
substantially. Against the tabulated d = 0.407 at λ = 18.552, the same trace
gives three candidates.

| Committed steps | Load direction | Interpolated d | Signed relative difference |
| --- | --- | ---: | ---: |
| 313–314 | Increasing | 0.401167 | −1.43% |
| 321–322 | Decreasing | 0.410962 | +0.97% |
| 1095–1096 | Increasing | 0.771271 | +89.50% |

An illustrative 1% screen would accept only the second candidate. Choosing
it because it is closest to the answer would bias the test. Even requiring
increasing load leaves two candidates. The other target at λ = 31.887 has
one crossing, with d = 0.780823 versus 0.784, a difference of −0.405%.

**Proposed tests.** Distinguish a peak query from a crossing query. Confirm
which quantity the source intends before assigning a verdict. For a peak,
compare load and displacement together and bound step sensitivity. For a
crossing, specify the path segment between turns, direction and occurrence.
Return the bracketing steps and interpolation fraction. Test an exact sample
on a boundary, an unresolved plateau, multiple matches, a target outside
the committed path and a step budget exhausted before the requested event.
A `converged` trace can still stop at `step_budget`. Use the
[continuation tests](../tests/test_continuation.py) as the starting point.

## Scope and follow-up

The [P18 catalogue](https://www.nafems.org/publications/resource_center/p18/)
lists 11 linear elastic, 4 thermal and 12 free vibration entries (27 total).
FV2 belongs to P18 (TNSB, revision 3). The Lee frame is NL7 in NNB,
revision 1. Include these publication identifiers in case keys.
The [publication guide](https://www.nafems.org/publications/pubguide/benchmarks/)
explains overlapping collections. Track coverage by supported physics and
observable, and distinguish an original case from a diagnostic variant.

| Candidate | Design question |
| --- | --- |
| [NNB NL5](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-nl5.htm) | Reuse the [half-turn check](../tests/test_nonlinear_beam.py) and assess the full-turn case separately. Specify unwrapped rotation, an absolute tolerance for a zero displacement, and rollback or warning handling. |
| [R0003 layered square plate](https://www.nafems.org/publications/glossaryofbenchmarks/elasticstressanalysis/composites/) | Confirm the layup, in-plane restraints, transverse supports and stress sampling against the [laminate interface](../docs/laminates.md) before claiming equivalence. |
| [NNB NL1](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-nl1.htm) | Separate [material-point verification](../tests/test_j2.py) from replay of the full nonproportional strain history. Schema 1.13 scales loads and prescribed displacements together. The complete path needs more than a single ramp. |
| LE2, LE3, LE6, LE10 and FV12 | Exercise unsupported requests first. Curved shells, a skew plate, a perforated solid and plate vibration exceed the corresponding [released model domains](../docs/release-policy.md). A simplified substitute needs its own identity. |

For an automated client, test model construction, result selection and the
decision to abstain separately. Retain held-out changes of node IDs,
coordinate frames and load signs with known physical transformations.
Published benchmarks complement the [existing analytical and manufactured
solutions](../docs/validation.md). A numerical match alone cannot validate
a prediction against physical measurements.

## Reproduction record

The computations used the installed v0.1.0a20 wheel on Linux x86-64 with
Python 3.12.3, NumPy 2.5.1, SciPy 1.18.0 and one thread each for OpenBLAS
and OpenMP.
The wheel SHA-256 was
`39b86a03bb414cf0d4ebcc5965f1d4cf7c2e1698fd3dc861e8350887ebc40c50`.
The rounded outputs above describe this run. Freeze independent reference
data, applicability conditions and tolerances before adding regression
tests. Keep the published comparison, sensitivity variants and numerical
failures distinguishable in any future report.
