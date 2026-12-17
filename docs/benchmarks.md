# External benchmark comparisons

Use the benchmark layer to compare a solved modal spectrum or a continuation
trace against a registered external benchmark case. The layer is a Python
interface over `anf.benchmarks`; the CLI and MCP do not expose it. It extends
the [verification contract](verification.md) without touching the schema 1.0
and 1.1 reports.

```python
from anf.benchmarks import BENCHMARK_REGISTRY, BenchmarkReport, compare_path_observation

case = BENCHMARK_REGISTRY["nafems.nnb-r1.nl7.turn1-d.v1"]
report = compare_path_observation(result, case)
print(report.verification_status, report.candidates)
assert BenchmarkReport.from_json(report.to_json()) == report
```

## Cases and the catalogue

A `BenchmarkCase` is a frozen record binding one published benchmark
observation: publication, revision, test id, variant, source location, the
reconstruction and its fidelity statement, observables with units, physical
locations and sign conventions, and a selection rule declared **before**
solving. The case key is independent of any model hash. Diagnostic variants
(`@diagnostic-` in the id, such as a stiffness sensitivity reconstruction)
carry their own identity and never claim accuracy.

`BENCHMARK_REGISTRY` is immutable; additions go through code review, exactly
like `REFERENCE_REGISTRY`. `CATALOGUE` lists the published slots by supported
physics and observable, and `require_supported(catalogue_id)` rejects
deterministically:

| Status | Behaviour of `require_supported` |
| --- | --- |
| `supported` | returns the entry |
| `candidate` | `benchmark_not_registered` — designed, not yet registered |
| `unsupported` | `unsupported_benchmark` — outside the released model domains |

The four thermal slots, curved shells, skew plates, perforated solids and
plate vibration are rejected rather than approximated. A simplified
substitute for an unsupported slot needs its own case identity.

## Registered cases

The registry carries the first three cases, registered against references
derived or corroborated from public republications (no proprietary original
in hand; see the [validation record](validation.md) for the source basis):

| Case | Comparison |
| --- | --- |
| `nafems.p18-tnsb-r3.fv2.v1` | The FV2 pin-ended double cross modal spectrum, sixteen frequencies in four theory clusters (multiplicity 1/7/1/7) against the closed form [derived in methods.md](methods.md#the-fv2-double-cross-frequencies), threshold 1% |
| `nafems.nnb-r1.nl7.turn1-d.v1` | The Lee frame (NL7) loaded-node deflection where the descending branch past the first turn crosses load factor 18.552 (reference `uy = -0.4884 m` from `d = 0.407`, threshold 1.2%) |
| `nafems.nnb-r1.nl7.rise2-d.v1` | The same trace where the final ascending branch crosses load factor 31.887 (reference `uy = -0.9408 m` from `d = 0.784`, threshold 0.75%) |

The NL7 cases read the published linear measure `d = -uy/L` registered as
raw `uy = -d*L`, each with its declared rounding budget. The frozen
reconstructions (segment counts, arc-length schedule, elements per arm)
live in the case records and are exercised in the validation record's
battery.

## Path queries

A `PathQuery` is declared before the trace is solved. A crossing names its
value, the load direction, the path segment (`origin` before the first turn,
`after_turn` n after the n-th turn, or `whole`) and either an occurrence
index or `None` to demand a unique match. A peak names its turn. Selection by
proximity to a hoped-for answer does not exist.

```python
from anf.benchmarks import LoadFactor, NodeDisplacement, PathQuery, QueryKind

query = PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
                  direction=QueryDirection.INCREASING, segment="whole", occurrence=None)
```

`extract_path_events(result, query, observe=None)` walks the committed steps
with the undeformed origin as step zero, brackets every matching event and
returns its interpolation fraction, the interpolated load factor and, when
`observe` names a node component, the interpolated displacement. Exact
boundary samples count once; an unresolved plateau collapses to one candidate
with a warning; peaks report the sampled extremum with its bracketing steps.

## Reading schema 1.2

`compare_spectrum` and `compare_path_observation` return a
`BenchmarkReport`. Solve completion stays separate from the verdict, as in
the earlier schemas: an unsolved trace is `not_run`; a diagnostic case, an
unregistered or budget-less reference, an ambiguous rule or an unreachable
event leaves the solve `solved_unverified` with the reason and every
candidate on the report; only a unique match against an eligible reference
claims accuracy, and any failed comparison makes it `verification_failed`.

| Field | Values and meaning |
| --- | --- |
| `verification_status` | `verification_passed`, `verification_failed`, `solved_unverified` or `not_run` — the schema 1.0/1.1 vocabulary, unchanged |
| `query_outcome` (warnings) | `no_unique_match` with the candidate list, or `outside_committed_path` when the committed path never reaches the declared event (a converged step-budget stop can do exactly that) |
| `candidates` | Every event matching the declared rule, each with bracketing steps, fraction, interpolated load factor and observed displacement |
| `checks` | Comparison rows; a new `no_unique_match` outcome records ambiguity — neither a failure nor a pass |
| `rule_version` | The frozen comparison rule that produced the report (`cluster-v1`, `path-v1`) |

Repeated-frequency spectra compare through reference-side clusters with
count-preserving monotone assignment: the k-th cluster consumes exactly its
multiplicity of computed frequencies, in ascending order. Cluster membership
gaps or a truncated spectrum block the comparison. Mode shapes stay
unchecked and are reported as such while no reference basis exists.

External-comparison references only support a verdict when the case declares
the target's own rounding budget and its reconstruction fidelity; otherwise
the comparison runs and the verdict is withheld. Published benchmarks
complement — never replace — the [analytical and manufactured
solutions](validation.md) in the validation record; a numerical match cannot
validate a prediction against physical measurements.
