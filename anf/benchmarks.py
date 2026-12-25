"""Registered external benchmark cases and their comparison contracts."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import json
import re
from types import MappingProxyType

import numpy as np

from ._linear import finite
from .model import ModelValidationError
from .verification import (
    REFERENCE_REGISTRY, ReferenceKind, _json, _reject_constant, _unique_keys,
)

_CATALOGUE_PATH = "/benchmarks/catalogue"
_CASE_BASE_ID = re.compile(r"[a-z0-9][a-z0-9.\-]*\.v[0-9]+")
_DIAGNOSTIC_MARKER = "@diagnostic-"
_RULE_VERSION = re.compile(r"[a-z0-9][a-z0-9.\-]*\-v[0-9]+")


class CaseStatus(StrEnum):
    """Lifecycle of a catalogue entry, read from the published benchmark."""

    SUPPORTED = "supported"
    CANDIDATE = "candidate"
    UNSUPPORTED = "unsupported"


class QueryKind(StrEnum):
    """What a path query looks for along a committed continuation trace."""

    CROSSING = "crossing"
    PEAK = "peak"


class QueryDirection(StrEnum):
    """Load-factor direction that qualifies a crossing candidate."""

    INCREASING = "increasing"
    DECREASING = "decreasing"
    ANY = "any"


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    """One published benchmark slot and whether ANF supports it at all."""

    catalogue_id: str
    publication: str
    revision: str
    test_id: str
    physics: str
    status: CaseStatus
    note: str

    def __post_init__(self):
        object.__setattr__(self, "status", CaseStatus(self.status))
        for name in ("catalogue_id", "publication", "revision", "test_id", "physics", "note"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.\-]*", self.catalogue_id):
            raise ValueError("catalogue_id must be lowercase dotted identifiers")


_P18 = "NAFEMS P18 'The Standard NAFEMS Benchmarks' (TNSB)"
_NNB = "NAFEMS NNB Rev. 1 'NAFEMS Non-Linear Benchmarks' (October 1989)"
# Named entries only. P18 lists 11 linear-elastic, 4 thermal and 12
# free-vibration slots (27 total, reviews/nafems-verification.md); the four
# thermal slots stay under one collective entry until the original edition is
# consulted for a specific case, and unnamed slots are not invented here.
_CATALOGUE_ENTRIES = (
    CatalogueEntry("nafems.p18-tnsb-r3.fv2", _P18, "3", "FV2",
                   "planar frame free vibration with repeated frequencies",
                   CaseStatus.SUPPORTED,
                   "registered as nafems.p18-tnsb-r3.fv2.v1 against the analytic "
                   "theory column (D35-2); the committee FE target columns stay "
                   "unregistered (single open source)"),
    CatalogueEntry("nafems.p18-tnsb-r3.fv12", _P18, "3", "FV12",
                   "plate vibration", CaseStatus.UNSUPPORTED,
                   "plate vibration stays outside the released modal domain: the "
                   "zig-zag family (schema 1.16) covers cross-ply laminated strip "
                   "calibres, not this benchmark plate"),
    CatalogueEntry("nafems.p18-tnsb-r3.le2", _P18, "3", "LE2",
                   "curved shell", CaseStatus.UNSUPPORTED,
                   "curved shells exceed the released model domains; a simplified "
                   "substitute would need its own case identity"),
    CatalogueEntry("nafems.p18-tnsb-r3.le3", _P18, "3", "LE3",
                   "skew plate", CaseStatus.UNSUPPORTED,
                   "skew plates exceed the released axis-aligned plate domains"),
    CatalogueEntry("nafems.p18-tnsb-r3.le6", _P18, "3", "LE6",
                   "perforated solid", CaseStatus.UNSUPPORTED,
                   "perforated geometry exceeds the structured solid-block domain"),
    CatalogueEntry("nafems.p18-tnsb-r3.le10", _P18, "3", "LE10",
                   "perforated solid", CaseStatus.UNSUPPORTED,
                   "perforated geometry exceeds the structured solid-block domain"),
    CatalogueEntry("nafems.p18-tnsb-r3.thermal", _P18, "3", "T-series",
                   "thermal", CaseStatus.UNSUPPORTED,
                   "the four thermal slots have no thermal solver in ANF"),
    CatalogueEntry("nafems.nnb-r1.nl7", _NNB, "1", "NL7",
                   "geometrically nonlinear planar frame (Lee frame)",
                   CaseStatus.SUPPORTED,
                   "registered as nafems.nnb-r1.nl7.turn1-d.v1 and "
                   "nafems.nnb-r1.nl7.rise2-d.v1 against the republished "
                   "reference points (D35-3)"),
    CatalogueEntry("nafems.nnb-r1.nl5", _NNB, "1", "NL5",
                   "geometrically nonlinear rotation case", CaseStatus.CANDIDATE,
                   "the half-turn check reuses tests/test_nonlinear_beam.py; the "
                   "full-turn case needs unwrapped rotation, an absolute zero "
                   "tolerance and rollback handling assessed separately"),
    CatalogueEntry("nafems.nnb-r1.nl1", _NNB, "1", "NL1",
                   "nonproportional elastoplastic path", CaseStatus.CANDIDATE,
                   "material-point verification (tests/test_j2.py) stays separate from "
                   "a full path replay; schema 1.13 ramps loads and prescribed "
                   "displacements together, so the complete path needs more than one "
                   "ramp"),
    CatalogueEntry("nafems.glossary.r0003",
                   "NAFEMS benchmark glossary (elastic stress analysis)",
                   "R0003", "R0003", "layered square plate", CaseStatus.CANDIDATE,
                   "layup, in-plane restraints, transverse supports and stress sampling "
                   "must be confirmed against the laminate interface before claiming "
                   "equivalence"),
)
CATALOGUE = MappingProxyType({entry.catalogue_id: entry for entry in _CATALOGUE_ENTRIES})


def require_supported(catalogue_id):
    """Return the catalogue entry when a registered case may run, else reject.

    Unsupported physics fails deterministically here instead of degrading into
    a best-effort solve; candidate slots are designed but not yet registered.
    """
    entry = CATALOGUE.get(catalogue_id)
    if entry is None:
        raise ModelValidationError(_CATALOGUE_PATH, "unknown_benchmark",
                                   f"no catalogue entry for {catalogue_id!r}")
    if entry.status is CaseStatus.UNSUPPORTED:
        raise ModelValidationError(_CATALOGUE_PATH, "unsupported_benchmark",
                                   f"{catalogue_id} is outside the supported model "
                                   f"domains: {entry.note}")
    if entry.status is CaseStatus.CANDIDATE:
        raise ModelValidationError(_CATALOGUE_PATH, "benchmark_not_registered",
                                   f"{catalogue_id} is designed but no case is "
                                   f"registered: {entry.note}")
    return entry


@dataclass(frozen=True, slots=True)
class BenchmarkObservable:
    """Where a benchmark observation lives and how its sign is read."""

    name: str
    unit: str
    physical_location: str
    sign_convention: str
    node: str | None = None
    component: str | None = None

    def __post_init__(self):
        for name in ("name", "unit", "physical_location", "sign_convention"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if (self.node is None) != (self.component is None):
            raise ValueError("node and component come together")
        if self.component is not None and self.component not in ("ux", "uy", "rz"):
            raise ValueError("component must be ux, uy or rz")


_ANALYSES = ("modal", "continuation")


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """A registered benchmark observation and its pre-declared selection rule.

    The case key (publication, revision, test id, variant) identifies the
    observation independently of any model hash, and ``diagnostic`` variants
    (sensitivity reconstructions and the like) carry their own case identity
    without verdict eligibility. Comparisons follow the frozen
    ``selection_rule``; nothing may be chosen after seeing the solution.
    """

    case_id: str
    catalogue_id: str
    analysis: str
    publication: str
    revision: str
    test_id: str
    variant: str
    source_location: str
    reconstruction: str
    selection_rule: str
    observables: tuple
    reference_ids: tuple
    target_rounding: tuple = ()
    reference_values: tuple = ()
    comparison_thresholds: tuple = ()
    reference_spectrum: tuple = ()
    path_query: "PathQuery | None" = None
    diagnostic: bool = False

    def __post_init__(self):
        for name in ("case_id", "publication", "revision", "test_id", "variant",
                     "source_location", "reconstruction", "selection_rule"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.analysis not in _ANALYSES:
            raise ValueError(f"analysis must be one of {_ANALYSES}")
        if self.case_id.count(_DIAGNOSTIC_MARKER) > 1:
            raise ValueError("case_id carries at most one diagnostic marker")
        base_id = (self.case_id.replace(_DIAGNOSTIC_MARKER, ".")
                   if _DIAGNOSTIC_MARKER in self.case_id else self.case_id)
        if not _CASE_BASE_ID.fullmatch(base_id):
            raise ValueError("case_id must be lowercase dotted identifiers ending "
                             "in .v<digits>")
        if (_DIAGNOSTIC_MARKER in self.case_id) != self.diagnostic:
            raise ValueError("diagnostic cases carry an '@diagnostic-' marker and "
                             "verdict-eligible cases do not")
        if self.catalogue_id not in CATALOGUE:
            raise ValueError("catalogue_id must name a catalogue entry")
        if not isinstance(self.observables, tuple) or not self.observables:
            raise ValueError("observables must be a nonempty tuple")
        if not all(isinstance(item, BenchmarkObservable) for item in self.observables):
            raise ValueError("observables must be BenchmarkObservable values")
        if len({item.name for item in self.observables}) != len(self.observables):
            raise ValueError("case observables must be unique")
        if not isinstance(self.reference_ids, tuple) or not self.reference_ids:
            raise ValueError("reference_ids must be a nonempty tuple of registry IDs")
        if not all(isinstance(item, str) and item.strip() for item in self.reference_ids):
            raise ValueError("reference_ids must be nonempty strings")
        if not isinstance(self.target_rounding, tuple):
            raise ValueError("target_rounding must be a tuple of (observable, bound) pairs")
        names = []
        for pair in self.target_rounding:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not isinstance(pair[0], str) or not pair[0].strip()):
                raise ValueError("each rounding entry needs an observable name")
            bound = finite(pair[1], "rounding bound")
            if bound <= 0:
                raise ValueError("rounding bounds must be positive")
            names.append(pair[0])
        if len(set(names)) != len(names):
            raise ValueError("rounding observables must be unique")
        names = []
        for pair in self.reference_values:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not isinstance(pair[0], str) or not pair[0].strip()):
                raise ValueError("each reference value needs an observable name")
            finite(pair[1], "reference value")
            names.append(pair[0])
        if len(set(names)) != len(names):
            raise ValueError("reference values must be unique per observable")
        threshold_names = []
        for pair in self.comparison_thresholds:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not isinstance(pair[0], str) or not pair[0].strip()):
                raise ValueError("each threshold needs an observable name")
            bound = finite(pair[1], "threshold")
            if bound <= 0:
                raise ValueError("thresholds must be positive")
            threshold_names.append(pair[0])
        if len(set(threshold_names)) != len(threshold_names):
            raise ValueError("thresholds must be unique per observable")
        if self.analysis == "modal":
            if not self.reference_spectrum:
                raise ValueError("modal cases freeze their reference-side clusters")
            previous = 0.0
            for cluster in self.reference_spectrum:
                if not isinstance(cluster, tuple) or not cluster:
                    raise ValueError("each reference cluster is a nonempty tuple")
                for frequency in cluster:
                    if finite(frequency, "cluster frequency") <= 0:
                        raise ValueError("cluster frequencies are positive")
                if len(set(cluster)) != 1:
                    raise ValueError("a reference cluster repeats one published value")
                if cluster[0] <= previous:
                    raise ValueError("reference clusters ascend across the spectrum")
                previous = cluster[0]
        elif self.reference_spectrum:
            raise ValueError("only modal cases carry a reference spectrum")
        if self.analysis == "continuation":
            if not isinstance(self.path_query, PathQuery):
                raise ValueError("continuation cases freeze their path query")
        elif self.path_query is not None:
            raise ValueError("only continuation cases carry a path query")
        if type(self.diagnostic) is not bool:
            raise ValueError("diagnostic must be a boolean")




def validate_case_references(case, references=REFERENCE_REGISTRY):
    """Check that a case binds complete, eligible reference records.

    An external-comparison reference additionally needs the target's own
    rounding budget on the case. The check is advisory at report time: an
    ineligible case still compares and still reports its candidates, it just
    cannot claim a verdict (D33-3).
    """
    if not isinstance(case, BenchmarkCase):
        raise TypeError("case must be a BenchmarkCase")
    covered = {item.name: item.unit for item in case.observables}
    for reference_id in case.reference_ids:
        record = references.get(reference_id)
        if record is None:
            raise ValueError(f"reference {reference_id!r} is not registered")
        for observable, unit in record.observable_units:
            if covered.get(observable) != unit:
                raise ValueError(f"observable {observable!r} with unit {unit!r} is not "
                                 f"declared on the case")
        if record.kind is ReferenceKind.EXTERNAL_COMPARISON:
            rounding = dict(case.target_rounding)
            for observable, _ in record.observable_units:
                if observable not in rounding:
                    raise ValueError(
                        f"external-comparison reference {reference_id!r} needs a target "
                        f"rounding budget for {observable!r} before any verdict")
    return case


def _references_eligible(case, references=REFERENCE_REGISTRY):
    try:
        validate_case_references(case, references)
    except ValueError:
        return False
    return True




def validate_catalogue_consistency(cases=None, catalogue=CATALOGUE):
    """Every registered case must sit on a catalogue slot marked supported."""
    if cases is None:
        cases = BENCHMARK_REGISTRY
    for case in cases.values():
        entry = catalogue[case.catalogue_id]
        if entry.status is not CaseStatus.SUPPORTED:
            raise ValueError(f"case {case.case_id} sits on {entry.catalogue_id} which is "
                             f"{entry.status.value}, not supported")
    return True


@dataclass(frozen=True, slots=True)
class LoadFactor:
    """The path query quantity is the load factor itself."""


@dataclass(frozen=True, slots=True)
class NodeDisplacement:
    """The path query quantity is one nodal displacement component."""

    node: str
    component: str

    def __post_init__(self):
        for name in ("node", "component"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.component not in ("ux", "uy", "rz"):
            raise ValueError("component must be ux, uy or rz")


@dataclass(frozen=True, slots=True)
class PathQuery:
    """A path event request declared before the trace is solved (D33-5).

    A crossing names the value, load direction, path segment and occurrence it
    means; a peak names which turn. ``occurrence`` selects the k-th candidate
    on the segment, or with ``None`` demands that the rule match exactly once
    — several matches then decline the verdict instead of guessing.
    Selection by proximity to a hoped-for answer is unavailable by
    construction.
    """

    kind: QueryKind
    quantity: object
    target: float | None = None
    direction: QueryDirection = QueryDirection.ANY
    occurrence: int | None = None
    segment: str = "origin"
    after_turn: int | None = None
    turn: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", QueryKind(self.kind))
        object.__setattr__(self, "direction", QueryDirection(self.direction))
        if not isinstance(self.quantity, (LoadFactor, NodeDisplacement)):
            raise ValueError("quantity must be a LoadFactor or NodeDisplacement")
        if self.segment not in ("origin", "after_turn", "whole"):
            raise ValueError("segment must be 'origin', 'after_turn' or 'whole'")
        if self.segment == "after_turn":
            if type(self.after_turn) is not int or self.after_turn < 1:
                raise ValueError("after_turn must be a positive integer when the segment "
                                 "is after_turn")
        elif self.after_turn is not None:
            raise ValueError("after_turn is only valid with the after_turn segment")
        if self.occurrence is not None and (type(self.occurrence) is not int
                                            or self.occurrence < 1):
            raise ValueError("occurrence must be a positive integer or None")
        if self.kind is QueryKind.CROSSING:
            if self.turn is not None:
                raise ValueError("a crossing does not name a turn")
            if self.target is None:
                raise ValueError("a crossing requires its target value")
            finite(self.target, "target")
        else:
            if self.target is not None:
                raise ValueError("a peak has no target value")
            if type(self.turn) is not int or self.turn < 1:
                raise ValueError("a peak must name a positive turn index")


@dataclass(frozen=True, slots=True)
class PathCandidate:
    """One event found on the committed trace, with its bracketing evidence."""

    bracket_low: int
    bracket_high: int
    fraction: float
    value: float
    load_factor: float
    direction: QueryDirection
    displacement: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "direction", QueryDirection(self.direction))
        for name in ("bracket_low", "bracket_high"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative committed step index")
        if self.bracket_high <= self.bracket_low:
            raise ValueError("bracket_high must exceed bracket_low")
        if not 0.0 <= finite(self.fraction, "fraction") <= 1.0:
            raise ValueError("fraction must lie in [0, 1]")
        finite(self.value, "value")
        finite(self.load_factor, "load_factor")


_FV2_THEORY_VALUES = (11.336246, 17.709380, 45.344984, 57.389734)
_NL7_LOAD = 996.388888888889  # EI/L^2 with EI = 71.74e9 * 0.03*0.02^3/12, L = 1.2

# Registered cases are added here by code review only; runtime metadata never
# gains eligibility (the ANF-001 V3 discipline). Values freeze the design-probe
# measurements of 2026-12-17 (D35); see docs/validation.md for the budget notes.
_FV2_CASE = BenchmarkCase(
    case_id="nafems.p18-tnsb-r3.fv2.v1",
    catalogue_id="nafems.p18-tnsb-r3.fv2", analysis="modal",
    publication="NAFEMS P18 'The Standard NAFEMS Benchmarks' (TNSB), Rev. 3, "
                "October 1990", revision="3", test_id="FV2",
    variant="straight-arm double cross, sixteen frame2d segments per arm",
    source_location="theory column as republished by the Abaqus benchmark guide "
                    "(FV2), DIANA 10.2 verification manual table 3.35, FERS and "
                    "OpenSees Digital; closed form in docs/methods.md",
    reconstruction="schema 1.4: centre (5,5) with eight 5 m arms at exact "
                   "45-degree diameters (outer ends (0,5), (1.4645,1.4645), (5,0), "
                   "(8.533,1.4645), (10,5), (8.533,8.533), (5,10), (1.4645,8.533)), "
                   "one shared centre node with rotation, RECT 0.125 m square "
                   "(E=200 GPa, nu=0.3, rho=8000), outer ends pinned with free "
                   "rotations, 16 elements per arm (129 nodes, 387 DOF), 16 modes",
    selection_rule="count-preserving monotone assignment over the frozen theory "
                   "clusters (1, 7, 1, 7); no shape check (no reference basis)",
    observables=(BenchmarkObservable("frequency", "Hz", "modes 1-16", "ascending"),),
    reference_ids=("nafems.p18-tnsb-r3.fv2.theory.v1",),
    comparison_thresholds=(("frequency", 0.01),),
    reference_spectrum=((round(_FV2_THEORY_VALUES[0], 6),),
                       (round(_FV2_THEORY_VALUES[1], 6),) * 7,
                       (round(_FV2_THEORY_VALUES[2], 6),),
                       (round(_FV2_THEORY_VALUES[3], 6),) * 7),
)
def _nl7_case(case_id, variant, query, reference, threshold, rounding):
    return BenchmarkCase(
        case_id=case_id, catalogue_id="nafems.nnb-r1.nl7",
        analysis="continuation",
        publication="NAFEMS NNB Rev. 1 'NAFEMS Non-Linear Benchmarks', "
                    "October 1989", revision="1", test_id="NL7",
        variant=variant,
        source_location="reference points as republished by the Abaqus benchmark "
                        "guide 4.6.7; deck nnl7x22x.inp corroborates P_ref=EI/L^2 "
                        "and the 31.887 RIKS stop; original problem Lee, Manuel "
                        "and Rossow, ASCE JEM 94(EM2), 1968",
        reconstruction="schema 1.14: nodes along (0,0)-(0,1.2), (0,1.2)-(0.24,1.2), "
                       "(0.24,1.2)-(1.2,1.2) split 8/2/6 (17 nodes, 16 frame2d "
                       "segments, RECT 0.03x0.02, E=71.74 GPa), ends pinned, "
                       "fy=-996.388889 N at the 0.24 m node; arc_length 0.4 with "
                       "min 0.00625, max 0.4, target_load_factor 32.0, "
                       "max_steps 2500 (213 committed steps in the design probe)",
        selection_rule="crossing of the declared load factor on the declared "
                       "branch, pinned before the trace (D33-5); uy read at the "
                       "loaded node and compared as -d*L",
        observables=(BenchmarkObservable(
            "uy_load_node", "m", "loaded node uy", "upward positive",
            node="s2", component="uy"),),
        reference_ids=("nafems.nnb-r1.nl7.uy.v1",),
        reference_values=(("uy_load_node", reference),),
        comparison_thresholds=(("uy_load_node", threshold),),
        target_rounding=(("uy_load_node", rounding),),
        path_query=query,
    )


_NL7_TURN1 = _nl7_case(
    "nafems.nnb-r1.nl7.turn1-d.v1",
    "descending branch past the first turn (lambda = 18.552, d = 0.407)",
    PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
              direction=QueryDirection.DECREASING, segment="after_turn",
              after_turn=1, occurrence=None),
    -0.4884, 0.012, 0.0013)
_NL7_RISE2 = _nl7_case(
    "nafems.nnb-r1.nl7.rise2-d.v1",
    "final ascending branch (lambda = 31.887, d = 0.784)",
    PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=31.887,
              direction=QueryDirection.INCREASING, segment="after_turn",
              after_turn=2, occurrence=None),
    -0.9408, 0.0075, 0.0007)
_CASES = (_FV2_CASE, _NL7_TURN1, _NL7_RISE2)
BENCHMARK_REGISTRY = MappingProxyType({case.case_id: case for case in _CASES})


_CHECK_OUTCOMES = ("pass", "fail", "not_applicable", "not_run", "no_unique_match")
_PERFORMED = ("pass", "fail")


@dataclass(frozen=True, slots=True)
class BenchmarkCheck:
    """A comparison row that can also decline a verdict on ambiguity.

    ``no_unique_match`` records that the pre-declared rule matched more than
    one candidate (all of them travel on the report); it is neither a failure
    nor a pass.
    """

    id: str
    observable: str
    observed: float | None
    reference: float | None
    unit: str
    metric: str
    threshold: float
    outcome: str
    evidence_id: str
    error: float | None = None
    error_scale: float | None = None
    reference_error_bound: float | None = None

    def __post_init__(self):
        if self.outcome not in _CHECK_OUTCOMES:
            raise ValueError("unknown benchmark check outcome")
        for name in ("id", "observable", "unit", "metric", "evidence_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("observed", "reference", "threshold", "error", "error_scale",
                     "reference_error_bound"):
            value = getattr(self, name)
            if value is not None:
                finite(value, name)
        performed = self.outcome in _PERFORMED
        measurements = (self.observed, self.reference, self.error)
        if self.threshold is None or self.threshold < 0:
            raise ValueError("a check requires a nonnegative threshold")
        if performed:
            if any(value is None for value in measurements) or self.error < 0:
                raise ValueError("a performed check requires finite measurements")
            if (self.error <= self.threshold) != (self.outcome == "pass"):
                raise ValueError("check outcome contradicts its error and threshold")
        elif self.outcome == "no_unique_match":
            if self.reference is None or self.observed is not None:
                raise ValueError("an ambiguous check knows its reference but no observation")
            if any(value is not None for value in (self.error, self.error_scale)):
                raise ValueError("an ambiguous check has no measured error")
        elif any(value is not None for value in measurements):
            raise ValueError("an unperformed check cannot contain measurements")
        if self.error_scale is not None and self.error_scale <= 0:
            raise ValueError("error_scale must be positive")
        if self.reference_error_bound is not None and self.reference_error_bound < 0:
            raise ValueError("reference_error_bound must be nonnegative")




def _quantity_to_json(quantity):
    if isinstance(quantity, LoadFactor):
        return {"kind": "load_factor"}
    return {"kind": "node_displacement", "node": quantity.node,
            "component": quantity.component}


def _quantity_from_json(payload):
    if not isinstance(payload, dict) or payload.get("kind") not in (
            "load_factor", "node_displacement"):
        raise ValueError("unknown path quantity")
    if payload["kind"] == "load_factor":
        if set(payload) != {"kind"}:
            raise ValueError("a load-factor quantity takes no fields")
        return LoadFactor()
    if set(payload) != {"kind", "node", "component"}:
        raise ValueError("a node displacement quantity needs a node and component")
    return NodeDisplacement(payload["node"], payload["component"])


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Schema 1.2 comparison report for a registered benchmark case.

    Solve completion stays separate from the verdict, exactly as in the 1.0
    and 1.1 verification reports: an unsolved trace is ``not_run``, an
    ambiguous or unmatched query stays ``solved_unverified`` with every
    candidate listed, and only a unique match against an eligible reference
    claims accuracy. Diagnostic cases never do.
    """

    case: BenchmarkCase
    rule_version: str
    solve_status: str
    input_hash: str | None
    versions: dict
    solve_warnings: tuple
    checks: tuple
    candidates: tuple
    stopped_by: str | None = None
    query: PathQuery | None = None
    warnings: tuple = ()
    schema_version: str = "1.2"

    @property
    def comparisons(self):
        return tuple(check for check in self.checks
                     if check.evidence_id in self.case.reference_ids)

    @property
    def verification_status(self):
        if self.solve_status != "solved":
            return "not_run"
        if self.case.diagnostic or not _references_eligible(self.case):
            return "solved_unverified"
        if any(check.outcome == "fail" for check in self.comparisons):
            return "verification_failed"
        for reference_id in self.case.reference_ids:
            record = REFERENCE_REGISTRY[reference_id]
            required = set(dict(record.observable_units))
            passed = {check.observable for check in self.comparisons
                      if check.evidence_id == reference_id and check.outcome == "pass"}
            if not record.negative_case and required == passed:
                return "verification_passed"
        return "solved_unverified"

    def __post_init__(self):
        if self.schema_version != "1.2":
            raise ValueError("unsupported benchmark report schema")
        if not isinstance(self.rule_version, str) or not _RULE_VERSION.fullmatch(
                self.rule_version):
            raise ValueError("rule_version must look like 'cluster-v1' or 'path-v1'")
        if self.query is None and self.case.path_query is not None:
            object.__setattr__(self, "query", self.case.path_query)
        if self.case.analysis == "continuation":
            if not isinstance(self.query, PathQuery):
                raise ValueError("continuation cases require their declared path query")
        elif self.query is not None:
            raise ValueError("only continuation cases carry a path query")
        if self.solve_status not in ("solved", "numerical_failure", "not_run"):
            raise ValueError("unknown solve status")
        if self.solve_status == "solved":
            if (not isinstance(self.input_hash, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", self.input_hash)):
                raise ValueError("a solved case requires its input hash")
            if not isinstance(self.versions, dict) or not self.versions or not all(
                    isinstance(key, str) and isinstance(value, str)
                    for key, value in self.versions.items()):
                raise ValueError("a solved case records solver and dependency versions")
        elif self.input_hash is not None or self.versions:
            raise ValueError("an unsolved case carries no hash or version record")
        for name in ("solve_warnings", "warnings"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or any(not isinstance(item, str)
                                                   for item in value):
                raise ValueError(f"{name} must be a tuple of strings")
        if not isinstance(self.candidates, tuple) or not all(
                isinstance(item, PathCandidate) for item in self.candidates):
            raise ValueError("candidates must be PathCandidate values")
        if not isinstance(self.checks, tuple) or not all(
                isinstance(check, BenchmarkCheck) for check in self.checks):
            raise ValueError("checks must be a tuple of BenchmarkCheck values")
        if len({check.id for check in self.checks}) != len(self.checks):
            raise ValueError("check IDs must be unique")
        if self.solve_status != "solved" and any(
                check.outcome in _PERFORMED + ("no_unique_match",) for check in self.checks):
            raise ValueError("unsolved cases cannot have performed or ambiguous checks")
        if any(check.outcome == "no_unique_match" for check in self.checks) and not self.candidates:
            raise ValueError("an ambiguous check lists its candidates")
        if self.candidates and self.query is None:
            raise ValueError("candidates belong to a declared path query")

    def to_json(self):
        """Serialize the complete report using strict JSON."""
        data = asdict(self)
        data.pop("case")
        if self.query is not None:
            data["query"] = {"kind": self.query.kind.value,
                             "quantity": _quantity_to_json(self.query.quantity),
                             "target": self.query.target,
                             "direction": self.query.direction.value,
                             "occurrence": self.query.occurrence,
                             "segment": self.query.segment,
                             "after_turn": self.query.after_turn,
                             "turn": self.query.turn}
        data["candidates"] = [{**item, "direction": item["direction"].value}
                              for item in data["candidates"]]
        return _json({
            "case_id": self.case.case_id,
            "diagnostic": self.case.diagnostic,
            **data,
            "verification_status": self.verification_status,
        })

    @classmethod
    def from_json(cls, payload, cases=BENCHMARK_REGISTRY):
        """Read a versioned report serialized by to_json."""
        if not isinstance(payload, str) or len(payload) > 65536:
            raise ValueError("expected a JSON report of at most 65536 characters")
        try:
            data = json.loads(payload, parse_constant=_reject_constant,
                              object_pairs_hook=_unique_keys)
            if not isinstance(data, dict) or data.get("schema_version") != "1.2":
                raise ValueError("unsupported benchmark report schema")
            case = cases.get(data.pop("case_id"))
            diagnostic = data.pop("diagnostic")
            status = data.pop("verification_status")
            if case is None:
                raise ValueError("report references an unregistered case")
            if diagnostic != case.diagnostic:
                raise ValueError("diagnostic flag does not match the registered case")
            for name in ("solve_warnings", "warnings", "candidates", "checks"):
                if not isinstance(data[name], list):
                    raise ValueError(f"{name} must be a JSON array")
                data[name] = tuple(data[name])
            data["candidates"] = tuple(PathCandidate(**item) for item in data["candidates"])
            data["checks"] = tuple(BenchmarkCheck(**item) for item in data["checks"])
            if data["query"] is not None:
                query = dict(data["query"])
                query["quantity"] = _quantity_from_json(query["quantity"])
                data["query"] = PathQuery(**query)
            report = cls(case=case, **data)
        except (TypeError, KeyError, AttributeError) as error:
            raise ValueError("malformed benchmark report") from error
        if status != report.verification_status:
            raise ValueError("report status contradicts its checks")
        return report


_MODAL_FIELDS = ("frequencies_hz", "truncated", "rigid_mode_count", "input_hash",
                 "versions", "diagnostics")
_CONTINUATION_FIELDS = ("model", "load_factors", "steps", "status", "stopped_by",
                        "input_hash", "versions", "warnings")
_COMPONENTS = ("ux", "uy", "rz")


def _require_fields(result, names, kind):
    for name in names:
        if not hasattr(result, name):
            raise TypeError(f"result must be a {kind}")
    return result


def _node_component_dof(model, node, component):
    """Map a declared node component to its global DOF index.

    ``ContinuationStep.displacement`` is the full global vector (sized by
    ``mesh.dof_count``), so observations index it globally; a restrained
    component cannot be observed.
    """
    mesh = model.model.mesh
    index = next((position for position, key in enumerate(mesh.node_order)
                  if key[0] == "input" and key[1] == node), None)
    if index is None:
        raise ValueError(f"node {node!r} is not a declared node of the model")
    dofs = mesh.node_dofs[index]
    if component not in _COMPONENTS[:len(dofs)]:
        raise ValueError(f"node {node!r} has no {component} degree of freedom")
    dof = dofs[_COMPONENTS.index(component)]
    if model.model.free_index[dof] < 0:
        raise ValueError(f"{node}.{component} is restrained and cannot be observed")
    return int(dof)


def _path_series(result, quantity):
    """Committed path with the undeformed origin as step zero."""
    lambdas = [0.0]
    values = [0.0]
    if isinstance(quantity, NodeDisplacement):
        index = _node_component_dof(result.model, quantity.node, quantity.component)
        values.extend(float(step.displacement[index]) for step in result.steps)
    else:
        values.extend(float(step.load_factor) for step in result.steps)
    lambdas.extend(float(load) for load in result.load_factors)
    if len(lambdas) != len(values):
        raise ValueError("the trace carries inconsistent step and load records")
    return lambdas, values


def _observed_series(result, observe):
    """Companion displacement series for an observed node component."""
    index = _node_component_dof(result.model, observe.node, observe.component)
    return [0.0] + [float(step.displacement[index]) for step in result.steps]


def _interpolate(series, pair, fraction):
    return series[pair] + fraction * (series[pair + 1] - series[pair])


def _turn_indices(lambdas):
    """Positions of load-factor extrema; a turn happens at the extremum point."""
    turns = []
    for index in range(1, len(lambdas) - 1):
        left = lambdas[index] - lambdas[index - 1]
        right = lambdas[index + 1] - lambdas[index]
        if left == 0.0 or right == 0.0:
            continue
        if (left > 0.0) != (right > 0.0):
            turns.append(index)
    return turns


def _segment_pair_range(lambdas, query):
    """Half-open pair range [lo, hi] of the declared segment."""
    turns = _turn_indices(lambdas)
    last = len(lambdas) - 2
    if query.segment == "whole":
        return 0, last, turns
    if query.segment == "origin":
        return 0, (turns[0] - 1 if turns else last), turns
    start = turns[query.after_turn - 1] if query.after_turn <= len(turns) else None
    if start is None:
        return None
    end = turns[query.after_turn] - 1 if query.after_turn < len(turns) else last
    return start, end, turns


def _direction_of(lambdas, pair):
    step = lambdas[pair + 1] - lambdas[pair]
    if step == 0.0:
        scan = pair + 1
        while scan < len(lambdas) - 1 and lambdas[scan + 1] - lambdas[scan] == 0.0:
            scan += 1
        step = lambdas[scan + 1] - lambdas[scan] if scan < len(lambdas) - 1 else 0.0
    if step > 0.0:
        return QueryDirection.INCREASING
    if step < 0.0:
        return QueryDirection.DECREASING
    return QueryDirection.ANY


def _qualifies(requested, actual):
    return requested is QueryDirection.ANY or requested is actual


def _crossing_candidates(lambdas, values, query, lo, hi, observed=None):
    candidates = []
    warnings = []
    pair = lo
    while pair <= hi:
        low, high = values[pair], values[pair + 1]
        target = query.target
        companion = None
        if low == target and high == target:
            run = pair
            while run + 1 <= hi and values[run + 1] == target:
                run += 1
            warnings.append(f"unresolved_plateau_between_steps_{pair}_and_{run}")
            if observed is not None:
                companion = observed[run]
            candidates.append(PathCandidate(
                pair, run + 1, 0.0, target, lambdas[run],
                _direction_of(lambdas, run), companion))
            pair = run + 1
            continue
        fraction = None
        if low == target:
            fraction = 0.0
        elif high != target and (low - target) * (high - target) < 0.0:
            fraction = (target - low) / (high - low)
        if fraction is not None:
            direction = _direction_of(lambdas, pair)
            if _qualifies(query.direction, direction):
                if observed is not None:
                    companion = _interpolate(observed, pair, fraction)
                candidates.append(PathCandidate(
                    pair, pair + 1, fraction, target,
                    _interpolate(lambdas, pair, fraction), direction, companion))
        pair += 1
    return candidates, warnings


def _peak_candidate(lambdas, values, turn_position, observed=None):
    left = lambdas[turn_position] - lambdas[turn_position - 1]
    right = lambdas[turn_position + 1] - lambdas[turn_position]
    span = left + right
    fraction = left / span if span != 0.0 else 0.0
    if not 0.0 <= fraction <= 1.0:
        fraction = min(max(fraction, 0.0), 1.0)
    companion = None if observed is None else observed[turn_position]
    return PathCandidate(
        turn_position - 1, turn_position + 1, fraction,
        values[turn_position], lambdas[turn_position],
        QueryDirection.INCREASING if left > 0.0 else QueryDirection.DECREASING,
        companion)


def extract_path_events(result, query, observe=None):
    """Extract the events a declared query finds on the committed trace.

    Returns ``(candidates, warnings)``. Every candidate carries its bracketing
    committed steps, its interpolation fraction and the interpolated load
    factor; ``observe`` optionally names a node component whose interpolated
    displacement rides along (the NL7 shape: pin the load factor, read the
    displacement). An empty candidate list with an ``outside_committed_path``
    warning means the committed path never reached the declared event (a
    healthy step-budget stop can do exactly that).
    """
    _require_fields(result, _CONTINUATION_FIELDS, "ContinuationResult")
    if not isinstance(query, PathQuery):
        raise TypeError("query must be a PathQuery")
    if observe is not None and not isinstance(observe, NodeDisplacement):
        raise TypeError("observe must be a NodeDisplacement")
    lambdas, values = _path_series(result, query.quantity)
    observed = None if observe is None else _observed_series(result, observe)
    if query.kind is QueryKind.PEAK:
        turns = _turn_indices(lambdas)
        if query.turn > len(turns):
            return (), ("outside_committed_path",)
        return (_peak_candidate(lambdas, values, turns[query.turn - 1], observed),), ()
    segment = _segment_pair_range(lambdas, query)
    if segment is None:
        return (), ("outside_committed_path",)
    lo, hi, _ = segment
    candidates, scan = _crossing_candidates(lambdas, values, query, lo, hi, observed)
    return tuple(candidates), tuple(scan)


def _comparison_evidence(case, observable):
    covered = sorted(
        record for record in case.reference_ids
        if record in REFERENCE_REGISTRY
        and observable in dict(REFERENCE_REGISTRY[record].observable_units))
    return covered[0] if covered else f"{case.case_id}.rule"


def _observable(case, name):
    for item in case.observables:
        if item.name == name:
            return item
    raise ValueError(f"the case does not declare an observable {name!r}")


def _relative_error(observed, reference):
    if reference == 0.0:
        return abs(observed)
    return abs(observed - reference) / abs(reference)


def compare_spectrum(result, case):
    """Compare a solved spectrum against the case's frozen reference clusters.

    Clusters come from the reference side and assignment is count preserving
    and monotone: the k-th cluster consumes exactly its multiplicity of
    computed frequencies, in ascending order. A truncated spectrum or a
    missing cluster member blocks the comparison outright.
    """
    _require_fields(result, _MODAL_FIELDS, "ModalResult")
    if not isinstance(case, BenchmarkCase) or case.analysis != "modal":
        raise ValueError("compare_spectrum needs a modal benchmark case")
    unit = _observable(case, "frequency").unit
    computed = sorted(float(value) for value in np.asarray(result.frequencies_hz))
    total = sum(len(cluster) for cluster in case.reference_spectrum)
    assigned = computed[:total]
    threshold = dict(case.comparison_thresholds).get("frequency")
    warnings = []
    if result.truncated:
        warnings.append("spectrum_truncated")
    checks = []
    blocked = result.truncated or len(assigned) < total
    if blocked:
        reason = "spectrum_truncated" if result.truncated else "cluster_membership_incomplete"
        warnings.append(f"{reason}: {len(assigned)} assigned frequencies for "
                        f"{total} reference members")
    position = 0
    for number, cluster in enumerate(case.reference_spectrum, start=1):
        target = cluster[0]
        members = assigned[position:position + len(cluster)]
        position += len(cluster)
        if blocked or threshold is None or len(members) < len(cluster):
            continue
        error = max(_relative_error(value, target) for value in members)
        spread = (max(members) - min(members)) / target
        warnings.append(f"cluster{number}: multiplicity={len(cluster)} "
                        f"spread={spread:.6g} error={error:.6g}")
        observed = max(members, key=lambda value: (abs(value - target), value))
        checks.append(BenchmarkCheck(
            id=f"{case.case_id}.cluster{number}", observable="frequency",
            observed=observed, reference=target, unit=unit,
            metric="cluster_max_relative", threshold=threshold,
            outcome="pass" if error <= threshold else "fail", error=error,
            evidence_id=_comparison_evidence(case, "frequency")))
    if threshold is None and not blocked:
        warnings.append("comparison_threshold_not_declared")
    if len(computed) > total:
        warnings.append(f"{len(computed) - total} computed frequencies lie beyond the "
                        f"reference spectrum and are recorded without penalty")
    warnings.append("mode_shapes_unchecked: no reference basis is available")
    return BenchmarkReport(
        case=case, rule_version="cluster-v1", solve_status="solved",
        input_hash=result.input_hash, versions=dict(result.versions),
        solve_warnings=tuple(result.diagnostics), checks=tuple(checks),
        candidates=(), warnings=tuple(warnings))


def compare_path_observation(result, case):
    """Evaluate a continuation trace against the case's declared path query.

    The verdict needs a unique match under the pre-declared rule: an
    occurrence beyond the candidates, a path that never reaches the event or
    an unmatched demand for uniqueness leave the solve ``solved_unverified``
    with the reason and every candidate on the report. The primary observable
    is read from the event: the queried quantity itself, its observed node
    component when the query rides the load factor, or the load factor.
    """
    _require_fields(result, _CONTINUATION_FIELDS, "ContinuationResult")
    if not isinstance(case, BenchmarkCase) or case.analysis != "continuation":
        raise ValueError("compare_path_observation needs a continuation case")
    query = case.path_query
    solved = result.status == "converged"
    warnings = list(result.warnings)
    primary = case.observables[0]
    observe = None
    if primary.node is not None and isinstance(query.quantity, LoadFactor):
        observe = NodeDisplacement(primary.node, primary.component)
    candidates, event_warnings = ((), ()) if not solved else extract_path_events(
        result, query, observe=observe)
    warnings.extend(event_warnings)
    checks = []
    if solved:
        selected = ()
        if query.kind is QueryKind.CROSSING:
            if len(candidates) < (query.occurrence or 1):
                if candidates:
                    warnings.append(f"occurrence_{query.occurrence} exceeds the "
                                    f"{len(candidates)} matching candidate(s)")
                warnings.append("outside_committed_path")
            elif query.occurrence is None and len(candidates) > 1:
                warnings.append(f"no_unique_match: {len(candidates)} candidates "
                                f"match the declared rule")
            else:
                index = 0 if query.occurrence is None else query.occurrence - 1
                selected = (candidates[index],)
        else:
            selected = candidates[:1]
            if not selected:
                warnings.append("outside_committed_path")
        thresholds = dict(case.comparison_thresholds)
        references = dict(case.reference_values)
        wanted = [primary.name]
        if query.kind is QueryKind.PEAK:
            wanted.append("load_factor")
            warnings.append("peak_bracketed_by_steps: the sampled extremum carries "
                            "the step-sensitivity budget")

        def observed_value(name):
            if name == "load_factor":
                return selected[0].load_factor
            if observe is not None and name == primary.name:
                return selected[0].displacement
            if isinstance(query.quantity, NodeDisplacement) and name == primary.name:
                return selected[0].value
            raise ValueError(f"observable {name!r} cannot be read from the declared "
                             f"path query")

        for name in wanted:
            observable = _observable(case, name)
            threshold = thresholds.get(name)
            reference = references.get(name)
            if not selected or threshold is None or reference is None:
                if threshold is None or reference is None:
                    warnings.append(f"{name}_comparison_not_declared")
                continue
            error = _relative_error(observed_value(name), reference)
            checks.append(BenchmarkCheck(
                id=f"{case.case_id}.{name}", observable=name,
                observed=observed_value(name), reference=reference,
                unit=observable.unit, metric="relative", threshold=threshold,
                outcome="pass" if error <= threshold else "fail", error=error,
                evidence_id=_comparison_evidence(case, name)))
        if query.kind is QueryKind.CROSSING and query.occurrence is None \
                and len(candidates) > 1 and references.get(primary.name) is not None:
            checks.append(BenchmarkCheck(
                id=f"{case.case_id}.{primary.name}", observable=primary.name,
                observed=None, reference=references[primary.name],
                unit=primary.unit, metric="relative",
                threshold=thresholds.get(primary.name, 0.0),
                outcome="no_unique_match",
                evidence_id=_comparison_evidence(case, primary.name)))
    return BenchmarkReport(
        case=case, rule_version="path-v1",
        solve_status="solved" if solved else "numerical_failure",
        input_hash=result.input_hash if solved else None,
        versions=dict(result.versions) if solved else {},
        solve_warnings=tuple(result.warnings), checks=tuple(checks),
        candidates=tuple(candidates) if solved else (),
        stopped_by=result.stopped_by, query=query, warnings=tuple(warnings))
