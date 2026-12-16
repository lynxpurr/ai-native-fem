"""Registered external benchmark cases and their comparison contracts."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import json
import re
from types import MappingProxyType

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
_NNB = "NAFEMS NNB 'NAFEMS Numerical Benchmarks'"
# Named entries only. P18 lists 11 linear-elastic, 4 thermal and 12
# free-vibration slots (27 total, reviews/nafems-verification.md); the four
# thermal slots stay under one collective entry until the original edition is
# consulted for a specific case, and unnamed slots are not invented here.
_CATALOGUE_ENTRIES = (
    CatalogueEntry("nafems.p18-tnsb-r3.fv2", _P18, "3", "FV2",
                   "planar frame free vibration with repeated frequencies",
                   CaseStatus.CANDIDATE,
                   "design approved (ANF-029 D33); registration pending frozen thresholds"),
    CatalogueEntry("nafems.p18-tnsb-r3.fv12", _P18, "3", "FV12",
                   "plate vibration", CaseStatus.UNSUPPORTED,
                   "plate vibration is outside the released modal domain (planar "
                   "truss/frame only)"),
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
                   CaseStatus.CANDIDATE,
                   "design approved (ANF-029 D33); registration pending frozen thresholds"),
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

    def __post_init__(self):
        for name in ("name", "unit", "physical_location", "sign_convention"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")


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
        if type(self.diagnostic) is not bool:
            raise ValueError("diagnostic must be a boolean")


# Registered cases are added here by code review only; runtime metadata never
# gains eligibility (the ANF-001 V3 discipline). The physical entries arrive
# together with their frozen thresholds in the comparison PR.
_CASES = ()
BENCHMARK_REGISTRY = MappingProxyType({case.case_id: case for case in _CASES})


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


def validate_catalogue_consistency(cases=BENCHMARK_REGISTRY, catalogue=CATALOGUE):
    """Every registered case must sit on a catalogue slot marked supported."""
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
    means; a peak names which turn. Selection by proximity to a hoped-for
    answer is unavailable by construction.
    """

    kind: QueryKind
    quantity: object
    target: float | None = None
    direction: QueryDirection = QueryDirection.ANY
    occurrence: int = 1
    segment: str = "origin"
    after_turn: int | None = None
    turn: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", QueryKind(self.kind))
        object.__setattr__(self, "direction", QueryDirection(self.direction))
        if not isinstance(self.quantity, (LoadFactor, NodeDisplacement)):
            raise ValueError("quantity must be a LoadFactor or NodeDisplacement")
        if self.segment not in ("origin", "after_turn"):
            raise ValueError("segment must be 'origin' or 'after_turn'")
        if self.segment == "after_turn":
            if type(self.after_turn) is not int or self.after_turn < 1:
                raise ValueError("after_turn must be a positive integer when the segment "
                                 "is after_turn")
        elif self.after_turn is not None:
            raise ValueError("after_turn is only valid with the after_turn segment")
        if type(self.occurrence) is not int or self.occurrence < 1:
            raise ValueError("occurrence must be a positive integer")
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
