"""Battery for the benchmark case registry, path queries and schema 1.2 reports."""

import pytest

from anf.benchmarks import (
    BENCHMARK_REGISTRY, CATALOGUE, CaseStatus, LoadFactor, BenchmarkCase,
    BenchmarkCheck, BenchmarkObservable, BenchmarkReport, NodeDisplacement,
    PathCandidate, PathQuery, QueryDirection, QueryKind, require_supported,
    validate_case_references, validate_catalogue_consistency,
)
from anf.model import ModelValidationError
from anf.verification import REFERENCE_REGISTRY, ReferenceKind, ReferenceRecord

BEAM_ID = "cantilever.closed-form.v1"
_EXTERNAL = ReferenceRecord(
    "nafems.nnb-r1.nl7.d.v1", ReferenceKind.EXTERNAL_COMPARISON,
    "NAFEMS NNB 'NAFEMS Numerical Benchmarks', revision 1",
    "NL7 reference points table (see the source card before registration)",
    "Lee frame, pinned ends, load at 0.2L on the cap beam",
    (("d_load_point", "1"),), 0.02,
    "Published table values carry three significant digits; the rounding budget "
    "is declared per case.",
)


def modal_case(**overrides):
    fields = dict(
        case_id="nafems.p18-tnsb-r3.fv2.v1",
        catalogue_id="nafems.p18-tnsb-r3.fv2",
        analysis="modal",
        publication="NAFEMS P18 (TNSB)",
        revision="3",
        test_id="FV2",
        variant="pin-ended double cross, exact 45-degree radial arms",
        source_location="P18 free-vibration table (original edition to be cited)",
        reconstruction="schema 1.4 frame2d arms on a shared centre node; the rounded "
                       "diagonal coordinates of the example are idealized",
        selection_rule="reference-side clusters with count-preserving monotone "
                       "assignment (frozen before solving)",
        observables=(
            BenchmarkObservable("tip_deflection", "m", "beam tip", "+y"),
            BenchmarkObservable("tip_slope", "rad", "beam tip", "counterclockwise"),
            BenchmarkObservable("root_force", "N", "root", "+y"),
            BenchmarkObservable("root_moment", "N·m", "root", "counterclockwise"),
        ),
        reference_ids=(BEAM_ID,),
    )
    fields.update(overrides)
    return BenchmarkCase(**fields)


def continuation_case(**overrides):
    fields = dict(
        case_id="nafems.nnb-r1.nl7.v1",
        catalogue_id="nafems.nnb-r1.nl7",
        analysis="continuation",
        publication="NAFEMS NNB",
        revision="1",
        test_id="NL7",
        variant="Lee frame, L = 1.2 m",
        source_location="NL7 reference points (original edition to be cited)",
        reconstruction="schema 1.14 frame2d segments 8/2/6 per span, pinned ends, "
                       "downward load at 0.2L on the cap beam",
        selection_rule="crossing on the declared segment and direction, first "
                       "occurrence (frozen before solving)",
        observables=(BenchmarkObservable("d_load_point", "1",
                                          "loaded node, d = -uy/L",
                                          "downward positive"),),
        reference_ids=(_EXTERNAL.id,),
    )
    fields.update(overrides)
    return BenchmarkCase(**fields)


def passing_check(observable="tip_deflection", reference=1.0, observed=1.0,
                  unit="m", threshold=1e-8):
    return BenchmarkCheck(
        id=f"case.{observable}", observable=observable, observed=observed,
        reference=reference, unit=unit, metric="relative", threshold=threshold,
        outcome="pass", evidence_id=BEAM_ID,
        error=abs(observed - reference) / abs(reference), reference_error_bound=0.0)


def beam_checks(**replacements):
    units = {"tip_deflection": "m", "tip_slope": "rad", "root_force": "N",
             "root_moment": "N·m"}
    return tuple(replacements.get(name, passing_check(name, unit=units[name]))
                 for name in units)


def solved_report(**overrides):
    fields = dict(
        case=modal_case(), rule_version="cluster-v1", solve_status="solved",
        input_hash="a" * 64, versions={"anf": "0.1.0a20"},
        solve_warnings=(), checks=beam_checks(), candidates=(),
    )
    fields.update(overrides)
    return BenchmarkReport(**fields)


def test_case_requires_complete_provenance():
    for field in ("publication", "revision", "test_id", "selection_rule",
                  "reconstruction", "source_location", "variant"):
        with pytest.raises(ValueError, match=field):
            modal_case(**{field: "  "})
    with pytest.raises(ValueError, match="analysis"):
        modal_case(analysis="thermal")
    with pytest.raises(ValueError, match="case_id"):
        modal_case(case_id="FV2.v1")
    with pytest.raises(ValueError, match="case_id"):
        modal_case(case_id="nafems.fv2")
    with pytest.raises(ValueError, match="catalogue"):
        modal_case(catalogue_id="nafems.p18-tnsb-r3.le1")
    with pytest.raises(ValueError, match="observables"):
        modal_case(observables=())
    with pytest.raises(ValueError, match="unique"):
        modal_case(observables=(BenchmarkObservable("frequency", "Hz", "m", "s"),
                                BenchmarkObservable("frequency", "Hz", "m", "s")))
    with pytest.raises(ValueError, match="reference_ids"):
        modal_case(reference_ids=())


def test_diagnostic_variants_carry_their_own_identity():
    with pytest.raises(ValueError, match="diagnostic"):
        modal_case(case_id="nafems.p18-tnsb-r3.fv2@diagnostic-e10.v1")
    with pytest.raises(ValueError, match="diagnostic"):
        modal_case(case_id="nafems.p18-tnsb-r3.fv2-e10.v1", diagnostic=True)
    diagnostic = modal_case(
        case_id="nafems.p18-tnsb-r3.fv2@diagnostic-e10.v1", diagnostic=True)
    report = solved_report(case=diagnostic)
    assert report.verification_status == "solved_unverified"


def test_path_query_must_declare_its_selection_up_front():
    with pytest.raises(ValueError, match="target"):
        PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor())
    with pytest.raises(ValueError, match="turn"):
        PathQuery(kind=QueryKind.PEAK, quantity=LoadFactor())
    with pytest.raises(ValueError, match="target"):
        PathQuery(kind=QueryKind.PEAK, quantity=LoadFactor(), target=1.0, turn=1)
    with pytest.raises(ValueError, match="occurrence"):
        PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
                  occurrence=0)
    with pytest.raises(ValueError, match="after_turn"):
        PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
                  segment="after_turn")
    with pytest.raises(ValueError, match="after_turn"):
        PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
                  after_turn=1)
    with pytest.raises(ValueError, match="segment"):
        PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552,
                  segment="anywhere")
    with pytest.raises(ValueError, match="component"):
        PathQuery(kind=QueryKind.CROSSING, quantity=NodeDisplacement("a", "vx"),
                  target=0.4)
    assert PathQuery(kind=QueryKind.CROSSING, quantity=NodeDisplacement("a", "uy"),
                     target=0.4, direction=QueryDirection.DECREASING,
                     segment="after_turn", after_turn=1, occurrence=2)


def test_path_candidates_carry_bracketing_evidence():
    with pytest.raises(ValueError, match="bracket_high"):
        PathCandidate(3, 3, 0.5, 0.4, 18.5, QueryDirection.INCREASING)
    with pytest.raises(ValueError, match="fraction"):
        PathCandidate(3, 4, 1.5, 0.4, 18.5, QueryDirection.INCREASING)
    with pytest.raises(ValueError, match="step index"):
        PathCandidate(-1, 4, 0.5, 0.4, 18.5, QueryDirection.INCREASING)
    with pytest.raises(ValueError, match="finite"):
        PathCandidate(3, 4, 0.5, float("nan"), 18.5, QueryDirection.INCREASING)


def test_check_outcomes_separate_ambiguity_from_failure():
    with pytest.raises(ValueError, match="outcome"):
        BenchmarkCheck(id="c", observable="d", observed=None, reference=0.407,
                       unit="1", metric="relative", threshold=0.02, outcome="maybe",
                       evidence_id=_EXTERNAL.id)
    with pytest.raises(ValueError, match="ambiguous"):
        BenchmarkCheck(id="c", observable="d", observed=0.41, reference=0.407,
                       unit="1", metric="relative", threshold=0.02,
                       outcome="no_unique_match", evidence_id=_EXTERNAL.id)
    with pytest.raises(ValueError, match="contradicts"):
        BenchmarkCheck(id="c", observable="d", observed=0.9, reference=0.407,
                       unit="1", metric="relative", threshold=0.02, outcome="pass",
                       evidence_id=_EXTERNAL.id, error=0.5)
    with pytest.raises(ValueError, match="unperformed"):
        BenchmarkCheck(id="c", observable="d", observed=0.41, reference=0.407,
                       unit="1", metric="relative", threshold=0.02, outcome="not_run",
                       evidence_id=_EXTERNAL.id, error=0.0)


def test_external_comparison_needs_its_rounding_budget():
    case = continuation_case()
    references = {_EXTERNAL.id: _EXTERNAL}
    with pytest.raises(ValueError, match="rounding"):
        validate_case_references(case, references)
    eligible = continuation_case(
        target_rounding=(("d_load_point", 0.0012),))
    assert validate_case_references(eligible, references) is eligible


def test_unregistered_reference_keeps_the_verdict_withheld():
    with pytest.raises(ValueError, match="not registered"):
        validate_case_references(continuation_case())
    report = solved_report(case=continuation_case(), rule_version="path-v1",
                           query=PathQuery(kind=QueryKind.CROSSING,
                                           quantity=LoadFactor(), target=18.552),
                           checks=(BenchmarkCheck(
                               id="case.d_load_point", observable="d_load_point",
                               observed=None, reference=0.407, unit="1",
                               metric="relative", threshold=0.02,
                               outcome="no_unique_match", evidence_id=_EXTERNAL.id),),
                           candidates=(PathCandidate(
                               313, 314, 0.5, 0.401, 18.552,
                               QueryDirection.INCREASING),))
    assert report.verification_status == "solved_unverified"


def test_ambiguous_query_reports_candidates_instead_of_failing():
    ambiguous = BenchmarkCheck(
        id="case.tip_deflection", observable="tip_deflection", observed=None,
        reference=57.390, unit="m", metric="relative", threshold=0.01,
        outcome="no_unique_match", evidence_id=BEAM_ID)
    with pytest.raises(ValueError, match="candidates"):
        solved_report(checks=(ambiguous,), candidates=())
    with pytest.raises(ValueError, match="path query"):
        solved_report(checks=(passing_check(),),
                      candidates=(PathCandidate(0, 1, 0.5, 11.0, 0.0,
                                                QueryDirection.ANY),))
    report = solved_report(
        case=continuation_case(), rule_version="path-v1",
        query=PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=18.552),
        checks=(ambiguous,), candidates=(
            PathCandidate(313, 314, 0.5, 57.1, 18.5, QueryDirection.INCREASING),
            PathCandidate(321, 322, 0.5, 57.4, 18.6, QueryDirection.DECREASING)))
    assert report.verification_status == "solved_unverified"


def test_report_separates_solve_completion_from_the_verdict():
    failed = BenchmarkCheck(
        id="case.tip_deflection", observable="tip_deflection", observed=57.9,
        reference=57.390, unit="m", metric="relative", threshold=1e-3,
        outcome="fail", evidence_id=BEAM_ID, error=abs(57.9 - 57.390) / 57.390)
    assert solved_report(
        checks=beam_checks(tip_deflection=failed)
    ).verification_status == "verification_failed"
    unsolved = solved_report(solve_status="numerical_failure", input_hash=None,
                             versions={}, checks=(), stopped_by="failure")
    assert unsolved.verification_status == "not_run"
    with pytest.raises(ValueError, match="performed"):
        solved_report(solve_status="not_run", input_hash=None, versions={},
                      checks=(passing_check(),))
    with pytest.raises(ValueError, match="input hash"):
        solved_report(input_hash=None)
    with pytest.raises(ValueError, match="rule_version"):
        solved_report(rule_version="best-effort")


def test_report_json_round_trip_preserves_status_and_precision():
    report = solved_report()
    restored = BenchmarkReport.from_json(
        report.to_json(), cases={report.case.case_id: report.case})
    assert restored == report
    assert restored.verification_status == "verification_passed"
    trace = solved_report(case=continuation_case(), rule_version="path-v1",
                          query=PathQuery(kind=QueryKind.CROSSING,
                                          quantity=NodeDisplacement("load", "uy"),
                                          target=-0.48864,
                                          direction=QueryDirection.DECREASING),
                          checks=(passing_check(observable="d_load_point",
                                                reference=0.407, observed=0.4012,
                                                unit="1", threshold=0.02),),
                          candidates=(PathCandidate(321, 322, 0.5, 0.411, 18.552,
                                                    QueryDirection.DECREASING),))
    restored = BenchmarkReport.from_json(
        trace.to_json(), cases={trace.case.case_id: trace.case})
    assert restored == trace
    assert restored.query.quantity == NodeDisplacement("load", "uy")


def test_from_json_rejects_malformed_payloads():
    report = solved_report()
    cases = {report.case.case_id: report.case}
    with pytest.raises(ValueError, match="65536"):
        BenchmarkReport.from_json("x" * 65537, cases=cases)
    with pytest.raises(ValueError, match="non-finite"):
        BenchmarkReport.from_json(
            report.to_json().replace('"threshold":1e-08', '"threshold":NaN'), cases=cases)
    duplicated = report.to_json().replace('"case_id":"', '"case_id":"x","case_id":"', 1)
    with pytest.raises(ValueError, match="duplicate"):
        BenchmarkReport.from_json(duplicated, cases=cases)
    with pytest.raises(ValueError, match="unregistered"):
        BenchmarkReport.from_json(
            report.to_json().replace(report.case.case_id, "nafems.gone.v9"),
            cases=cases)
    with pytest.raises(ValueError, match="schema"):
        BenchmarkReport.from_json('{"schema_version": "1.0"}', cases=cases)


def test_unsupported_physics_is_rejected_deterministically():
    for catalogue_id in ("nafems.p18-tnsb-r3.le2", "nafems.p18-tnsb-r3.le3",
                         "nafems.p18-tnsb-r3.le6", "nafems.p18-tnsb-r3.le10",
                         "nafems.p18-tnsb-r3.fv12", "nafems.p18-tnsb-r3.thermal"):
        with pytest.raises(ModelValidationError) as rejection:
            require_supported(catalogue_id)
        assert rejection.value.code == "unsupported_benchmark"
        assert rejection.value.path == "/benchmarks/catalogue"
    with pytest.raises(ModelValidationError) as rejection:
        require_supported("nafems.p18-tnsb-r3.fv2")
    assert rejection.value.code == "benchmark_not_registered"
    with pytest.raises(ModelValidationError) as rejection:
        require_supported("nafems.p18-tnsb-r3.le1")
    assert rejection.value.code == "unknown_benchmark"


def test_catalogue_and_registry_stay_consistent():
    assert validate_catalogue_consistency()
    with pytest.raises(ValueError, match="not supported"):
        validate_catalogue_consistency(
            cases={"nafems.p18-tnsb-r3.fv2.v1": modal_case()},
            catalogue={**CATALOGUE, "nafems.p18-tnsb-r3.fv2":
                       type(next(iter(CATALOGUE.values())))(
                           "nafems.p18-tnsb-r3.fv2", "p", "3", "FV2", "modal",
                           CaseStatus.CANDIDATE, "still pending")})
    assert len(BENCHMARK_REGISTRY) == 0
    assert CATALOGUE["nafems.p18-tnsb-r3.fv2"].status is CaseStatus.CANDIDATE
    assert CATALOGUE["nafems.nnb-r1.nl7"].status is CaseStatus.CANDIDATE
    assert BEAM_ID in REFERENCE_REGISTRY
