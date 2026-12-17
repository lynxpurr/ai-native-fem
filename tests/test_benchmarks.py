"""Battery for the benchmark case registry, path queries and schema 1.2 reports."""

import numpy as np
import pytest

from anf.benchmarks import (
    BENCHMARK_REGISTRY, CATALOGUE, CaseStatus, LoadFactor, BenchmarkCase,
    BenchmarkCheck, BenchmarkObservable, BenchmarkReport, NodeDisplacement,
    PathCandidate, PathQuery, QueryDirection, QueryKind, require_supported,
    validate_case_references, validate_catalogue_consistency,
)
from anf.model import ModelValidationError
from anf.nonlinear import follow_equilibrium_path, validate_continuation_model
from anf.nonlinear.continuation import ContinuationResult, ContinuationStep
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
        reference_spectrum=((10.0,), (20.0,)),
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
        path_query=PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(),
                             target=18.552, direction=QueryDirection.DECREASING),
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
    for catalogue_id in ("nafems.p18-tnsb-r3.fv2", "nafems.nnb-r1.nl7"):
        assert require_supported(catalogue_id).status.value == "supported"
    with pytest.raises(ModelValidationError) as rejection:
        require_supported("nafems.nnb-r1.nl5")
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
    assert sorted(BENCHMARK_REGISTRY) == [
        "nafems.nnb-r1.nl7.rise2-d.v1", "nafems.nnb-r1.nl7.turn1-d.v1",
        "nafems.p18-tnsb-r3.fv2.v1"]
    assert CATALOGUE["nafems.p18-tnsb-r3.fv2"].status is CaseStatus.SUPPORTED
    assert CATALOGUE["nafems.nnb-r1.nl7"].status is CaseStatus.SUPPORTED
    assert BEAM_ID in REFERENCE_REGISTRY
    assert "nafems.p18-tnsb-r3.fv2.theory.v1" in REFERENCE_REGISTRY
    assert "nafems.nnb-r1.nl7.uy.v1" in REFERENCE_REGISTRY


# ---------------------------------------------------------------- machinery (PR C)

TRACE_MODEL = validate_continuation_model({
    "schema_version": "1.14", "problem_type": "nonlinear_structure",
    "units": {"force": "N", "length": "m", "stress": "Pa"},
    "model": {
        "nodes": {"A": [-1.0, 0.0], "B": [0.0, 1.0], "C": [1.0, 0.0]},
        "members": {"l": {"i": "A", "j": "B", "kind": "truss2d",
                          "young_modulus": 1.0, "area": 1.0e6},
                    "r": {"i": "C", "j": "B", "kind": "truss2d",
                          "young_modulus": 1.0, "area": 1.0e6}},
        "supports": {"A": {"ux": 0.0, "uy": 0.0}, "C": {"ux": 0.0, "uy": 0.0}}},
    "loads": {"nodal": {"B": {"fy": -1000.0}}},
    "analysis": {"control": {"type": "arc_length", "arc_length": 0.05}},
})


def fake_trace(pairs, *, status="converged", stopped_by="load_factor"):
    # Step displacements are full global vectors (6 DOFs: A ux/uy, B ux/uy,
    # C ux/uy); the queried observation rides on B.
    steps = tuple(ContinuationStep(
        load, 0.05, 0.0, 2, 1e-12, 1e-12,
        np.array([0.0, 0.0, ux, uy, 0.0, 0.0]))
        for load, ux, uy in pairs)
    return ContinuationResult(
        model=TRACE_MODEL, status=status, stopped_by=stopped_by,
        load_factors=tuple(step.load_factor for step in steps), steps=steps,
        displacement=steps[-1].displacement, reactions=np.zeros(4),
        member_end_actions=np.zeros(8), strain_energy=0.0, external_work=0.0,
        relative_residual=1e-13, psi=1.0, failure_reason=None, warnings=(),
        versions={"anf": "test"}, input_hash="c" * 64)


def spectrum_case(**overrides):
    fields = dict(
        case_id="nafems.p18-tnsb-r3.fv2.v1",
        catalogue_id="nafems.p18-tnsb-r3.fv2", analysis="modal",
        publication="NAFEMS P18 (TNSB)", revision="3", test_id="FV2",
        variant="synthetic spectrum anchor",
        source_location="ANF-029 machinery battery",
        reconstruction="synthetic computed spectrum",
        selection_rule="reference-side clusters, count-preserving monotone assignment",
        observables=(BenchmarkObservable("frequency", "Hz", "modes", "ascending"),),
        reference_ids=(BEAM_ID,),
        reference_spectrum=((10.0,), (20.0, 20.0), (30.0,)),
        comparison_thresholds=(("frequency", 0.02),),
    )
    fields.update(overrides)
    return BenchmarkCase(**fields)


def modal_result(frequencies, *, truncated=False):
    from anf.dynamics import ModalResult
    count = len(frequencies)
    frequencies = np.asarray(frequencies, dtype=float)
    return ModalResult(
        model=object(), eigenvalues=(2.0 * np.pi * frequencies) ** 2,
        omega_rad_s=2.0 * np.pi * frequencies, frequencies_hz=frequencies,
        modes=np.zeros((3, count)), dof_labels=("a_ux", "a_uy", "a_rz")[:3],
        residuals=np.zeros(count), rigid_mode_count=0, truncated=truncated,
        diagnostics=(), versions={"anf": "test"}, input_hash="b" * 64)


def path_case(**overrides):
    fields = dict(
        case_id="nafems.nnb-r1.nl7.v1", catalogue_id="nafems.nnb-r1.nl7",
        analysis="continuation", publication="NAFEMS NNB", revision="1",
        test_id="NL7", variant="synthetic path anchor",
        source_location="ANF-029 machinery battery",
        reconstruction="synthetic committed steps over a validated two-bar model",
        selection_rule="declared query frozen before the trace",
        observables=(BenchmarkObservable("d_load_point", "m", "node B, uy",
                                          "downward negative", node="B",
                                          component="uy"),),
        reference_ids=(_EXTERNAL.id,),
        reference_values=(("d_load_point", -1.5),),
        comparison_thresholds=(("d_load_point", 0.05),),
        path_query=PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(),
                             target=1.5, direction=QueryDirection.INCREASING),
    )
    fields.update(overrides)
    return BenchmarkCase(**fields)


def test_cluster_assignment_is_count_preserving_and_reports_spread():
    from anf.benchmarks import compare_spectrum
    case = spectrum_case()
    report = compare_spectrum(modal_result([9.9, 19.8, 20.2, 30.05]), case)
    assert [check.observed for check in report.checks] == [9.9, 20.2, 30.05]
    assert [check.outcome for check in report.checks] == ["pass"] * 3
    assert report.checks[0].error == pytest.approx(0.01)
    assert report.checks[1].error == pytest.approx(0.01)
    assert report.checks[1].reference == 20.0
    assert any("cluster2: multiplicity=2 spread=0.02" in warning
               for warning in report.warnings)
    assert any("mode_shapes_unchecked" in warning for warning in report.warnings)


def test_missing_cluster_member_or_truncated_spectrum_blocks():
    from anf.benchmarks import compare_spectrum
    case = spectrum_case()
    short = compare_spectrum(modal_result([9.9, 19.8, 20.2]), case)
    assert short.checks == ()
    assert any("cluster_membership_incomplete" in w for w in short.warnings)
    assert short.verification_status == "solved_unverified"
    cut = compare_spectrum(modal_result([9.9, 19.8, 20.2, 30.05],
                                        truncated=True), case)
    assert cut.checks == ()
    assert any("spectrum_truncated" in w for w in cut.warnings)


def test_extra_modes_are_recorded_without_penalty():
    from anf.benchmarks import compare_spectrum
    report = compare_spectrum(
        modal_result([9.9, 19.8, 20.2, 30.05, 41.0]), spectrum_case())
    assert len(report.checks) == 3
    assert all(check.outcome == "pass" for check in report.checks)
    assert any("lie beyond the reference spectrum" in w for w in report.warnings)


def test_undeclared_threshold_leaves_the_comparison_unrun():
    from anf.benchmarks import compare_spectrum
    report = compare_spectrum(
        modal_result([9.9, 19.8, 20.2, 30.05]),
        spectrum_case(comparison_thresholds=()))
    assert report.checks == ()
    assert any("comparison_threshold_not_declared" in w for w in report.warnings)


def test_cluster_failure_fails_the_check_not_the_solve():
    from anf.benchmarks import compare_spectrum
    report = compare_spectrum(
        modal_result([12.0, 19.8, 20.2, 30.05]), spectrum_case())
    assert report.solve_status == "solved"
    assert report.checks[0].outcome == "fail"


def test_crossing_extraction_interpolates_both_series():
    from anf.benchmarks import extract_path_events
    trace = fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0), (2.0, 0.0, -2.0),
                        (3.0, 0.0, -3.0)])
    query = PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(), target=1.5)
    candidates, warnings = extract_path_events(
        trace, query, observe=NodeDisplacement("B", "uy"))
    assert warnings == ()
    (candidate,) = candidates
    assert (candidate.bracket_low, candidate.bracket_high) == (2, 3)
    assert candidate.fraction == pytest.approx(0.5)
    assert candidate.load_factor == pytest.approx(1.5)
    assert candidate.value == pytest.approx(1.5)
    assert candidate.displacement == pytest.approx(-1.5)
    assert candidate.direction is QueryDirection.INCREASING


def test_ambiguous_request_declines_the_verdict_and_lists_candidates():
    from anf.benchmarks import compare_path_observation
    trace = fake_trace([(0.5, 0.0, -0.25), (2.0, 0.0, -1.0), (1.0, 0.0, -2.0),
                        (2.0, 0.0, -3.0)])
    report = compare_path_observation(trace, path_case(path_query=PathQuery(
        kind=QueryKind.CROSSING, quantity=LoadFactor(), target=1.5,
        direction=QueryDirection.INCREASING, segment="whole")))
    assert report.verification_status == "solved_unverified"
    assert len(report.candidates) == 2
    assert report.checks[-1].outcome == "no_unique_match"
    assert report.checks[-1].reference == -1.5
    assert any("no_unique_match" in w for w in report.warnings)
    assert report.query.occurrence is None


def test_declared_occurrence_selects_without_proximity():
    from anf.benchmarks import compare_path_observation
    trace = fake_trace([(0.5, 0.0, -0.25), (2.0, 0.0, -1.0), (1.0, 0.0, -2.0),
                        (2.0, 0.0, -3.0)])
    case = path_case(path_query=PathQuery(
        kind=QueryKind.CROSSING, quantity=LoadFactor(), target=1.5,
        direction=QueryDirection.INCREASING, segment="whole", occurrence=2))
    report = compare_path_observation(trace, case)
    (check,) = report.checks
    assert check.observed == pytest.approx(-2.5)
    assert check.outcome == "fail"


def test_target_outside_the_committed_path_and_step_budget_traces():
    from anf.benchmarks import compare_path_observation
    unreachable = compare_path_observation(
        fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0)]),
        path_case(path_query=PathQuery(kind=QueryKind.CROSSING,
                                       quantity=LoadFactor(), target=99.0)))
    assert unreachable.checks == ()
    assert any("outside_committed_path" in w for w in unreachable.warnings)
    assert unreachable.verification_status == "solved_unverified"
    budget = compare_path_observation(
        fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0)], stopped_by="step_budget"),
        path_case(path_query=PathQuery(kind=QueryKind.CROSSING,
                                       quantity=LoadFactor(), target=99.0)))
    assert budget.solve_status == "solved"
    assert any("outside_committed_path" in w for w in budget.warnings)


def test_non_converged_trace_is_not_run():
    from anf.benchmarks import compare_path_observation
    report = compare_path_observation(
        fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0)], status="non_converged",
                   stopped_by="failure"),
        path_case())
    assert report.solve_status == "numerical_failure"
    assert report.verification_status == "not_run"
    assert report.candidates == ()


def test_boundary_samples_and_plateaus_have_defined_behaviour():
    from anf.benchmarks import extract_path_events
    boundary = fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0), (2.0, 0.0, -2.0)])
    candidates, warnings = extract_path_events(
        boundary, PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(),
                            target=1.0))
    assert warnings == ()
    assert len(candidates) == 1
    assert candidates[0].fraction == 0.0
    plateau = fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0), (1.5, 0.0, -2.0),
                          (1.5, 0.0, -3.0), (2.0, 0.0, -4.0)])
    candidates, warnings = extract_path_events(
        plateau, PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(),
                           target=1.5))
    assert len(candidates) == 1
    assert candidates[0].fraction == 0.0
    assert any("unresolved_plateau" in w for w in warnings)


def test_peak_queries_read_the_sampled_extremum():
    from anf.benchmarks import compare_path_observation, extract_path_events
    trace = fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0), (2.0, 0.0, -2.0),
                        (1.5, 0.0, -3.0), (2.5, 0.0, -4.0)])
    candidates, _ = extract_path_events(
        trace, PathQuery(kind=QueryKind.PEAK, quantity=LoadFactor(), turn=1))
    (candidate,) = candidates
    assert candidate.load_factor == pytest.approx(2.0)
    assert candidate.value == pytest.approx(2.0)
    assert candidate.displacement is None
    case = path_case(
        observables=(BenchmarkObservable("d_load_point", "m", "node B", "down",
                                          node="B", component="uy"),
                     BenchmarkObservable("load_factor", "1", "trace", "positive")),
        reference_values=(("d_load_point", -2.0), ("load_factor", 2.0)),
        comparison_thresholds=(("d_load_point", 0.05), ("load_factor", 0.05)),
        path_query=PathQuery(kind=QueryKind.PEAK, quantity=LoadFactor(), turn=1))
    report = compare_path_observation(trace, case)
    assert {check.observable: check.outcome for check in report.checks} == {
        "d_load_point": "pass", "load_factor": "pass"}
    assert any("peak_bracketed_by_steps" in w for w in report.warnings)


def test_node_component_observation_maps_through_the_model():
    from anf.benchmarks import extract_path_events
    query = PathQuery(kind=QueryKind.CROSSING, quantity=NodeDisplacement("B", "uy"),
                      target=-1.5)
    candidates, _ = extract_path_events(
        fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0), (2.0, 0.0, -2.0)]), query)
    (candidate,) = candidates
    assert candidate.load_factor == pytest.approx(1.5)
    assert candidate.value == pytest.approx(-1.5)
    with pytest.raises(ValueError, match="restrained"):
        extract_path_events(fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0)]),
                            PathQuery(kind=QueryKind.CROSSING,
                                      quantity=NodeDisplacement("A", "ux"),
                                      target=0.5))
    with pytest.raises(ValueError, match="declared node"):
        extract_path_events(fake_trace([(0.5, 0.0, -0.5), (1.0, 0.0, -1.0)]),
                            PathQuery(kind=QueryKind.CROSSING,
                                      quantity=NodeDisplacement("Z", "uy"),
                                      target=0.5))


def test_real_trace_feeds_the_extraction():
    trace = follow_equilibrium_path({
        "schema_version": "1.14", "problem_type": "nonlinear_structure",
        "units": {"force": "N", "length": "m", "stress": "Pa"},
        "model": {
            "nodes": {"A": [-1.0, 0.0], "B": [0.0, 1.0], "C": [1.0, 0.0]},
            "members": {"l": {"i": "A", "j": "B", "kind": "truss2d",
                              "young_modulus": 1.0, "area": 1.0e6},
                        "r": {"i": "C", "j": "B", "kind": "truss2d",
                              "young_modulus": 1.0, "area": 1.0e6}},
            "supports": {"A": {"ux": 0.0, "uy": 0.0}, "C": {"ux": 0.0, "uy": 0.0}}},
        "loads": {"nodal": {"B": {"fy": -1000.0}}},
        "analysis": {"control": {"type": "arc_length", "arc_length": 0.02,
                                 "min_arc_length": 1e-4, "max_arc_length": 0.05,
                                 "target_load_factor": 1.0e9}}},
        {"max_steps": 150})
    assert trace.status == "converged"
    assert len(trace.load_factors) > 10
    from anf.benchmarks import _turn_indices
    lambdas = [0.0, *trace.load_factors]
    turns = _turn_indices(lambdas)
    assert turns, "the snap-through trace carries at least one turn"
    for turn in turns:
        neighbours = (lambdas[turn - 1], lambdas[turn + 1])
        assert (lambdas[turn] > max(neighbours)
                or lambdas[turn] < min(neighbours))
    from anf.benchmarks import extract_path_events
    target = 0.5 * lambdas[turns[0]]
    candidates, warnings = extract_path_events(
        trace, PathQuery(kind=QueryKind.CROSSING, quantity=LoadFactor(),
                         target=target), observe=NodeDisplacement("B", "uy"))
    assert warnings == ()
    assert len(candidates) >= 1
    assert all(0.0 <= c.fraction <= 1.0 for c in candidates)
    assert candidates[0].load_factor == pytest.approx(target)
    assert all(np.isfinite(c.displacement) for c in candidates)


def test_four_outcomes_walkthrough_needs_no_plot():
    from anf.benchmarks import compare_path_observation, compare_spectrum
    complete = compare_spectrum(modal_result([9.9, 19.8, 20.2, 30.05]),
                                spectrum_case())
    assert complete.solve_status == "solved"
    assert all(check.outcome == "pass" for check in complete.checks)
    missing = compare_spectrum(modal_result([9.9, 19.8, 20.2]),
                               spectrum_case())
    assert missing.checks == ()
    assert "spectrum_truncated" in "".join(missing.warnings) or \
        "cluster_membership_incomplete" in "".join(missing.warnings)
    ambiguous = compare_path_observation(
        fake_trace([(0.5, 0.0, -0.5), (2.0, 0.0, -1.0), (1.0, 0.0, -2.0),
                    (2.0, 0.0, -3.0)]), path_case(path_query=PathQuery(
            kind=QueryKind.CROSSING, quantity=LoadFactor(), target=1.5,
            direction=QueryDirection.INCREASING, segment="whole")))
    assert ambiguous.checks[-1].outcome == "no_unique_match"
    assert len(ambiguous.candidates) == 2
    assert ambiguous.verification_status == "solved_unverified"
    selected = compare_path_observation(
        fake_trace([(0.5, 0.0, -0.5), (2.0, 0.0, -1.0), (1.0, 0.0, -2.0),
                    (2.0, 0.0, -3.0)]),
        path_case(path_query=PathQuery(
            kind=QueryKind.CROSSING, quantity=LoadFactor(), target=1.5,
            direction=QueryDirection.INCREASING, segment="whole", occurrence=2)))
    assert selected.checks[0].outcome in ("pass", "fail")
    assert selected.checks[0].observed == pytest.approx(-2.5)


# ------------------------------------------------------ registered cases (D35)

def fv2_document(elements=16):
    ends = [(0, 5), (1.4645, 1.4645), (5, 0), (8.533, 1.4645),
            (10, 5), (8.533, 8.533), (5, 10), (1.4645, 8.533)]
    members = {}
    for arm, (x, y) in enumerate(ends):
        members[f"arm{arm}"] = {
            "kind": "frame2d", "i": "O", "j": f"E{arm}",
            "young_modulus": 200e9, "area": 0.125 ** 2,
            "second_moment": 0.125 ** 4 / 12, "density": 8000.0,
            "elements": elements}
    nodes = {"O": [5, 5]}
    nodes.update({f"E{arm}": [x, y] for arm, (x, y) in enumerate(ends)})
    return {"schema_version": "1.4", "problem_type": "planar_structure",
            "units": {"length": "m", "force": "N", "stress": "Pa"},
            "model": {"nodes": nodes, "members": members,
                      "supports": {f"E{arm}": {"ux": 0.0, "uy": 0.0}
                                   for arm in range(8)}},
            "loads": {}, "analysis": {"type": "modal", "modes": 16}}


def nl7_document(counts=(8, 2, 6)):
    column, short, rest = counts
    nodes, names = {}, []
    for k in range(column + 1):
        nodes[f"c{k}"] = [0.0, 1.2 * k / column]
        names.append(f"c{k}")
    for k in range(1, short + 1):
        nodes[f"s{k}"] = [0.24 * k / short, 1.2]
        names.append(f"s{k}")
    for k in range(1, rest + 1):
        nodes[f"r{k}"] = [0.24 + 0.96 * k / rest, 1.2]
        names.append(f"r{k}")
    members = {f"m{i}": {"i": a, "j": b, "kind": "frame2d",
                          "young_modulus": 71.74e9, "area": 6e-4,
                          "second_moment": 2e-8}
               for i, (a, b) in enumerate(zip(names, names[1:]))}
    return {"schema_version": "1.14", "problem_type": "nonlinear_structure",
            "units": {"length": "m", "force": "N", "stress": "Pa"},
            "model": {"nodes": nodes, "members": members,
                      "supports": {"c0": {"ux": 0.0, "uy": 0.0},
                                   f"r{rest}": {"ux": 0.0, "uy": 0.0}}},
            "loads": {"nodal": {f"s{short}": {"fy": -996.388888888889}}},
            "analysis": {"control": {
                "type": "arc_length", "arc_length": 0.4,
                "min_arc_length": 0.00625, "max_arc_length": 0.4,
                "target_load_factor": 32.0, "max_steps": 2500}}}


def test_fv2_registered_case_verifies_against_the_closed_form():
    pytest.importorskip("scipy.linalg")
    from anf.application import run_modal
    from anf.benchmarks import compare_spectrum
    case = BENCHMARK_REGISTRY["nafems.p18-tnsb-r3.fv2.v1"]
    result = run_modal(fv2_document(), {"count": 16})
    assert not result.truncated
    report = compare_spectrum(result, case)
    assert report.case is case
    assert len(report.checks) == 4
    assert {check.outcome for check in report.checks} == {"pass"}
    assert report.verification_status == "verification_passed"
    errors = [round(check.error, 6) for check in report.checks]
    assert errors[0] < 0.0005 and errors[2] < 0.0005
    assert errors[1] < 0.002 and errors[3] < 0.006
    assert any("cluster2: multiplicity=7" in w for w in report.warnings)
    assert any("mode_shapes_unchecked" in w for w in report.warnings)
    restored = BenchmarkReport.from_json(report.to_json())
    assert restored == report


def test_nl7_registered_cases_read_the_declared_branches():
    from anf.benchmarks import compare_path_observation
    from anf.nonlinear import follow_equilibrium_path
    result = follow_equilibrium_path(nl7_document())
    assert result.status == "converged"
    assert result.stopped_by == "load_factor"
    turn1 = compare_path_observation(result, BENCHMARK_REGISTRY[
        "nafems.nnb-r1.nl7.turn1-d.v1"])
    (check,) = turn1.checks
    assert check.observed == pytest.approx(-0.492951, abs=1e-4)
    assert check.outcome == "pass"
    assert turn1.verification_status == "verification_passed"
    assert len(turn1.candidates) == 1
    assert turn1.candidates[0].direction is QueryDirection.DECREASING
    rise2 = compare_path_observation(result, BENCHMARK_REGISTRY[
        "nafems.nnb-r1.nl7.rise2-d.v1"])
    (check,) = rise2.checks
    assert check.observed == pytest.approx(-0.936964, abs=1e-4)
    assert check.outcome == "pass"
    assert rise2.candidates[0].direction is QueryDirection.INCREASING
    assert rise2.verification_status == "verification_passed"
    assert BenchmarkReport.from_json(turn1.to_json()) == turn1


def test_nl7_registered_case_is_eligible_under_its_rounding_budget():
    from anf.benchmarks import validate_case_references
    for case_id in ("nafems.nnb-r1.nl7.turn1-d.v1",
                    "nafems.nnb-r1.nl7.rise2-d.v1"):
        case = BENCHMARK_REGISTRY[case_id]
        assert validate_case_references(case) is case
        assert not case.diagnostic


def test_fv2_closed_form_is_derived_not_transcribed():
    import math
    scale = math.sqrt(200e9 * (0.125 ** 4 / 12) / (8000.0 * 0.125 ** 2))
    scale /= 2 * math.pi * 25.0
    roots = (math.pi ** 2, 3.926602313047807 ** 2,
             (2 * math.pi) ** 2, 7.068582745628733 ** 2)
    derived = [round(root * scale, 6) for root in roots]
    case = BENCHMARK_REGISTRY["nafems.p18-tnsb-r3.fv2.v1"]
    registered = [cluster[0] for cluster in case.reference_spectrum]
    assert registered == sorted(set(registered))
    for value in registered:
        assert value in derived
    published = [11.336, 17.709, 45.345, 57.390]
    for value, reference in zip(sorted(set(registered)), published):
        assert abs(value - reference) / reference < 3e-5
