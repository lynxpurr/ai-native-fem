"""ANF-022 ROM layer battery (design D37-9).

Covers: dataset determinism and the stable-field digest, the split
rederivation test (folds recomputed from the manifest rule must match
sample by sample and the rule carries no randomness), fit discipline
(failed samples excluded, rank minimal on the validation fold, training
projection monotone in the rank), the verdict precedence and box semantics
(including NaN and inf), the zero-load and energy-floor branches, the
vocabulary isolation from the verification four states, and the report
JSON round trip. The teacher is the released plate solver itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from anf import Plate
from anf.plate import PlateResult, solve_plate
from anf.rom import (DEFAULT_SPLIT_PATTERN, ENERGY_FLOOR, PLATE_MITC4_HSS_V1,
                     VERDICTS, GridSpec, ProjectionReport, assign_folds,
                     evaluate_rom, field_digest, fit_pod, generate_dataset)

SPEC = GridSpec(family=PLATE_MITC4_HSS_V1,
                thickness=(0.02, 0.05, 0.1, 0.2),
                poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0), mesh=(8, 8))


def plate(t=0.03, nu=0.3, lx=1.0, q=1000.0, mesh=(8, 8)) -> PlateResult:
    nx, ny = mesh
    return solve_plate(Plate(lx, 1.0, t, 70e9, nu, nx=nx, ny=ny,
                             support="hard_simply_supported",
                             formulation="mitc4_rectangle"), pressure=q)


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(SPEC)


@pytest.fixture(scope="module")
def fitted(dataset):
    return fit_pod(dataset)


def test_family_gate_rejects_unknown_families():
    with pytest.raises(ValueError, match="unsupported_model_family"):
        GridSpec(family="solid_hex8.v1", thickness=(0.1,), poisson_ratio=(0.3,),
                 length_x=(1.0,))


def test_grid_spec_validates_and_round_trips():
    with pytest.raises(ValueError, match="ascending"):
        GridSpec(family=PLATE_MITC4_HSS_V1, thickness=(0.2, 0.1),
                 poisson_ratio=(0.3,), length_x=(1.0,))
    with pytest.raises(ValueError, match="pressure"):
        GridSpec(family=PLATE_MITC4_HSS_V1, thickness=(0.1,), poisson_ratio=(0.3,),
                 length_x=(1.0,), pressure=0.0)
    clone = GridSpec.from_json(SPEC.to_json())
    assert clone == SPEC
    assert SPEC.box["length_x"] == (0.9, 1.0)


def test_dataset_records_every_sample_with_folds_and_digest(dataset):
    manifest = dataset.manifest
    assert len(manifest.samples) == 4 * 2 * 2
    folds = manifest.sample_folds()
    assert set(folds) == {"train", "validation", "test"}
    assert dataset.snapshots.shape == (16, 81)
    assert all(s.solve_status == "solved" for s in manifest.samples)
    assert all(s.field_digest == field_digest(row)
               for s, row in zip(manifest.samples, dataset.snapshots))
    assert manifest.dataset_digest == manifest.compute_digest()


def test_regeneration_reproduces_the_stable_digest(dataset):
    again = generate_dataset(SPEC)
    assert again.manifest.dataset_digest == dataset.manifest.dataset_digest
    assert np.array_equal(again.snapshots, dataset.snapshots)


def test_split_rule_rederives_sample_by_sample(dataset):
    manifest = dataset.manifest
    parameters = [dict(s.parameters) for s in manifest.samples]
    assert "random" not in repr(manifest.split_rule)
    assert assign_folds(parameters, manifest.split_rule) == manifest.sample_folds()
    rule = {"strategy": "sorted_round_robin",
            "sort_key": ["thickness", "poisson_ratio", "length_x"],
            "pattern": list(DEFAULT_SPLIT_PATTERN)}
    folds = assign_folds(parameters, rule)
    assert folds.count("test") >= 1 and folds.count("validation") >= 1


def test_failed_samples_are_kept_and_never_fitted():
    # poisson 0.6 passes GridSpec (positive finite) but Plate rejects it
    # (must be < 0.5), so exactly that sample fails at the teacher gate.
    spec = GridSpec(family=PLATE_MITC4_HSS_V1, thickness=(0.02,),
                    poisson_ratio=(0.3, 0.6), length_x=(1.0,), mesh=(4, 4))
    data = generate_dataset(spec)
    statuses = [s.solve_status for s in data.manifest.samples]
    assert statuses == ["solved", "failed"]  # sorted order puts nu=0.3 first
    failed = data.manifest.samples[1]
    assert failed.failure_code == "ValueError" and failed.fold in ("train", "validation", "test")
    assert not data.solved_mask[1]


def test_fit_pod_selects_the_minimal_validation_rank(fitted):
    errors = dict(fitted.validation_errors)
    assert errors[fitted.rank] <= fitted.threshold
    assert all(errors[r] > fitted.threshold for r in range(1, fitted.rank))
    assert fitted.refit_scope == "train+validation"
    assert np.allclose(fitted.components @ fitted.components.T, np.eye(fitted.rank), atol=1e-12)


def test_training_projection_error_is_monotone_in_rank(dataset, fitted):
    folds = dataset.manifest.sample_folds()
    refit = dataset.snapshots[[i for i, ok in enumerate(dataset.solved_mask)
                               if ok and folds[i] != "test"]]
    centered = refit - fitted.mean
    basis, _, _ = np.linalg.svd(centered.T, full_matrices=False)
    worst = []
    for rank in range(1, fitted.rank + 2):
        projection = basis[:, :rank] @ (basis[:, :rank].T @ centered.T)
        worst.append(float(np.linalg.norm(centered - projection.T)))
    assert all(b <= a + 1e-12 for a, b in zip(worst, worst[1:]))


def test_evaluate_rom_reconstructs_inside_the_box(fitted, dataset):
    result = plate()
    report = evaluate_rom(fitted, dataset.manifest, pressure=1000.0,
                          parameters={"thickness": 0.03, "poisson_ratio": 0.3,
                                      "length_x": 1.0}, result=result)
    assert report.verdict == "reconstructed"
    assert report.pointwise_error < 1e-4
    assert report.energy_metric == "relative" and report.energy_error < 1e-6
    assert ProjectionReport.from_json(report.to_json()) == report


@pytest.mark.parametrize("parameters, reason", [
    ({"thickness": 0.03, "poisson_ratio": 0.3, "length_x": 1.4}, "outside_box:length_x"),
    ({"thickness": 0.03, "poisson_ratio": 0.3, "length_x": float("nan")}, "non_finite_parameter:length_x"),
    ({"thickness": float("inf"), "poisson_ratio": 0.3, "length_x": 1.0}, "non_finite_parameter:thickness"),
])
def test_outside_domain_is_prior_and_decidable_from_the_payload(fitted, dataset, parameters, reason):
    report = evaluate_rom(fitted, dataset.manifest, pressure=1000.0,
                          parameters=parameters, result=plate())
    assert report.verdict == "outside_domain" and report.reasons == (reason,)
    assert report.pointwise_error is None and report.energy_error is None


def test_not_fit_without_a_manifest_or_with_a_foreign_dataset(fitted, dataset):
    result = plate()
    assert evaluate_rom(fitted, None, pressure=1000.0, parameters={}, result=result).reasons \
        == ("manifest_required",)
    other = generate_dataset(GridSpec(family=PLATE_MITC4_HSS_V1, thickness=(0.02,),
                                      poisson_ratio=(0.3,), length_x=(1.0,), mesh=(4, 4)))
    report = evaluate_rom(fitted, other.manifest, pressure=1000.0,
                          parameters={"thickness": 0.03, "poisson_ratio": 0.3,
                                      "length_x": 1.0}, result=result)
    assert report.verdict == "not_fit" and report.reasons == ("dataset_mismatch",)


def test_zero_load_reports_absolute_residual_and_not_applicable(fitted, dataset):
    zero = plate(q=0.0)
    report = evaluate_rom(fitted, dataset.manifest, pressure=0.0,
                          parameters={"thickness": 0.03, "poisson_ratio": 0.3,
                                      "length_x": 1.0}, result=zero)
    assert report.verdict == "reconstructed"
    assert report.field_metric == "not_applicable" and report.pointwise_error is None
    assert report.absolute_residual >= 0.0
    assert report.energy_metric == "not_applicable" and report.energy_error is None


def test_energy_floor_switches_to_scaled_absolute(fitted, dataset):
    tiny = plate(q=1e-12)  # strain energy ~1e-27 << ENERGY_FLOOR
    report = evaluate_rom(fitted, dataset.manifest, pressure=1e-12,
                          parameters={"thickness": 0.03, "poisson_ratio": 0.3,
                                      "length_x": 1.0}, result=tiny)
    assert report.verdict == "reconstructed"
    assert report.energy_metric == "scaled_absolute"
    assert report.energy_error == pytest.approx(
        abs(report.energy_rom - report.energy_fem) / ENERGY_FLOOR, rel=1e-9)


def test_vocabulary_stays_outside_the_verification_states():
    verification = {"verification_passed", "verification_failed",
                    "solved_unverified", "not_run"}
    assert set(VERDICTS).isdisjoint(verification)
    assert {"relative", "scaled_absolute", "not_applicable"}.isdisjoint(verification)


def test_snapshot_dimension_mismatch_raises(fitted, dataset):
    coarse = plate(mesh=(4, 4))
    with pytest.raises(ValueError, match="dimension"):
        evaluate_rom(fitted, dataset.manifest, pressure=1000.0,
                     parameters={"thickness": 0.03, "poisson_ratio": 0.3,
                                 "length_x": 1.0}, result=coarse)


def test_generation_script_writes_a_reproducible_manifest(tmp_path, capsys):
    import runpy

    script = ROOT / "scripts/data_generation/generate_plate_dataset.py"
    if not script.exists():
        pytest.skip("the generation script ships in the sdist only")
    argv = sys.argv
    try:
        for arguments in (["generate_plate_dataset.py", str(tmp_path / "run1"),
                           "--grid", "small", "--fit"],
                          ["generate_plate_dataset.py", str(tmp_path / "run2"),
                           "--grid", "small"]):
            sys.argv = arguments
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(str(script), run_name="__main__")
            assert exit_info.value.code == 0
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "dataset:" in out and "digest:" in out
    first = next(iter((tmp_path / "run1").glob("*.json")))
    second = next(iter((tmp_path / "run2").glob("*.json")))
    manifest_a = json.loads(first.read_text(encoding="utf-8"))
    manifest_b = json.loads(second.read_text(encoding="utf-8"))
    assert manifest_a["dataset_digest"] == manifest_b["dataset_digest"]
    assert {s["fold"] for s in manifest_a["samples"]} == {"train", "validation", "test"}
    assert all(s["solve_status"] == "solved" for s in manifest_a["samples"])
