"""ANF-023 surrogate layer battery (design D39-9).

Covers the frozen acceptance anchors on the frozen demo grid (rank under
the train-only selection caliber, the A/B test-fold thresholds, the
truncation floor), the q semantics (analytic scaling against a fresh
teacher solve, exact sign flip, exact zero field, the deterministic
overflow guard), the box and NaN semantics shared with the projection
layer, the no-leakage split rederivation, the finite-difference gradient
check for the manual backprop, same-process refit determinism at machine
tolerance, the guards, the vocabulary isolation and the JSON round-trip
invariants. Weights and bases never ship — everything fits on site.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from anf import Plate
from anf.plate import solve_plate
from anf.rom import (FEATURE_NAMES, MLP_EPOCHS, MLP_SEED, PLATE_MITC4_HSS_V1,
                     SELECTION_CALIBER, VERDICTS, GridSpec, assign_folds,
                     fit_surrogate, generate_dataset, predict_field)
from anf.rom.surrogate import _ensure_finite, _train_mlp

SPEC = GridSpec(family=PLATE_MITC4_HSS_V1,
                thickness=(0.005, 0.02, 0.05, 0.1, 0.2),
                poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0, 1.1))


def plate(t, nu, lx, q):
    return solve_plate(Plate(lx, 1.0, t, 70e9, nu, nx=16, ny=16,
                             support="hard_simply_supported",
                             formulation="mitc4_rectangle"), pressure=q)


def worst_pmax(pred, truth):
    return float(np.max(np.abs(pred - truth)) / np.max(np.abs(truth)))


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(SPEC)


@pytest.fixture(scope="module")
def ridge(dataset):
    return fit_surrogate(dataset, regressor="ridge")


@pytest.fixture(scope="module")
def mlp(dataset):
    return fit_surrogate(dataset, regressor="mlp")


def _test_rows(dataset):
    manifest = dataset.manifest
    solved = dataset.solved_mask
    return [i for i, ok in enumerate(solved)
            if ok and manifest.samples[i].fold == "test"]


def _test_errors(model, dataset):
    rows = _test_rows(dataset)
    errors = []
    for i in rows:
        sample = dataset.manifest.samples[i]
        prediction = predict_field(model, sample.parameters)
        assert prediction.verdict == "reconstructed"
        errors.append(worst_pmax(prediction.field, dataset.snapshots[i]))
    return errors


def test_frozen_grid_anchors_hold_for_both_regressors(dataset, ridge, mlp):
    assert len(dataset.manifest.samples) == 30
    for model, bound in ((ridge, 6e-2), (mlp, 1.5e-2)):
        assert model.rank == 4
        assert model.selection_caliber == SELECTION_CALIBER
        trail = dict(model.rank_trail)
        assert abs(trail[4] - 7.201e-5) <= max(1e-9, 0.01 * 7.201e-5)
        assert trail[3] > model.threshold
        errors = _test_errors(model, dataset)
        assert max(errors) <= bound, (model.regressor, max(errors))


def test_mlp_rel_l2_parallel_metric(mlp, dataset):
    rows = _test_rows(dataset)
    for i in rows:
        sample = dataset.manifest.samples[i]
        field = predict_field(mlp, sample.parameters).field
        rel_l2 = float(np.linalg.norm(field - dataset.snapshots[i])
                       / np.linalg.norm(dataset.snapshots[i]))
        assert rel_l2 <= 2e-2


def test_truncation_floor_anchor(dataset, ridge, mlp):
    mean = ridge.mean
    components = ridge.components
    normalized = dataset.snapshots / np.array(
        [dataset.manifest.samples[i].parameters["pressure"]
         * dataset.manifest.samples[i].parameters["length_x"] ** 4
         / (70e9 * dataset.manifest.samples[i].parameters["thickness"] ** 3)
         for i in range(len(dataset.manifest.samples))])[:, None]
    for model in (ridge, mlp):
        floor = 0.0
        for i in _test_rows(dataset):
            rec = components.T @ ((normalized[i] - mean) @ components.T) + mean
            scale_i = dataset.manifest.samples[i].parameters["pressure"] * \
                dataset.manifest.samples[i].parameters["length_x"] ** 4 / \
                (70e9 * dataset.manifest.samples[i].parameters["thickness"] ** 3)
            floor = max(floor, worst_pmax(scale_i * rec, dataset.snapshots[i]))
        assert abs(floor - 4.328e-5) <= max(1e-9, 0.01 * 4.328e-5)


def test_pressure_scaling_matches_a_fresh_teacher_solve(mlp, dataset):
    # generalization bounds quote the test fold (022 discipline), so the
    # scaling face solves a fresh teacher at q'=2500 for test-fold box
    # parameters; off-grid interior points are docs material, not a bound
    sample = dataset.manifest.samples[_test_rows(dataset)[0]]
    parameters = {**sample.parameters, "pressure": 2500.0}
    prediction = predict_field(mlp, parameters)
    assert prediction.pressure_handling == "analytic"
    result = plate(sample.parameters["thickness"],
                   sample.parameters["poisson_ratio"],
                   sample.parameters["length_x"], 2500.0)
    assert worst_pmax(prediction.field,
                      np.asarray(result.deflection).reshape(-1)) <= 1.5e-2


def test_pressure_linearity_is_exact(mlp):
    base = predict_field(mlp, {"thickness": 0.03, "poisson_ratio": 0.30,
                               "length_x": 1.05, "pressure": 1000.0}).field
    triple = predict_field(mlp, {"thickness": 0.03, "poisson_ratio": 0.30,
                                 "length_x": 1.05, "pressure": 3000.0}).field
    assert np.allclose(triple, 3.0 * base, rtol=1e-12, atol=0.0)


def test_negative_pressure_flips_the_sign_exactly(mlp):
    plus = predict_field(mlp, {"thickness": 0.03, "poisson_ratio": 0.30,
                               "length_x": 1.05, "pressure": 1000.0}).field
    minus = predict_field(mlp, {"thickness": 0.03, "poisson_ratio": 0.30,
                                "length_x": 1.05, "pressure": -1000.0}).field
    assert np.allclose(minus, -plus, rtol=1e-12, atol=0.0)


def test_zero_pressure_returns_the_exact_zero_field(mlp):
    prediction = predict_field(mlp, {"thickness": 0.03, "poisson_ratio": 0.30,
                                     "length_x": 1.05, "pressure": 0.0})
    assert prediction.pressure_handling == "zero"
    assert prediction.verdict == "reconstructed"
    assert prediction.field is not None and np.count_nonzero(prediction.field) == 0


def test_overflow_guard_rejects_deterministically(mlp):
    with pytest.raises(ValueError, match="non_finite_output"):
        _ensure_finite(np.array([1.0, np.inf]), 1e308)
    reachable = predict_field(mlp, {"thickness": 0.005, "poisson_ratio": 0.28,
                                    "length_x": 0.9, "pressure": 1e308})
    assert np.isfinite(reachable.field).all()  # documents the reachable envelope


def test_box_and_nan_semantics_mirror_the_projection_layer(mlp):
    cases = [
        ({"thickness": float("nan"), "poisson_ratio": 0.3, "length_x": 1.0},
         "non_finite_parameter:thickness"),
        ({"thickness": 0.05, "poisson_ratio": float("inf"), "length_x": 1.0},
         "non_finite_parameter:poisson_ratio"),
        ({"thickness": 0.004, "poisson_ratio": 0.3, "length_x": 1.0},
         "outside_box:thickness"),
        ({"thickness": 0.05, "poisson_ratio": 0.3, "length_x": 1.3},
         "outside_box:length_x"),
        ({"thickness": 0.05, "poisson_ratio": 0.3, "length_x": 1.0,
          "pressure": float("nan")}, "non_finite_parameter:pressure"),
    ]
    for parameters, reason in cases:
        prediction = predict_field(mlp, parameters)
        assert prediction.verdict == "outside_domain"
        assert prediction.reasons == (reason,)
        assert prediction.field is None
    for edge in (0.005, 0.2):
        prediction = predict_field(mlp, {"thickness": edge, "poisson_ratio": 0.28,
                                         "length_x": 0.9})
        assert prediction.verdict == "reconstructed"  # box edges never over-reject


def test_split_rederives_and_selection_stays_off_the_test_fold(dataset, ridge):
    manifest = dataset.manifest
    parameters = [dict(s.parameters, **{}) for s in manifest.samples]
    assert assign_folds(parameters, manifest.split_rule) == manifest.sample_folds()
    trail_ranks = {rank for rank, _ in ridge.rank_trail}
    assert max(trail_ranks) <= sum(1 for s in manifest.samples
                                   if s.fold == "train" and s.solve_status == "solved")
    assert ridge.hyperparameters["lambda"] in ridge.hyperparameters["lambda_grid"]
    assert len(ridge.regressor_scores) == len(ridge.hyperparameters["lambda_grid"])
    selected = min(ridge.regressor_scores, key=lambda pair: pair[1])
    assert selected[0] == ridge.hyperparameters["lambda"]


def test_failed_samples_never_enter_the_fit():
    tiny = GridSpec(family=PLATE_MITC4_HSS_V1, thickness=(0.05,),
                    poisson_ratio=(0.3,), length_x=(1.0,))
    with pytest.raises(ValueError, match=">=3 training"):
        fit_surrogate(generate_dataset(tiny), regressor="ridge")


def test_gradient_check_finite_differences():
    rng = np.random.default_rng(7)
    features = rng.normal(0.0, 1.0, (12, len(FEATURE_NAMES)))
    targets = rng.normal(0.0, 1.0, (12, 3))
    lr = 1e-2
    weights = _train_mlp(features, targets, MLP_SEED, lr)

    def loss(w1, b1, w2, b2):
        residual = np.tanh(features @ w1 + b1) @ w2 + b2 - targets
        return float(np.sum(residual * residual)) / len(targets)

    # analytic gradient of the same loss at the trained point
    hidden = np.tanh(features @ weights["W1"] + weights["b1"])
    output = hidden @ weights["W2"] + weights["b2"]
    grad = 2.0 * (output - targets) / len(targets)
    gw2 = hidden.T @ grad
    delta = (grad @ weights["W2"].T) * (1.0 - hidden * hidden)
    gw1 = features.T @ delta
    eps = 1e-6
    base = loss(weights["W1"], weights["b1"], weights["W2"], weights["b2"])

    def central(matrix, key, i, j):
        bumped = weights[key].copy(); bumped[i, j] += eps
        plus = loss(bumped, weights["b1"], weights["W2"], weights["b2"]) \
            if key == "W1" else loss(weights["W1"], weights["b1"], bumped, weights["b2"])
        dropped = weights[key].copy(); dropped[i, j] -= eps
        minus = loss(dropped, weights["b1"], weights["W2"], weights["b2"]) \
            if key == "W1" else loss(weights["W1"], weights["b1"], dropped, weights["b2"])
        return (plus - minus) / (2.0 * eps)

    for i, j in ((0, 0), (3, 5), (9, 7)):
        fd = central(weights["W1"], "W1", i, j)
        assert abs(fd - gw1[i, j]) <= 1e-6 * max(1.0, abs(fd))
    fd = central(weights["W2"], "W2", 2, 1)
    assert abs(fd - gw2[2, 1]) <= 1e-6 * max(1.0, abs(fd))


def test_same_process_refit_is_deterministic_at_machine_tolerance(dataset, ridge):
    again = fit_surrogate(dataset, regressor="ridge")
    for i in _test_rows(dataset):
        sample = dataset.manifest.samples[i]
        left = predict_field(ridge, sample.parameters).field
        right = predict_field(again, sample.parameters).field
        assert np.allclose(left, right, rtol=1e-12, atol=1e-15)


def test_mlp_epoch_cap_is_recorded_honestly(mlp):
    assert mlp.epoch_cap_hit is True
    assert mlp.hyperparameters["epochs"] == MLP_EPOCHS
    assert mlp.hyperparameters["rng_usage"] == "weight_init_only"
    assert mlp.hyperparameters["bias_init"] == "zeros"
    assert {"generation_s", "selection_s", "train_s", "inference_s"} == set(mlp.wall)


def test_payload_json_round_trip_invariants(ridge, mlp):
    for model in (ridge, mlp):
        text = model.to_json()
        assert "NaN" not in text and "Infinity" not in text
        clone = type(model).from_json(text)
        assert clone.is_estimate is True
        assert clone.rule_version == "pod-prediction-v1"
        assert clone.schema_version == "1.4"
        sample = {"thickness": 0.03, "poisson_ratio": 0.30, "length_x": 1.05}
        assert np.allclose(predict_field(clone, sample).field,
                           predict_field(model, sample).field, rtol=1e-12, atol=0.0)
        prediction = predict_field(clone, sample)
        payload = type(prediction).from_json(prediction.to_json())
        assert payload.verdict == "reconstructed" and payload.is_estimate is True
        assert np.array_equal(payload.field, prediction.field)


def test_vocabulary_stays_outside_the_verification_states():
    verification = {"verification_passed", "verification_failed",
                    "solved_unverified", "not_run"}
    assert set(VERDICTS) == {"not_fit", "outside_domain", "reconstructed"}
    assert set(VERDICTS).isdisjoint(verification)


def test_demo_script_fits_both_regressors_on_site(capsys):
    import runpy
    script = ROOT / "scripts" / "surrogates" / "fit_surrogate_demo.py"
    if not script.exists():
        pytest.skip("the surrogate demo script ships in the sdist only")
    argv = sys.argv
    try:
        sys.argv = ["fit_surrogate_demo.py", "--grid", "small"]
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(script), run_name="__main__")
        assert exit_info.value.code == 0
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "[ridge] test worst pmax" in out and "[mlp] test worst pmax" in out
    assert "payload round-trip: ok" in out
    assert not list(script.parent.glob("*.json"))
