"""Predictive POD surrogates on the frozen teacher contracts (ANF-023 D39).

The amplitude scale s = q * lx^4 / (E * t^3) removes the bending-range
structure from the snapshots before the SVD (the raw-snapshot variant fails
by three orders of magnitude — research record probe2/probe3, archived), so
the coefficients become learnable and two numpy-only regressors compete on
them: a fixed-dictionary ridge (baseline A) and a small manual-backprop MLP
(baseline B, POD-NN style). The rank is selected on the validation fold in
physical space with a train-only selection SVD (the shipped ``fit_pod``
caliber); the final basis refits on train+validation; the test fold is never
touched by any selection. Pressure is never a learned axis: linear statics
makes w proportional to q exactly, so other pressures go through the scale
analytically (D39-2), q = 0 returns the exact zero field and a finite q
whose prediction overflows is rejected deterministically.

The verdict vocabulary is shared with the projection layer
(``not_fit`` > ``outside_domain`` > ``reconstructed``) but this payload
family is versioned separately (``pod-prediction-v1``) and every payload
carries ``is_estimate: True``: a prediction never impersonates a verified
solution. Weights and bases are never distributed — everything refits on
site (D39-8).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .dataset import _FAMILY_SPECS, DatasetManifest, GeneratedDataset
from .evaluate import VERDICTS, _inside_box
from .pod import DEFAULT_THRESHOLD

RULE_VERSION = "pod-prediction-v1"
SCHEMA_VERSION = "1.4"
SCALE_RULE = "q * lx^4 / (E * t^3), E from the family spec (D37-3)"
SELECTION_CALIBER = "train_only_svd_physical_validation"

FEATURE_NAMES = ("bias", "log_t", "nu", "lx", "log_t2", "nu2", "lx2",
                 "log_t_nu", "log_t_lx", "nu_lx")
RIDGE_LAMBDAS = tuple(10.0 ** k for k in range(-8, 3))
MLP_HIDDEN = 8
MLP_EPOCHS = 20000
MLP_MOMENTUM = 0.9
MLP_LR_GRID = (1e-2, 3e-2, 1e-1)
MLP_SEED = 0


def _feature_row(t: float, nu: float, lx: float) -> np.ndarray:
    lt = np.log(t)
    return np.array([1.0, lt, nu, lx, lt * lt, nu * nu, lx * lx,
                     lt * nu, lt * lx, nu * lx])


def _scale(params: dict[str, float], young_modulus: float) -> float:
    return (params["pressure"] * params["length_x"] ** 4
            / (young_modulus * params["thickness"] ** 3))


def _worst_pmax(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.max(np.abs(pred - truth)) / np.max(np.abs(truth)))


def _train_mlp(features: np.ndarray, targets: np.ndarray, seed: int,
               lr: float) -> dict[str, np.ndarray]:
    """Full-batch gradient descent with momentum; manual backprop.

    Deterministic given (features, targets, seed, lr): the RNG seeds the
    weight initialization only (rng_usage frozen), biases start at zero,
    and a non-finite training state is a deterministic failure.
    """
    rng = np.random.default_rng(seed)
    n_in, n_out = features.shape[1], targets.shape[1]
    w1 = rng.normal(0.0, 1.0 / np.sqrt(n_in), (n_in, MLP_HIDDEN))
    b1 = np.zeros(MLP_HIDDEN)
    w2 = rng.normal(0.0, 1.0 / np.sqrt(MLP_HIDDEN), (MLP_HIDDEN, n_out))
    b2 = np.zeros(n_out)
    vw1 = np.zeros_like(w1); vb1 = np.zeros_like(b1)
    vw2 = np.zeros_like(w2); vb2 = np.zeros_like(b2)
    for _ in range(MLP_EPOCHS):
        hidden = np.tanh(features @ w1 + b1)
        output = hidden @ w2 + b2
        grad = 2.0 * (output - targets) / len(targets)
        gw2 = hidden.T @ grad; gb2 = grad.sum(axis=0)
        delta = (grad @ w2.T) * (1.0 - hidden * hidden)
        gw1 = features.T @ delta; gb1 = delta.sum(axis=0)
        if not (np.isfinite(gw1).all() and np.isfinite(gw2).all()):
            raise ValueError("mlp_training_diverged: non-finite gradient")
        vw1 = MLP_MOMENTUM * vw1 - lr * gw1; w1 += vw1
        vb1 = MLP_MOMENTUM * vb1 - lr * gb1; b1 += vb1
        vw2 = MLP_MOMENTUM * vw2 - lr * gw2; w2 += vw2
        vb2 = MLP_MOMENTUM * vb2 - lr * gb2; b2 += vb2
    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def _mlp_forward(weights: dict[str, np.ndarray], row: np.ndarray) -> np.ndarray:
    hidden = np.tanh(row @ weights["W1"] + weights["b1"])
    return hidden @ weights["W2"] + weights["b2"]


def _ensure_finite(field: np.ndarray, pressure: float) -> None:
    if not np.isfinite(field).all():
        raise ValueError(
            f"non_finite_output: the finite pressure {pressure!r} scales the "
            "prediction beyond the floating-point range; reject or clamp the "
            "request at the caller")


@dataclass(frozen=True)
class SurrogateModel:
    """A fitted predictive POD surrogate; JSON round-trips exactly."""

    dataset_id: str
    dataset_digest: str
    family: str
    box: dict[str, tuple[float, float]]
    rank: int
    threshold: float
    scale_rule: str
    feature_names: tuple[str, ...]
    selection_caliber: str
    regressor: str  # "ridge" | "mlp"
    hyperparameters: dict
    standardization: dict | None  # mlp only; ridge fits raw features (probe3)
    mean: np.ndarray  # normalized-space mean of the train+validation refit
    components: np.ndarray  # (rank, field_dim), orthonormal rows
    rank_trail: tuple[tuple[int, float], ...]
    regressor_scores: tuple[tuple[float, float], ...]
    weights: dict
    wall: dict[str, float]
    epoch_cap_hit: bool
    environment: dict[str, str]
    is_estimate: bool = True
    rule_version: str = RULE_VERSION
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if self.regressor not in ("ridge", "mlp"):
            raise ValueError("regressor must be ridge or mlp")
        if not self.is_estimate:
            raise ValueError("a surrogate payload is always an estimate")

    def to_json(self) -> str:
        def plain(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, tuple):
                return [plain(v) for v in value]
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            return value
        return json.dumps(plain(self.__dict__), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "SurrogateModel":
        data = json.loads(text)
        data["feature_names"] = tuple(data["feature_names"])
        data["rank_trail"] = tuple((int(r), e) for r, e in data["rank_trail"])
        data["regressor_scores"] = tuple((p, e)
                                         for p, e in data["regressor_scores"])
        data["mean"] = np.asarray(data["mean"], dtype=float)
        data["components"] = np.asarray(data["components"], dtype=float)
        data["weights"] = {k: np.asarray(v, dtype=float)
                           for k, v in data["weights"].items()}
        return cls(**data)


@dataclass(frozen=True)
class FieldPrediction:
    """One parameter-to-field prediction; JSON round-trips exactly."""

    verdict: str
    reasons: tuple[str, ...]
    dataset_id: str
    family: str
    rank: int
    parameters: dict[str, float]
    pressure_handling: str  # "analytic" | "zero"
    field: np.ndarray | None
    wall_seconds: float
    is_estimate: bool = True
    rule_version: str = RULE_VERSION
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        if self.pressure_handling not in ("analytic", "zero"):
            raise ValueError("pressure_handling must be analytic or zero")
        if not self.is_estimate:
            raise ValueError("a prediction payload is always an estimate")

    def to_json(self) -> str:
        payload = {**self.__dict__, "reasons": list(self.reasons),
                   "field": None if self.field is None else self.field.tolist()}
        return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "FieldPrediction":
        data = json.loads(text)
        data["reasons"] = tuple(data.get("reasons", ()))
        data["field"] = (None if data["field"] is None
                         else np.asarray(data["field"], dtype=float))
        return cls(**data)


def fit_surrogate(dataset: GeneratedDataset, *,
                  regressor: str = "ridge") -> SurrogateModel:
    """Fit the normalized POD basis and one coefficient regressor.

    Failed samples never enter the fit; the rank comes from the validation
    fold in physical space (train-only selection SVD); the final basis and
    the final regressor refit on train+validation; the test fold stays
    untouched for the acceptance battery.
    """
    if regressor not in ("ridge", "mlp"):
        raise ValueError("regressor must be ridge or mlp")
    manifest: DatasetManifest = dataset.manifest
    young_modulus = _FAMILY_SPECS[manifest.family]["young_modulus"]
    snapshots = np.asarray(dataset.snapshots, dtype=float)
    solved = dataset.solved_mask
    folds = manifest.sample_folds()
    train_rows = [i for i, ok in enumerate(solved) if ok and folds[i] == "train"]
    validation_rows = [i for i, ok in enumerate(solved)
                       if ok and folds[i] == "validation"]
    if len(train_rows) < 3 or not validation_rows:
        raise ValueError("the split must provide >=3 training and >=1 validation samples")
    generation_wall = float(sum(s.wall_seconds or 0.0 for s in manifest.samples))

    physical = snapshots[solved]
    fold_names = [folds[i] for i in range(len(folds)) if solved[i]]
    parameters = [s.parameters for s in manifest.samples if s.solve_status == "solved"]
    scales = np.array([_scale(p, young_modulus) for p in parameters])
    normalized = physical / scales[:, None]

    train = np.array([f == "train" for f in fold_names])
    validation = np.array([f == "validation" for f in fold_names])
    tv = ~np.array([f == "test" for f in fold_names])

    started = time.perf_counter()
    selection_mean = normalized[train].mean(axis=0)
    _, _, selection_vt = np.linalg.svd(normalized[train] - selection_mean,
                                       full_matrices=False)
    rank_trail: list[tuple[int, float]] = []
    chosen = 0
    for rank in range(1, len(selection_vt) + 1):
        rec = ((normalized - selection_mean) @ selection_vt[:rank].T
               @ selection_vt[:rank] + selection_mean)
        error = max(_worst_pmax(rec[i] * scales[i], physical[i])
                    for i in np.flatnonzero(validation))
        rank_trail.append((rank, error))
        if chosen == 0 and error <= DEFAULT_THRESHOLD:
            chosen = rank
    if chosen == 0:
        table = ", ".join(f"r{r}={e:.3e}" for r, e in rank_trail)
        raise ValueError(f"validation-fold error stays above the threshold "
                         f"{DEFAULT_THRESHOLD}: {table}")

    mean = normalized[tv].mean(axis=0)
    _, _, vt = np.linalg.svd(normalized[tv] - mean, full_matrices=False)
    components = vt[:chosen]
    coefficients = (normalized - mean) @ components.T
    features = np.array([_feature_row(p["thickness"], p["poisson_ratio"],
                                      p["length_x"]) for p in parameters])

    def physical_prediction(weights: dict, index: int,
                            standardization: dict | None) -> np.ndarray:
        row = features[index]
        if standardization is None:
            c = row @ weights["matrix"]
        else:
            row_s = ((row - np.asarray(standardization["feature_mean"]))
                     / np.asarray(standardization["feature_std"]))
            c = (_mlp_forward(weights, row_s)
                 * np.asarray(standardization["coefficient_std"])
                 + np.asarray(standardization["coefficient_mean"]))
        return scales[index] * (mean + components.T @ c)

    validation_indices = np.flatnonzero(validation)
    scores: list[tuple[float, float]] = []
    standardization = None
    if regressor == "ridge":
        def fit_ridge(rows):
            phi, coef = features[rows], coefficients[rows]
            return {"matrix": np.linalg.solve(
                phi.T @ phi + lam * np.eye(phi.shape[1]), phi.T @ coef)}
        for lam in RIDGE_LAMBDAS:
            weights = fit_ridge(train)
            error = max(_worst_pmax(physical_prediction(weights, i, None),
                                    physical[i]) for i in validation_indices)
            scores.append((lam, error))
        best_param, _ = min(scores, key=lambda pair: pair[1])
        lam = best_param
        weights = fit_ridge(tv)
        hyperparameters = {"lambda_grid": list(RIDGE_LAMBDAS),
                           "lambda": lam, "feature_space": "raw (probe3 caliber)"}
    else:
        feature_mean = features[tv].mean(axis=0)
        feature_std = features[tv].std(axis=0)
        feature_std[feature_std == 0.0] = 1.0
        coefficient_mean = coefficients[tv].mean(axis=0)
        coefficient_std = coefficients[tv].std(axis=0)
        coefficient_std[coefficient_std == 0.0] = 1.0
        standardization = {"feature_mean": feature_mean,
                           "feature_std": feature_std,
                           "coefficient_mean": coefficient_mean,
                           "coefficient_std": coefficient_std}
        features_s = (features - feature_mean) / feature_std
        targets_s = (coefficients - coefficient_mean) / coefficient_std

        def fit_mlp(rows):
            return _train_mlp(features_s[rows], targets_s[rows], MLP_SEED, lr)
        for lr in MLP_LR_GRID:
            weights = fit_mlp(train)
            error = max(_worst_pmax(physical_prediction(weights, i,
                                                        standardization),
                                    physical[i]) for i in validation_indices)
            scores.append((lr, error))
        best_param, _ = min(scores, key=lambda pair: pair[1])
        lr = best_param
        weights = fit_mlp(tv)
        hyperparameters = {"hidden": MLP_HIDDEN, "epochs": MLP_EPOCHS,
                           "momentum": MLP_MOMENTUM, "lr_grid": list(MLP_LR_GRID),
                           "lr": lr, "seed": MLP_SEED,
                           "rng_usage": "weight_init_only",
                           "bias_init": "zeros",
                           "feature_space": "standardized (train+validation stats)"}
    selection_wall = time.perf_counter() - started

    started = time.perf_counter()
    model = SurrogateModel(
        dataset_id=manifest.dataset_id, dataset_digest=manifest.dataset_digest,
        family=manifest.family, box=dict(manifest.box), rank=chosen,
        threshold=DEFAULT_THRESHOLD, scale_rule=SCALE_RULE,
        feature_names=FEATURE_NAMES, selection_caliber=SELECTION_CALIBER,
        regressor=regressor, hyperparameters=hyperparameters,
        standardization=standardization, mean=mean, components=components,
        rank_trail=tuple(rank_trail), regressor_scores=tuple(scores),
        weights=weights,
        wall={"generation_s": generation_wall, "selection_s": selection_wall,
              "train_s": 0.0, "inference_s": 0.0},
        epoch_cap_hit=(regressor == "mlp"), environment=dict(manifest.environment))
    train_wall = time.perf_counter() - started

    started = time.perf_counter()
    predict_field(model, parameters[0])
    inference_wall = time.perf_counter() - started
    object.__setattr__(model, "wall", {
        "generation_s": generation_wall, "selection_s": selection_wall,
        "train_s": train_wall, "inference_s": inference_wall})
    return model


def predict_field(model: SurrogateModel,
                  parameters: dict[str, float]) -> FieldPrediction:
    """Predict one deflection field from box parameters and a pressure."""
    started = time.perf_counter()
    pressure = float(parameters.get("pressure", 1000.0))
    box_parameters = {name: parameters.get(name) for name in
                      ("thickness", "poisson_ratio", "length_x")}
    inside, reason = _inside_box(box_parameters, model.box)
    if not inside:
        return FieldPrediction(
            verdict="outside_domain", reasons=(reason,),
            dataset_id=model.dataset_id, family=model.family, rank=model.rank,
            parameters={**box_parameters, "pressure": pressure},
            pressure_handling="analytic", field=None,
            wall_seconds=time.perf_counter() - started)
    if not (isfinite(pressure)):
        return FieldPrediction(
            verdict="outside_domain", reasons=("non_finite_parameter:pressure",),
            dataset_id=model.dataset_id, family=model.family, rank=model.rank,
            parameters={**box_parameters, "pressure": pressure},
            pressure_handling="analytic", field=None,
            wall_seconds=time.perf_counter() - started)

    row = _feature_row(float(parameters["thickness"]),
                       float(parameters["poisson_ratio"]),
                       float(parameters["length_x"]))
    young_modulus = _FAMILY_SPECS[model.family]["young_modulus"]
    scale = _scale({"pressure": pressure, "length_x": float(parameters["length_x"]),
                    "thickness": float(parameters["thickness"])}, young_modulus)
    if pressure == 0.0:
        field = np.zeros_like(model.mean)
        handling = "zero"
    else:
        if model.standardization is None:
            coefficients = row @ model.weights["matrix"]
        else:
            row_s = ((row - np.asarray(model.standardization["feature_mean"]))
                     / np.asarray(model.standardization["feature_std"]))
            coefficients = (_mlp_forward(model.weights, row_s)
                            * np.asarray(model.standardization["coefficient_std"])
                            + np.asarray(model.standardization["coefficient_mean"]))
        field = scale * (model.mean + model.components.T @ coefficients)
        _ensure_finite(field, pressure)
        handling = "analytic"
    return FieldPrediction(
        verdict="reconstructed", reasons=(),
        dataset_id=model.dataset_id, family=model.family, rank=model.rank,
        parameters={**box_parameters, "pressure": pressure},
        pressure_handling=handling, field=field,
        wall_seconds=time.perf_counter() - started)
