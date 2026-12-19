"""Fit both predictive POD surrogates on the frozen demo grid on the fly.

Prints the selection trail, the chosen hyperparameter, the test-fold
worst per-point error against the frozen bounds, the truncation floor,
the parallel rel-L2 figure and the cost-accounting walls for each
regressor. Nothing is written: weights and bases are never distributed
(design D39-8) and the payloads stay in memory.

    python scripts/surrogates/fit_surrogate_demo.py [--grid small]
"""
import argparse
import sys

import numpy as np

from anf.rom import (PLATE_MITC4_HSS_V1, GridSpec, fit_surrogate,
                     generate_dataset, predict_field)

GRIDS = {
    "demo": GridSpec(family=PLATE_MITC4_HSS_V1,
                     thickness=(0.005, 0.02, 0.05, 0.1, 0.2),
                     poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0, 1.1)),
    "small": GridSpec(family=PLATE_MITC4_HSS_V1,
                      thickness=(0.02, 0.05, 0.1, 0.2),
                      poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0),
                      mesh=(8, 8)),
}

BOUNDS = {"ridge": 6e-2, "mlp": 1.5e-2}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", choices=sorted(GRIDS), default="demo",
                        help="frozen grid preset (default: demo, 30 samples)")
    args = parser.parse_args(argv)

    dataset = generate_dataset(GRIDS[args.grid])
    manifest = dataset.manifest
    folds = manifest.sample_folds()
    solved = dataset.solved_mask
    print(f"dataset: {manifest.dataset_id}")
    print(f"samples: {len(manifest.samples)} ({int(solved.sum())} solved)")
    print("folds:   " + " ".join(f"{name}={folds.count(name)}"
                                 for name in ("train", "validation", "test")))

    rows = [i for i, ok in enumerate(solved)
            if ok and manifest.samples[i].fold == "test"]
    for regressor in ("ridge", "mlp"):
        model = fit_surrogate(dataset, regressor=regressor)
        trail = ", ".join(f"r{r}={e:.2e}" for r, e in model.rank_trail[-3:])
        scores = ", ".join(f"{p:.0e}:{e:.2e}" for p, e in model.regressor_scores)
        print(f"\n[{regressor}] rank {model.rank} "
              f"(threshold {model.threshold:g}); trail tail: {trail}")
        print(f"[{regressor}] selection scores: {scores}")
        worst, rel_l2, floor = 0.0, [], 0.0
        for i in rows:
            sample = manifest.samples[i]
            field = predict_field(model, sample.parameters).field
            truth = dataset.snapshots[i]
            worst = max(worst, float(np.max(np.abs(field - truth))
                                     / np.max(np.abs(truth))))
            rel_l2.append(float(np.linalg.norm(field - truth)
                                / np.linalg.norm(truth)))
            scale = (sample.parameters["pressure"]
                     * sample.parameters["length_x"] ** 4
                     / (70e9 * sample.parameters["thickness"] ** 3))
            normalized = truth / scale
            coeffs = (normalized - model.mean) @ model.components.T
            rec = model.components.T @ coeffs + model.mean
            floor = max(floor, float(np.max(np.abs(scale * rec - truth))
                                     / np.max(np.abs(truth))))
        if args.grid == "demo":
            verdict = "PASS" if worst <= BOUNDS[regressor] else "FAIL"
            bound_note = f"(bound {BOUNDS[regressor]:.1e} {verdict})"
        else:
            bound_note = "(smoke grid; the frozen bounds apply to demo)"
        print(f"[{regressor}] test worst pmax {worst:.3e} "
              f"{bound_note} | "
              f"rel-L2 max {max(rel_l2):.3e} | floor {floor:.3e}")
        print(f"[{regressor}] walls s: " + " ".join(
            f"{k}={v:.2f}" for k, v in model.wall.items()))
        round_trip = type(model).from_json(model.to_json())
        assert round_trip.rank == model.rank and round_trip.is_estimate
    print("\npayload round-trip: ok (both regressors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
