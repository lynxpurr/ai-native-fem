"""Generate the ANF-022 demo teacher dataset on the fly (no data files ship).

The demo grid is the design's frozen 30-sample configuration (thickness
5 values x poisson 2 x aspect 3 on the 16x16 mesh); ``--grid small``
switches to a fast 16-sample smoke grid. The manifest JSON is the only
artifact written; the snapshots stay in memory because POD bases are fit
where they are used, never distributed as binary files (design D37-8).
"""
import argparse
import json
import sys
from pathlib import Path

from anf.rom import PLATE_MITC4_HSS_V1, GridSpec, fit_pod, generate_dataset

GRIDS = {
    "demo": GridSpec(family=PLATE_MITC4_HSS_V1,
                     thickness=(0.005, 0.02, 0.05, 0.1, 0.2),
                     poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0, 1.1)),
    "small": GridSpec(family=PLATE_MITC4_HSS_V1,
                      thickness=(0.02, 0.05, 0.1, 0.2),
                      poisson_ratio=(0.28, 0.32), length_x=(0.9, 1.0),
                      mesh=(8, 8)),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path,
                        help="directory for the dataset manifest JSON")
    parser.add_argument("--grid", choices=sorted(GRIDS), default="demo",
                        help="frozen grid preset (default: demo, 30 samples)")
    parser.add_argument("--fit", action="store_true",
                        help="also fit the POD basis and print the rank trail")
    args = parser.parse_args(argv)

    spec = GRIDS[args.grid]
    dataset = generate_dataset(spec)
    manifest = dataset.manifest
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / f"{manifest.dataset_id}.json"
    target.write_text(manifest.to_json(), encoding="utf-8")

    folds = manifest.sample_folds()
    solved = sum(1 for sample in manifest.samples if sample.solve_status == "solved")
    print(f"dataset: {manifest.dataset_id}")
    print(f"samples: {len(manifest.samples)} ({solved} solved)")
    print("folds:   " + " ".join(
        f"{name}={folds.count(name)}" for name in ("train", "validation", "test")))
    print(f"digest:  {manifest.dataset_digest}")
    print(f"wrote:   {target}")
    if args.fit:
        basis = fit_pod(dataset)
        trail = ", ".join(f"r{rank}={error:.2e}" for rank, error in basis.validation_errors)
        print(f"rank:    {basis.rank} (threshold {basis.threshold})")
        print(f"trail:   {trail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
