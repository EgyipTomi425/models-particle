"""Quick end-to-end check of the model pipelines on the first rows of the default dataset.

Everything goes to the output folder; the real checkpoints and figures are untouched.

python smoke_test.py                             1 training epoch per model, validation,
                                                 surrogates, CSV columns, export
python smoke_test.py --models angle_trans energy_local
python smoke_test.py --coords local --tasks energy
python smoke_test.py --visualize                 ... and every figure
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lib import registry, runner  # noqa: E402
from lib.common import coords  # noqa: E402
from lib.common.pipeline import CSV_SUFFIXES  # noqa: E402


def check_columns(key, cols, n_rows, suffixes=CSV_SUFFIXES):
    expected = [f"{key}_{s}" for s in suffixes]
    if list(cols) != expected:
        raise AssertionError(f"{key}: columns {list(cols)} != {expected}")
    for name, values in cols.items():
        if len(values) != n_rows:
            raise AssertionError(f"{name}: {len(values)} values for {n_rows} rows")
        finite = np.isfinite(values).mean()
        if finite < 0.999:
            raise AssertionError(f"{name}: only {finite:.4f} of the values are finite")
    for suffix in ("shapcam", "shapcam_energy"):
        if suffix in suffixes:
            lo, hi = np.nanmin(cols[f"{key}_{suffix}"]), np.nanmax(cols[f"{key}_{suffix}"])
            if lo < -1.0 - 1e-6 or hi > 1.0 + 1e-6:
                raise AssertionError(f"{key}_{suffix}: range [{lo}, {hi}] outside [-1, 1]")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--nrows", type=int, default=300_000)
    parser.add_argument(
        "--tasks", nargs="+", default=list(registry.TASKS), choices=list(registry.TASKS)
    )
    parser.add_argument(
        "--coords", nargs="+", default=list(coords.SYSTEMS), choices=list(coords.SYSTEMS)
    )
    parser.add_argument("--models", nargs="+", help="registry keys; overrides --tasks/--coords")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--pysr", action="store_true")
    parser.add_argument("--out", default=str(HERE / "smoke_test_output"))
    args = parser.parse_args()

    t0 = time.time()
    out = Path(args.out)
    keys = args.models or [registry.ModelSpec(t, c).key for t in args.tasks for c in args.coords]
    dataset, df = runner.load_dataset(nrows=args.nrows)
    settings = {task: {"NUM_EPOCHS": 1} for task in registry.TASKS}
    settings["angle"]["SHAPCAM_N_PERMUTATIONS"] = 64
    settings["energy"]["SHAPCAM_N_PERMUTATIONS"] = 4

    for spec in runner.specs_from(keys):
        columns = {}
        runner.run(
            [spec],
            df,
            dataset,
            train=True,
            visualize=args.visualize,
            surrogate=True,
            pysr=args.pysr,
            csv_columns=columns,
            config=settings,
            checkpoint_dir=str(out / "checkpoints"),
            output_dir=str(out / "vizualizations"),
        )
        check_columns(spec.key, columns, len(df))
        print(f"OK {spec.key}")

    runner.export(df, dataset, {}, str(out / "hits_centroids_only.csv"), nrows=args.nrows)
    print(f"SMOKE TEST PASSED ({len(keys)} models; {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
