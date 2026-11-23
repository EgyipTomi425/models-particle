"""Train, evaluate, explain and export the model catalogue from the command line.

python run_all.py --train --surrogate --pysr --visualize --csv    all 9 models, 8 epochs
python run_all.py --explain --csv --manifest           explanations, the output CSV, manifest
python run_all.py --models energy_trans energy_local --train
python run_all.py --coord-views                       the coordinate-system figures
python run_all.py --export-from ../cache/columns     merge the parked columns: evaluation,
                                                      coordinate-system figures, every model's
                                                      detector views in every coordinate
                                                      system, CSV, summary, manifest
python run_all.py --train ... --out-dir D --checkpoint-dir C   a trial run kept apart from the
                                                      outputs; --export-from ... --out-dir D
                                                      then writes only its evaluation and summary

Several runs side by side (one per task) should cap their CPU threads (--threads 32).

The notebook run_models.ipynb does the same step by step.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lib import evaluation, maps, registry, runner  # noqa: E402
from lib.common import datasets  # noqa: E402
from lib.common.coord_views import save_coordinate_views  # noqa: E402
from lib.ui import manifest, report  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--dataset", default=datasets.DEFAULT_DATASET, choices=list(datasets.DATASETS)
    )
    parser.add_argument("--models", nargs="+", default=[s.key for s in registry.all_specs()])
    parser.add_argument("--epochs", type=int, help="override NUM_EPOCHS of every task")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--visualize", action="store_true", help="every figure (implies --explain)")
    parser.add_argument("--explain", action="store_true", help="Grad-CAM and Shap-CAM of every hit")
    parser.add_argument("--surrogate", action="store_true", help="surrogate trees of the models")
    parser.add_argument("--pysr", action="store_true", help="... and PySR formulas")
    parser.add_argument("--csv", action="store_true", help="write the output CSV")
    parser.add_argument("--csv-path", default=manifest.DEFAULT_CSV)
    parser.add_argument("--columns-out", help="save the CSV columns to this .npz instead")
    parser.add_argument("--columns-dir", help="park each model's CSV columns here (<key>.npz)")
    parser.add_argument(
        "--skip-done", action="store_true", help="skip models already parked in --columns-dir"
    )
    parser.add_argument(
        "--train-missing", action="store_true", help="train only models without a checkpoint"
    )
    parser.add_argument(
        "--export-from",
        nargs="+",
        help=".npz column files or folders to merge into the CSV (no models run)",
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="validation per overlap bin from the CSV columns"
    )
    parser.add_argument("--coord-views", action="store_true")
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--out-dir", help="figures and summaries here instead of vizualizations/")
    parser.add_argument("--checkpoint-dir", help="checkpoints here instead of lib/checkpoints")
    parser.add_argument(
        "--threads",
        type=int,
        help="CPU threads of torch; cap it when several runs share the machine",
    )
    args = parser.parse_args()

    t0 = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    dataset, df = runner.load_dataset(args.dataset)
    config = {t: {"NUM_EPOCHS": args.epochs} for t in registry.TASKS} if args.epochs else None
    if args.export_from:
        columns = runner.load_columns(args.export_from)
        out = args.out_dir or registry.OUTPUT_DIR
        evaluation.write(df, columns, os.path.join(out, "evaluation"))
        with open(runner.summary_path(args.out_dir), encoding="utf-8") as f:
            summaries = json.load(f)
        evaluation.write_surrogates(summaries, os.path.join(out, "evaluation"))
        report.write(output_dir=args.out_dir)
        if not args.out_dir:  # a run with its own --out-dir leaves the UI outputs alone
            save_coordinate_views(df, os.path.join(registry.OUTPUT_DIR, "coordinate_systems"))
            maps.draw_all(df, columns)
            runner.export(df, dataset, columns, args.csv_path)
            manifest.write(args.csv_path)
        print(f"Done in {time.time() - t0:.0f}s")
        return
    csv_columns = {} if (args.csv or args.columns_out) else None
    runner.run(
        args.models,
        df,
        dataset,
        train="missing" if args.train_missing else args.train,
        validate=not args.no_validate,
        visualize=args.visualize,
        explain=args.explain,
        surrogate=args.surrogate or args.pysr,
        pysr=args.pysr,
        csv_columns=csv_columns,
        config=config,
        columns_dir=args.columns_dir,
        skip_done=args.skip_done,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.out_dir,
    )
    report.write(output_dir=args.out_dir)
    if args.columns_out:
        runner.save_columns(csv_columns, args.columns_out)
    if args.evaluate and csv_columns:
        evaluation.write(df, csv_columns)
    if args.coord_views:
        save_coordinate_views(df, os.path.join(registry.OUTPUT_DIR, "coordinate_systems"))
    if args.csv:
        runner.export(df, dataset, csv_columns, args.csv_path)
    if args.manifest or args.csv:
        manifest.write(args.csv_path)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
