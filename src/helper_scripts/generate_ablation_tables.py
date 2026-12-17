# Helper script that lists every individual metric value of the ablation tests, one csv table per model, for statistical analysis.
# python src/generate_ablation_tables.py [--root ablations] [--trial 0] [--timestamp earliest|latest]
#
# Reads, for every <root>/<test>/<trial>/<model>/<timestamp>/ folder (one trial for all tests, see --trial,
# and one timestamp per model, see --timestamp):
#   final_metrics.json          -> chamfer-unpruned, iou-unpruned
#   final_pruned_metrics.json   -> chamfer-pruned, iou-pruned
# Each table (ablations-<model>.csv) has one row per test and data point. The data point index is the position in the
# json lists, so the unpruned and pruned values of one index belong to the same sdf (sdf-<index + 1>).
# Tests that do not have the trial are left out. If a test has no run of a model, or its metrics are missing, the
# values are n/a (a model without any data gets a single row with data point index 0). Null entries and entries
# with a non-finite chamfer or iou are n/a as well.
# Writes <out-dir>/<run time>/ablations-<model>.csv.

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

NA = "n/a"
# column prefix -> metrics file it is read from
METRIC_FILES = {
    "unpruned": "final_metrics.json",
    "pruned": "final_pruned_metrics.json",
}
FIELDS = ["test", "data-point-index", "chamfer-unpruned", "iou-unpruned", "chamfer-pruned", "iou-pruned"]


def is_finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


# ---------------------------------------------------------------- finding runs
# Layout: <root>/<test>/<trial>/<model>/<timestamp>/

def subdirs(path: Path) -> list[Path]:
    return sorted(d for d in path.iterdir() if d.is_dir())


def pick_timestamp(model_dir: Path, which: str) -> Path | None:
    """Earliest or latest timestamp folder of a model (folder names sort chronologically)."""
    stamps = subdirs(model_dir)
    if not stamps:
        return None
    return stamps[0] if which == "earliest" else stamps[-1]


def find_tests(root: Path, trial: int) -> list[Path]:
    """The test folders that contain the trial. The others are skipped."""
    tests = []
    for test_dir in subdirs(root):
        if (test_dir/str(trial)).is_dir():
            tests.append(test_dir)
        else:
            print(f"Skipping {test_dir.name}: no trial {trial}")
    return tests


def find_runs(trial_dir: Path, which: str) -> dict[str, Path]:
    """Maps each model of a test's trial folder to its run (timestamp) folder."""
    runs = {}
    for model_dir in subdirs(trial_dir):
        run_dir = pick_timestamp(model_dir, which)
        if run_dir is None:
            print(f"Skipping {model_dir}: no timestamp folders")
            continue
        runs[model_dir.name] = run_dir
    return runs


# ---------------------------------------------------------------- reading metrics

def read_metrics_json(path: Path) -> list[dict | None] | None:
    """The list in a final_*_metrics.json, or None if the file does not exist."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def entry_values(entry: dict | None) -> tuple:
    """(chamfer, iou) of a metrics entry, or (n/a, n/a) for a null entry or a non-finite value."""
    if entry and is_finite(entry.get("chamfer")) and is_finite(entry.get("iou")):
        return entry["chamfer"], entry["iou"]
    return NA, NA


def read_points(path: Path, label: str) -> list[tuple]:
    """(chamfer, iou) for every entry of a metrics file, or an empty list if the file is missing."""
    entries = read_metrics_json(path)
    if entries is None:
        print(f"  {label}: missing {path}")
        return []

    points = [entry_values(e) for e in entries]
    missing = sum(1 for point in points if point == (NA, NA))
    if missing:
        print(f"  {label}: {missing} of {len(points)} entries in {path.name} are null or not finite (n/a)")
    return points


# ---------------------------------------------------------------- building tables

def na_row(test: str) -> dict:
    """The single row of a test that has no data for a model."""
    return {"test": test, "data-point-index": 0, **{field: NA for field in FIELDS[2:]}}


def build_rows(test: str, model: str, run_dir: Path | None) -> list[dict]:
    """The rows of one test for one model: one per data point, or a single n/a row if there is no data."""
    label = f"{test}/{model}"
    if run_dir is None:
        print(f"  {label}: no run, writing an n/a row")
        return [na_row(test)]

    points = {name: read_points(run_dir/file, label) for name, file in METRIC_FILES.items()}
    count = max(len(p) for p in points.values())
    if count == 0:
        print(f"  {label}: no metrics, writing an n/a row")
        return [na_row(test)]

    rows = []
    for i in range(count):
        row = {"test": test, "data-point-index": i}
        for name, name_points in points.items():
            chamfer, iou = name_points[i] if i < len(name_points) else (NA, NA)
            row[f"chamfer-{name}"], row[f"iou-{name}"] = chamfer, iou
        rows.append(row)
    return rows


def build_model_table(model: str, runs_by_test: dict[str, dict[str, Path]]) -> list[dict]:
    """All rows for a model: every test in turn, whether or not it has a run of the model."""
    rows = []
    for test, runs in runs_by_test.items():
        rows += build_rows(test, model, runs.get(model))
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write every metric value of the ablation tests to one csv table per model.")
    parser.add_argument("--root", default="ablations", help="folder containing one subfolder per ablation test")
    parser.add_argument("--trial", type=int, default=0, help="trial number to read from every test")
    parser.add_argument("--timestamp", choices=["earliest", "latest"], default="latest", help="which run to use when a model has several")
    parser.add_argument("-o", "--out-dir", default="output/ablation_tables", help="base output dir; each run writes to <out-dir>/<timestamp>/")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"Error: {root} is not a folder")

    # first pass: which tests have the trial, and which models they contain, so that every table covers every test
    test_dirs = find_tests(root, args.trial)
    runs_by_test = {test_dir.name: find_runs(test_dir/str(args.trial), args.timestamp) for test_dir in test_dirs}
    models = sorted({model for runs in runs_by_test.values() for model in runs})
    if not models:
        sys.exit(f"Error: no runs found for trial {args.trial} under {root}")
    print(f"Found {len(runs_by_test)} tests and {len(models)} models")

    # second pass: one table per model
    out_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    for model in models:
        print(f"{model}:")
        write_table(out_dir/f"ablations-{model}.csv", build_model_table(model, runs_by_test))

    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()