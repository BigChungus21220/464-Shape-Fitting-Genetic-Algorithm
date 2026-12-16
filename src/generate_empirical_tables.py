# Helper script that summarizes the repeated trials of the standard (base) ablation test into two csv tables.
# python src/generate_empirical_tables.py [--root ablations/base] [--timestamp earliest|latest] [-n N] [--combine-trials]
#
# Reads, for every <root>/<trial>/<model>/<timestamp>/ folder (one timestamp per model and trial, see --timestamp):
#   final_metrics.json          -> table_unpruned.csv
#   final_pruned_metrics.json   -> table_pruned.csv
# Each table has one row per model and trial with the best, worst and mean chamfer and iou over the
# entries of the json (the first N if -n is given). Best chamfer is the lowest, best iou the highest.
# With --combine-trials there is instead one row per model, computed over the entries of all its trials pooled together.
# If a metrics file is missing or has nothing usable, the script reports every problem and writes nothing.
# Writes <out-dir>/<run time>/table_unpruned.csv and table_pruned.csv.

from typing import Any
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# output table file name -> metrics file it is built from
TABLES = {
    "table_unpruned.csv": "final_metrics.json",
    "table_pruned.csv": "final_pruned_metrics.json",
}
FIELDS = ["Model Name", "Best Chamfer", "Best IOU", "Worst Chamfer", "Worst IOU", "Mean Chamfer", "Mean IOU"]


@dataclass(frozen=True)
class Run:
    model: str
    trial: int
    dir: Path # the <timestamp> folder, which holds the metrics files


def row_label(run: Run) -> str:
    """The 'Model Name' cell of a single trial's row. Change this to rename the rows."""
    return f"{run.model}-{run.trial}"


def combined_label(model: str) -> str:
    """The 'Model Name' cell of a row that combines all trials of a model (--combine-trials)."""
    return model


def is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


# ---------------------------------------------------------------- finding runs
# Layout: <root>/<trial>/<model>/<timestamp>/

def subdirs(path: Path) -> list[Path]:
    return sorted(d for d in path.iterdir() if d.is_dir())


def pick_timestamp(model_dir: Path, which: str) -> Path | None:
    """Earliest or latest timestamp folder of a model (folder names sort chronologically)."""
    stamps = subdirs(model_dir)
    if not stamps:
        return None
    return stamps[0] if which == "earliest" else stamps[-1]


def find_runs(root: Path, which: str) -> list[Run]:
    """One Run per model of every trial folder (folders named by number), sorted by model, then trial."""
    runs = []
    for trial_dir in (d for d in subdirs(root) if d.name.isdigit()):
        for model_dir in subdirs(trial_dir):
            run_dir = pick_timestamp(model_dir, which)
            if run_dir is None:
                print(f"Skipping {model_dir}: no timestamp folders")
                continue
            runs.append(Run(model_dir.name, int(trial_dir.name), run_dir))
    return sorted(runs, key=lambda r: (r.model, r.trial))


def group_runs(runs: list[Run], combine_trials: bool) -> list[tuple[str, list[Run]]]:
    """(row label, runs) groups, one table row per group.

    Separate trials: one group per run. Combined: one group per model, holding all of its trials.
    """
    if not combine_trials:
        return [(row_label(run), [run]) for run in runs]

    by_model: dict[str, list[Run]] = {}
    for run in runs:
        by_model.setdefault(run.model, []).append(run)
    return [(combined_label(model), model_runs) for model, model_runs in sorted(by_model.items())]


# ---------------------------------------------------------------- reading and summarizing metrics

def read_metrics_json(path: Path) -> list[dict[str, Any] | None] | None:
    """The list in a final_*_metrics.json, or None if the file does not exist."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def usable_entries(entries: list[dict[str, Any] | None], n: int | None) -> list[dict[str, Any]]:
    """The first n entries (all if n is None), without null entries or non-finite chamfer / iou values."""
    return [e for e in entries[:n] if e and is_finite(e.get("chamfer")) and is_finite(e.get("iou"))]


def pool_entries(runs: list[Run], metrics_file: str, n: int | None) -> tuple[list[dict[str, Any]], list[str]]:
    """The usable entries of every run's metrics file in one list, and an error for each run that cannot provide any.

    n applies to each file separately: it is the first n entries of every run, not of the pooled list.
    """
    pooled: list[dict[str, Any]] = []
    errors = []
    for run in runs:
        path = run.dir/metrics_file
        entries = read_metrics_json(path)
        if entries is None:
            errors.append(f"missing {path}")
            continue

        usable = usable_entries(entries, n)
        if not usable:
            errors.append(f"no usable entries in {path}")
            continue
        if len(usable) < len(entries[:n]):
            print(f"  {row_label(run)} ({metrics_file}): using {len(usable)} of {len(entries[:n])} entries (the rest are null or not finite)")

        pooled += usable
    return pooled, errors


def summarize(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Best, worst and mean chamfer and iou. Best chamfer is the lowest, best iou the highest.

    The extremes are taken separately, so the best iou may belong to a different model than the best chamfer.
    The means are over all entries, not averages of per-trial means.
    """
    chamfers = [e["chamfer"] for e in entries]
    ious = [e["iou"] for e in entries]
    return {
        "Best Chamfer": min(chamfers),
        "Best IOU": max(ious),
        "Worst Chamfer": max(chamfers),
        "Worst IOU": min(ious),
        "Mean Chamfer": sum(chamfers)/len(chamfers),
        "Mean IOU": sum(ious)/len(ious),
    }


# ---------------------------------------------------------------- building tables

def build_table(groups: list[tuple[str, list[Run]]], metrics_file: str, n: int | None) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows, errors) for one table. Every group that cannot produce a row adds error messages."""
    rows = []
    errors: list[str] = []
    for label, runs in groups:
        pooled, group_errors = pool_entries(runs, metrics_file, n)
        if group_errors:
            errors += group_errors
            continue
        rows.append({"Model Name": label, **summarize(pooled)})
    return rows, errors


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the trials of the base ablation test into unpruned and pruned tables.")
    parser.add_argument("--root", default="ablations/base", help="folder containing one subfolder per trial number")
    parser.add_argument("--timestamp", choices=["earliest", "latest"], default="latest", help="which run to use when a model has several")
    parser.add_argument("-n", "--first-n", type=int, default=None, help="use only the first N entries of each metrics json (default: all)")
    parser.add_argument("--combine-trials", action="store_true", help="one row per model, pooling the entries of all its trials, instead of one row per model and trial")
    parser.add_argument("-o", "--out-dir", default="output/empirical_tables", help="base output dir; each run writes to <out-dir>/<timestamp>/")
    args = parser.parse_args()
    if args.first_n is not None and args.first_n < 1:
        parser.error("--first-n must be at least 1")
    return args


def main():
    args = parse_args()
    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"Error: {root} is not a folder")

    runs = find_runs(root, args.timestamp)
    if not runs:
        sys.exit(f"Error: no runs found under {root}")
    groups = group_runs(runs, args.combine_trials)
    print(f"Found {len(runs)} runs, {len(groups)} rows per table")

    # build every table first, so all problems are reported together and nothing is written if there are any
    tables: dict[str, Any] = {}
    errors: list[str] = []
    for table_name, metrics_file in TABLES.items():
        tables[table_name], table_errors = build_table(groups, metrics_file, args.first_n)
        errors += table_errors
    if errors:
        print("Error: could not build the tables, nothing was written:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    for table_name, rows in tables.items():
        write_table(out_dir/table_name, rows)

    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()