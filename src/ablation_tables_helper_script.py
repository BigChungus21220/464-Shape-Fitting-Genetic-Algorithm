# Aggregates ablation metrics into one csv table per model.
# python src/ablation_tables.py [--root ablations] [--trial 0] [--timestamp earliest|latest] [-n N]
#
# Reads, for every <root>/<test>/<trial>/<model>/<timestamp>/ folder:
#   final_refined_metrics.json   -> chamfer-refined, iou-refined
#   final_pruned_metrics.json    -> chamfer-pruned, iou-pruned
# Each value is the arithmetic mean over the entries of the json (the first N if -n is given).
# Writes <out-dir>/<run time>/<model>.csv with one row per test.

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

FIELDS = ["trial", "chamfer-unpruned", "iou-unpruned", "chamfer-pruned", "iou-pruned"]


def is_finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


# ---------------------------------------------------------------- discovery

def pick_timestamp(model_dir: Path, which: str) -> Path | None:
    """Earliest or latest timestamp folder of a model (folder names sort chronologically)."""
    stamps = sorted(d for d in model_dir.iterdir() if d.is_dir())
    if not stamps:
        return None
    return stamps[0] if which == "earliest" else stamps[-1]


def find_runs(root: Path, trial: int, which: str) -> dict[str, list[tuple[str, Path]]]:
    """Maps each model name to the (test name, run folder) pairs that contain it."""
    runs: dict[str, list[tuple[str, Path]]] = {}
    for test_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        trial_dir = test_dir/str(trial)
        if not trial_dir.is_dir():
            print(f"Skipping {test_dir.name}: no trial {trial}")
            continue
        for model_dir in sorted(d for d in trial_dir.iterdir() if d.is_dir()):
            run_dir = pick_timestamp(model_dir, which)
            if run_dir is None:
                print(f"Skipping {model_dir}: no timestamp folders")
                continue
            runs.setdefault(model_dir.name, []).append((test_dir.name, run_dir))
    return runs


# ---------------------------------------------------------------- reading metrics

def read_metrics_json(path: Path) -> list[dict | None] | None:
    """Reads a final_*_metrics.json list, or None if the file does not exist."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def mean_metrics(entries: list[dict | None] | None, n: int | None = None) -> tuple[float, float, int] | None:
    """(mean chamfer, mean iou, entries used) over the first n entries (all if n is None), or None if none are usable.

    Null entries and entries with a non-finite chamfer or iou are skipped, so both means cover the same models.
    """
    used = [e for e in (entries or [])[:n] if e and is_finite(e.get("chamfer")) and is_finite(e.get("iou"))]
    if not used:
        return None
    return sum(e["chamfer"] for e in used)/len(used), sum(e["iou"] for e in used)/len(used), len(used)


# ---------------------------------------------------------------- table rows

def build_row(label: str, run_dir: Path, n: int | None) -> dict:
    """One table row for a run. Metrics that cannot be found are left empty."""
    row = {field: "" for field in FIELDS}
    row["trial"] = label

    for pair in (("unpruned","final_metrics.json"), ("pruned","final_pruned_metrics.json"),):
        name = pair[0]
        entry = pair[1]
        entries = read_metrics_json(run_dir/f"{entry}")
        result = mean_metrics(entries, n)
        if result is None:
            print(f"  {label}: no usable {entry} in {run_dir}")
            continue
        chamfer, iou, used = result
        row[f"chamfer-{name}"], row[f"iou-{name}"] = chamfer, iou
        total = len((entries or [])[:n])
        if used < total:
            print(f"  {label}: {name} mean uses {used} of {total} entries (the rest are null or not finite)")

    return row


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Build one metrics table per model from the ablation folders.")
    parser.add_argument("--root", default="ablations", help="folder containing one subfolder per ablation test")
    parser.add_argument("--trial", type=int, default=0, help="trial number to read from every test")
    parser.add_argument("--timestamp", choices=["earliest", "latest"], default="earliest", help="which run to use when a model has several")
    parser.add_argument("-n", "--first-n", type=int, default=None, help="average only the first N entries of each metrics json (default: all)")
    parser.add_argument("-o", "--out-dir", default="output/ablation_tables", help="base output dir; each run writes to <out-dir>/<timestamp>/")
    args = parser.parse_args()
    if args.first_n is not None and args.first_n < 1:
        parser.error("--first-n must be at least 1")

    runs = find_runs(Path(args.root), args.trial, args.timestamp)
    if not runs:
        print(f"No runs found under {args.root}")
        return

    out_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=False)

    for model, model_runs in sorted(runs.items()):
        print(f"{model}: {len(model_runs)} tests")
        rows = [build_row(f"{model}-{test}", run_dir, args.first_n) for test, run_dir in model_runs]
        write_table(out_dir/f"{model}.csv", rows)

    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()