# Aggregates ablation metrics into one csv table per model.
# python src/ablation_tables.py [--root ablations] [--trial 0] [--timestamp earliest|latest]
#
# Reads, for every <root>/<test>/<trial>/<model>/<timestamp>/ folder:
#   metrics.csv                  -> chamfer-base, iou-base (last row that is not nan)
#   final_refined_metrics.json   -> chamfer-refined, iou-refined, best-refined-index
#   final_pruned_metrics.json    -> chamfer-pruned, iou-pruned, best-pruned-index
# and writes <out-dir>/<run time>/<model>.csv with one row per test.

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

FIELDS = [
    "trial",
    "chamfer-base", "iou-base",
    "chamfer-refined", "iou-refined",
    "chamfer-pruned", "iou-pruned",
    "best-refined-index", "best-pruned-index",
]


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

def read_base_metrics(run_dir: Path) -> dict | None:
    """Chamfer and iou from the last row of metrics.csv where both are present (not nan)."""
    path = run_dir/"metrics.csv"
    if not path.exists():
        return None
    last = None
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                chamfer, iou = float(row["chamfer"]), float(row["iou"])
            except ValueError: # empty or malformed cell
                continue
            if is_finite(chamfer) and is_finite(iou):
                last = {"chamfer": chamfer, "iou": iou}
    return last


def read_metrics_json(path: Path) -> list[dict | None] | None:
    """Reads a final_*_metrics.json list, or None if the file does not exist."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def best_by_chamfer(entries: list[dict | None] | None) -> tuple[int, dict] | None:
    """(index, entry) of the entry with the lowest chamfer; its own iou goes with it.

    Missing (null) entries and non-finite chamfer values are ignored.
    """
    valid = [(i, e) for i, e in enumerate(entries or []) if e and is_finite(e.get("chamfer"))]
    return min(valid, key=lambda pair: pair[1]["chamfer"]) if valid else None


# ---------------------------------------------------------------- table rows

def build_row(label: str, run_dir: Path) -> dict:
    """One table row for a run. Metrics that cannot be found are left empty."""
    row = {field: "" for field in FIELDS}
    row["trial"] = label

    base = read_base_metrics(run_dir)
    if base is None:
        print(f"  {label}: no usable metrics.csv in {run_dir}")
    else:
        row["chamfer-base"], row["iou-base"] = base["chamfer"], base["iou"]

    for name in ("refined", "pruned"):
        best = best_by_chamfer(read_metrics_json(run_dir/f"final_{name}_metrics.json"))
        if best is None:
            print(f"  {label}: no usable final_{name}_metrics.json in {run_dir}")
            continue
        index, entry = best
        row[f"chamfer-{name}"], row[f"iou-{name}"] = entry["chamfer"], entry["iou"]
        row[f"best-{name}-index"] = index # position in the json list; the matching file is sdf-<index + 1>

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
    parser.add_argument("-o", "--out-dir", default="output/ablation_tables", help="base output dir; each run writes to <out-dir>/<timestamp>/")
    args = parser.parse_args()

    runs = find_runs(Path(args.root), args.trial, args.timestamp)
    if not runs:
        print(f"No runs found under {args.root}")
        return

    out_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=False)

    for model, model_runs in sorted(runs.items()):
        print(f"{model}: {len(model_runs)} tests")
        rows = [build_row(f"{model}-{test}", run_dir) for test, run_dir in model_runs]
        write_table(out_dir/f"{model}.csv", rows)

    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()