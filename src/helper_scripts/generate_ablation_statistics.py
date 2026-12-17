# Helper script that computes statistics for one of the tables made by generate_ablation_tables.py.
# python src/generate_ablation_statistics.py ablations-dog.csv [--base base] [-o output/ablation_statistics]
#
# For every metric column (chamfer-unpruned, iou-unpruned, ...) and every test, over the data points of that test:
#   n                         number of usable data points (n/a values are left out)
#   mean, std                 mean and sample standard deviation (n - 1), n/a with fewer than two points
# and, for every test other than the base test:
#   difference-from-base      mean of the test minus mean of the base test (signed: negative = lower than base)
#   difference-in-base-stds   that difference divided by the standard deviation of the base test
# Values that cannot be computed (no data, a base standard deviation of 0 or n/a) are n/a.
# Writes <out-dir>/<input name>-statistics.csv, with the rows of each metric together, base test first.

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

NA = "n/a"
NON_METRIC_COLUMNS = ("test", "data-point-index") # every other column of the input is treated as a metric
FIELDS = ["metric", "test", "n", "mean", "std", "difference-from-base", "difference-in-base-stds"]


@dataclass(frozen=True)
class Stats:
    n: int
    mean: float | None # None if there are no values
    std: float | None  # None if there are fewer than two values


# ---------------------------------------------------------------- reading the table

def parse_value(cell: str) -> float | None:
    """The number in a table cell, or None for n/a and anything that is not a finite number."""
    try:
        value = float(cell)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_table(path: Path) -> tuple[list[str], list[str], dict[str, dict[str, list[float]]]]:
    """(metric columns, tests in file order, values[test][metric]) with the n/a values left out."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        metrics = [c for c in (reader.fieldnames or []) if c not in NON_METRIC_COLUMNS]
        tests: list[str] = []
        values: dict[str, dict[str, list[float]]] = {}
        for row in reader:
            test = row["test"]
            if test not in values:
                tests.append(test)
                values[test] = {metric: [] for metric in metrics}
            for metric in metrics:
                value = parse_value(row[metric])
                if value is not None:
                    values[test][metric].append(value)
    return metrics, tests, values


# ---------------------------------------------------------------- statistics

def summarize(values: list[float]) -> Stats:
    """Count, mean and sample standard deviation of the values."""
    return Stats(
        n=len(values),
        mean=statistics.fmean(values) if values else None,
        std=statistics.stdev(values) if len(values) >= 2 else None,
    )


def compare_to_base(stats: Stats, base: Stats) -> tuple[float | None, float | None]:
    """(difference of the means, that difference in base standard deviations), None where it cannot be computed."""
    if stats.mean is None or base.mean is None:
        return None, None
    difference = stats.mean - base.mean
    if base.std is None or base.std == 0:
        return difference, None # the base spread is unknown or zero, so there is nothing to measure against
    return difference, difference/base.std


# ---------------------------------------------------------------- building the output

def cell(value) -> float | int | str:
    return NA if value is None else value


def build_rows(metrics: list[str], tests: list[str], values: dict[str, dict[str, list[float]]], base_test: str) -> list[dict]:
    """One row per metric and test, the metrics in table order and the base test first within each."""
    ordered_tests = [base_test] + [t for t in tests if t != base_test]
    rows = []
    for metric in metrics:
        stats = {test: summarize(values[test][metric]) for test in tests}
        base = stats[base_test]
        if base.std is None or base.std == 0:
            print(f"  {metric}: the base standard deviation is {'n/a' if base.std is None else 0}, so the differences in base standard deviations are n/a")

        for test in ordered_tests:
            if test == base_test:
                difference, in_stds = None, None # nothing to compare the base to itself
            else:
                difference, in_stds = compare_to_base(stats[test], base)
            rows.append({
                "metric": metric,
                "test": test,
                "n": stats[test].n,
                "mean": cell(stats[test].mean),
                "std": cell(stats[test].std),
                "difference-from-base": cell(difference),
                "difference-in-base-stds": cell(in_stds),
            })
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute per test means, standard deviations and differences from the base test for an ablation table.")
    parser.add_argument("csv_path", type=Path, help="a table made by generate_ablation_tables.py, e.g. ablations-dog.csv")
    parser.add_argument("--base", default="base", help="name of the test that the others are compared to")
    parser.add_argument("-o", "--out-dir", default="output/ablation_statistics", help="folder to write <input name>-statistics.csv to")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.csv_path.is_file():
        sys.exit(f"Error: {args.csv_path} is not a file")

    metrics, tests, values = read_table(args.csv_path)
    if not metrics or not tests:
        sys.exit(f"Error: no metric columns or no rows found in {args.csv_path}")
    if args.base not in values:
        sys.exit(f"Error: no test named '{args.base}' in {args.csv_path} (found: {', '.join(tests)})")

    rows = build_rows(metrics, tests, values, args.base)
    out_path = Path(args.out_dir)/f"{args.csv_path.stem}-statistics.csv"
    write_table(out_path, rows)
    print(f"Statistics for {len(tests)} tests and {len(metrics)} metrics written to {out_path}")


if __name__ == "__main__":
    main()