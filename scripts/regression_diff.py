"""Check two compare.py runs give the same missions (TODO.md §8, mission-level regression).

Compares runs.csv and maps.csv row by row, skipping the wall-clock timing columns (the
controllers' compute time differs from run to run). Every other value must match exactly.
Exits 1 on any difference.

Example (before a refactor, then after it):
    python scripts/compare.py --config configs/small_hiker_occluded.yaml \\
        --out outputs/regression_baseline/small_hiker_occluded
    ... change the code ...
    python scripts/compare.py --config configs/small_hiker_occluded.yaml \\
        --out outputs/regression_after/small_hiker_occluded
    python scripts/regression_diff.py outputs/regression_baseline outputs/regression_after

``--ignore`` skips more columns (shell-style patterns), e.g. ``--ignore 'radio_*bytes*'`` when a
change of radio codec changes only message sizes.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import pathlib
import sys

# Wall-clock timing, which varies between runs (Simulator.summary, controller_timing).
TIMING = {"wall_time_s", "controller_reset_s", "controller_s", "controller_min_step_s", "controller_max_step_s",
          "controller_ms_per_step", "robot_min_step_s", "robot_ms_per_step", "robot_max_step_s"}


def _rows(path: pathlib.Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def diff_csv(a: pathlib.Path, b: pathlib.Path, ignore: tuple[str, ...] = ()) -> list[str]:
    ra, rb = _rows(a), _rows(b)
    if len(ra) != len(rb):
        return [f"{b}: {len(rb)} rows, baseline {len(ra)}"]
    out = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        if set(x) != set(y):
            out.append(f"{b} row {i}: columns differ: {sorted(set(x) ^ set(y))}")
            continue
        for k in x:
            if k not in TIMING and not any(fnmatch.fnmatch(k, p) for p in ignore) and x[k] != y[k]:
                out.append(f"{b} row {i} ({x.get('controller', '')}, map {x.get('map_seed', '')}, "
                           f"target {x.get('target_seed', '')}): {k} {x[k]} -> {y[k]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=pathlib.Path, help="a compare.py output folder, or a folder of them")
    ap.add_argument("after", type=pathlib.Path, help="the same layout, run after the change")
    ap.add_argument("--ignore", action="append", default=[], help="columns to skip too (shell-style pattern)")
    args = ap.parse_args()

    files = sorted(p.relative_to(args.baseline) for p in args.baseline.rglob("*.csv"))
    if not files:
        sys.exit(f"no runs.csv or maps.csv under {args.baseline}")
    problems = []
    for rel in files:
        if not (args.after / rel).exists():
            problems.append(f"{args.after / rel}: missing")
        else:
            problems += diff_csv(args.baseline / rel, args.after / rel, tuple(args.ignore))
    for p in problems:
        print(p)
    skipped = f" (also skipping {', '.join(args.ignore)})" if args.ignore else ""
    print(f"{len(files)} files compared{skipped}: " + (f"{len(problems)} differences" if problems else "identical"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
