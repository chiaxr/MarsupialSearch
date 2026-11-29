"""Build a real map folder from OpenStreetMap, and check it.

    # a new area: writes maps/<name>/area.yaml, downloads OSM (cached in raw/), builds, checks
    python scripts/build_real_map.py maps/freiburg_east --center 47.99 7.88 --size 2000

    # rebuild from area.yaml (after changing it), with the cached download unless --refetch
    python scripts/build_real_map.py maps/freiburg_east

    # after editing edits.geojson: only re-check (report.md and the preview picture)
    python scripts/build_real_map.py maps/freiburg_east --check

Then run missions on it with ``scenario: {base: real, map_dir: maps/freiburg_east}`` in a YAML file
(``configs/real_example.yaml``). See the README, "Real maps".
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import yaml

from marsupial_search.realmap import build_map, map_report
from marsupial_search.sim import SCENARIO_BASES, generate_scenario


def check(folder: pathlib.Path, target_object: str, seed: int) -> list[str]:
    cfg = SCENARIO_BASES["real"](seed)
    cfg.map_dir = str(folder)
    cfg.target_object = target_object
    sc = generate_scenario(cfg)
    text, warnings = map_report(sc)
    (folder / "report.md").write_text(text)
    from marsupial_search.viz.plot import plot_scenario

    plot_scenario(sc, str(folder / "preview.png"))
    return warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=pathlib.Path, help="the map folder (maps/<name>), or its area.yaml")
    ap.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"), help="new area: its centre")
    ap.add_argument("--size", type=float, nargs="+", metavar="M", help="new area: width [height] in metres")
    ap.add_argument("--cell", type=float, default=25.0, help="new area: cell size (default 25 m)")
    ap.add_argument("--refetch", action="store_true", help="download OSM again instead of using raw/osm.json")
    ap.add_argument("--force", action="store_true", help="overwrite a roads.geojson edited since the last build")
    ap.add_argument("--check", action="store_true", help="only re-check the folder (after edits)")
    ap.add_argument("--object", default="car", help="target object for the check (default car)")
    ap.add_argument("--seed", type=int, default=0, help="map seed for the check (target, fleet start)")
    args = ap.parse_args()

    folder = args.folder.parent if args.folder.name == "area.yaml" else args.folder
    area = folder / "area.yaml"
    if args.center:
        if area.exists() and not args.force:
            sys.exit(f"{area} exists: edit it, or pass --force to replace it")
        size = args.size or [2000.0]
        folder.mkdir(parents=True, exist_ok=True)
        with open(area, "w") as f:
            yaml.safe_dump({"name": folder.name, "center": list(args.center),
                            "size_m": [size[0], size[-1]], "cell_m": args.cell}, f, sort_keys=False)
    elif not area.exists() and not args.check:
        sys.exit(f"{area} not found: give --center and --size for a new area")
    if not args.check:
        build_map(area, refetch=args.refetch, force=args.force, log=lambda m: print(m, flush=True))
        print(f"built {folder}")
    warnings = check(folder, args.object, args.seed)
    print(f"checked: {folder / 'report.md'}, {folder / 'preview.png'}")
    for w in warnings:
        print("  warning:", w)


if __name__ == "__main__":
    main()
