"""A web UI for real maps: pick an area on satellite imagery, build its map folder, edit what was built.

    python scripts/map_builder.py                 # opens http://127.0.0.1:8765/ in the browser
    python scripts/map_builder.py --port 9000 --no-browser

It runs the same steps as scripts/build_real_map.py and scripts/map_models.py (as background jobs), and
writes your changes to maps/<name>/edits.geojson only. Run missions on the result with
``scenario: {base: real, map_dir: maps/<name>}``. See the README, "Real maps", "Map builder".
"""

from __future__ import annotations

import argparse
import pathlib

from marsupial_search.realmap.ui import MapService, serve

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=pathlib.Path, default=ROOT / "maps", help="the map folders (default maps/)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()
    args.maps.mkdir(parents=True, exist_ok=True)
    serve(MapService(args.maps, ROOT / "scripts"), port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
