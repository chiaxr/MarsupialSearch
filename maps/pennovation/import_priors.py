"""The supplied red-car heat map (``prior.jpg``, 8-bit greyscale, with ``prior.jgw`` in lon/lat) as the map's priors.

    python maps/pennovation/import_priors.py      # (conda env air-ground) writes priors/red_car.npy, red_car_hot.npy

* ``red_car``: brightness is the weight, as it is (``realmap.priors.import_prior``). The image has a high floor
  (its median is 121 of 255), so ground the supplier calls cold still holds a quarter of the weight.
* ``red_car_hot``: brightness above 110 only (``HOT_FROM``), the threshold the supplier's own waypoint generator
  took as hot (``waypoints.json``: ``settings.heat_threshold_gray``); below it, no weight.

Which reading the supplier meant is not recorded; ``configs/real_pennovation.yaml`` runs the first,
``configs/real_pennovation_hot.yaml`` the second, on the same seeds, starts and targets.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from marsupial_search.realmap.priors import import_prior  # noqa: E402

HOT_FROM = json.loads((HERE / "waypoints.json").read_text())["settings"]["heat_threshold_gray"]  # 110


def main() -> None:
    print("wrote", import_prior(HERE, HERE / "prior.jpg", "red_car", crs="EPSG:4326"))
    g = np.asarray(Image.open(HERE / "prior.jpg").convert("L"), dtype=float)
    hot = np.clip(g - HOT_FROM, 0, None)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "prior_hot.png"
        Image.fromarray(np.round(hot / hot.max() * 255).astype(np.uint8)).save(src)
        shutil.copy(HERE / "prior.jgw", src.with_suffix(".pgw"))
        print("wrote", import_prior(HERE, src, "red_car_hot", crs="EPSG:4326"))


if __name__ == "__main__":
    main()
