"""Real maps: build a map folder (``marsupial_search.sim.map_dir``) from OpenStreetMap, and check it.

Research-side, like ``sim``: controllers never import it. Standard library, numpy, scipy, PyYAML and
Pillow only (no GIS stack). ``scripts/build_real_map.py`` is the command line.
"""

from .build import AreaConfig, build_map
from .report import map_report
