"""The interface layer between the outside world (offline map tools, perception, localisation, the
dock, the radio) and the controller types in :mod:`marsupial_search.core` (TODO.md §1,
interfaces.md).

It depends on :mod:`marsupial_search.core` only: it must not import ``sim``, ``viz`` or ``realmap``,
and ``core`` and ``controllers`` must not import it (tests/test_core_and_generator.py checks both).
"""

from .inputs import (
    GROUND_ONLY,
    TARGET_CLASSES,
    DetectorCalibration,
    OcclusionMap,
    SiteInputs,
    TargetClassSpec,
    VisibilitySplit,
)
from .setup import SightingOptions, build_mission_setup, default_target_class, target_class
