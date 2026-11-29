"""Base scenarios: named starting points for ``ScenarioConfig`` (YAML ``scenario.base``).

A base sets the map size and the generator parameters that go with it (towns, road density,
prior); any ``ScenarioConfig`` field can then be overridden on top. Both bases use the one
fleet (``FleetConfig``): one UGV, ``uav0`` docked on it and ``uav1`` hovering over it.

* ``large`` – 5 km x 5 km, 3 towns.
* ``small`` – 1.5 km x 1.5 km, 1 town, a denser road network for its size. The UGV battery
  (about 80 min of driving) leaves the UAVs three or four sorties each, so depletion is still
  a realistic outcome.
* ``real`` – a real map (``scenario.map_dir``, a folder from ``scripts/build_real_map.py``), which
  sets the size and cell size. No trees are cleared to make rendezvous points
  (``rendezvous_guaranteed_spacing_m: 0``): the map's open ground, and its ``rendezvous`` edits,
  are all there is. Otherwise the ``ScenarioConfig`` defaults.
"""

from __future__ import annotations

from typing import Callable

from marsupial_search.core import EnergySpec

from .generator import FleetConfig, ScenarioConfig


def large(seed: int = 0) -> ScenarioConfig:
    return ScenarioConfig(name="large", seed=seed)


def small(seed: int = 0) -> ScenarioConfig:
    return ScenarioConfig(
        name="small",
        size_m=(1500.0, 1500.0),
        n_urban=1,
        urban_half_size_m=(200.0, 300.0),
        n_rural_nodes=15,
        rural_min_spacing_m=200.0,
        roadless_smoothing_m=150.0,
        n_prior_modes=3,
        prior_sigma_m=(150.0, 400.0),
        fleet=FleetConfig(
            # About 80 min of driving.
            ugv_energy=EnergySpec(capacity=34_000, idle_power=2.0, energy_per_m=1.0),
        ),
        seed=seed,
    )


def real(seed: int = 0) -> ScenarioConfig:
    return ScenarioConfig(name="real", rendezvous_guaranteed_spacing_m=0.0, seed=seed)


SCENARIO_BASES: dict[str, Callable[[int], ScenarioConfig]] = {"large": large, "small": small, "real": real}
