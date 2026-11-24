"""UAV policy ``uav_far_scout``: a UAV flying high that searches the wider area round the UGV.

Speaks :mod:`.dock_booking` and books its own sorties. It is the counterpart of
``uav_near_scout``, which flies low and waits on the dock until the UGV calls it: give this one
the larger sensor range (``FleetConfig.uav_sensor_ranges``). With a standby UAV on the team, it
gets every landing slot.

It plans its sorties as ``uav_greedy_tour`` does (the landing slot, then a greedy chain tour
scoring each next UAV-grid node by ``belief / (distance + offset)``), on the belief weighed to
complement the UGV and the near scout:

Near the route (``near_ugv_route_m``, 0: off)
    Belief close to the UGV's route (the stretch it drives during a full sortie from take-off)
    counts less: ``near_ugv_route_weight`` on it, rising to full at ``near_ugv_route_m``. The UGV sweeps
    it, and the near scout searches there while this UAV is on the dock. On 30 large maps with
    road mismatches it cut the expected time to find by 13.5 ± 8.0 min.

Road reconnaissance and a confirmation-delay weight were tried as well, and removed: they showed
no gain (``controllers.md``, *Tried and removed*).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from marsupial_search.core import MissionSetup

from .dock_booking import BookingUavConfig
from .uav_greedy_tour import GreedyTourUav


@dataclass
class FarScoutUavConfig(BookingUavConfig):
    near_ugv_route_m: float = 300.0  # belief this close to the UGV's route counts less (0: off) ...
    near_ugv_route_weight: float = 0.25  # ... this much on the route, rising to full at near_ugv_route_m


class FarScoutUav(GreedyTourUav):
    name = "uav_far_scout"
    config_cls = FarScoutUavConfig

    def reset(self, robot_id: str, setup: MissionSetup) -> None:
        super().reset(robot_id, setup)
        X, Y = setup.grid.cell_centers()
        self.cells = np.stack([X.ravel(), Y.ravel()], axis=1)
        e = self.spec.energy  # a full sortie: how long the UGV drives while it is away
        self.sortie_s = max(self.planner.energy_budget(e.capacity), 0.0) / (e.idle_power + e.energy_per_m * self.spec.speed)

    def _ahead(self, t_start: float) -> np.ndarray:
        """The road nodes the UGV's route passes during a full sortie from ``t_start``."""
        nodes, arr = np.asarray(self.plan["nodes"], int), np.asarray(self.plan["arrive"], float)
        return nodes[(arr >= t_start) & (arr <= t_start + self.sortie_s)]

    def _tour_mass(self, m: np.ndarray, t_start: float) -> np.ndarray:
        cfg = self.cfg
        if cfg.near_ugv_route_m <= 0:
            return m
        ahead = self._ahead(t_start)
        if not len(ahead):
            return m
        d, _ = cKDTree(self.road.positions[ahead]).query(self.cells)
        return m * (cfg.near_ugv_route_weight + (1.0 - cfg.near_ugv_route_weight) * np.clip(d / cfg.near_ugv_route_m, 0.0, 1.0))
