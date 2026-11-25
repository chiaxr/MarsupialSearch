"""UAV policy ``uav_greedy_tour``: book the next landing slot, fly a greedy chain tour to it.

Speaks :mod:`.dock_booking`; this module only chooses the sortie.

Landing (the split)
    After the pin (the last promised take-off), and ``slot_s`` after the last booked landing,
    so the UAVs land in turn and each gets the next stretch of the route. If it can't reach
    that landing node in time, the UAV takes the latest earlier one it can. Energy caps how
    late it can land. With ``max_landing_risk``, only where the UGV's plan (``ugv_ctp_route``)
    gives at least 1 - that chance of getting there with no long detour: one longer than the
    hover slack a UAV keeps, which would strand a UAV out of radio contact.

Tour
    :meth:`~.sortie_planner.SortiePlanner.chain_tour` from the take-off point to the landing
    node, arriving by the UGV's arrival time there, skipping the tours other UAVs have
    booked. Shared-layer belief counts only where the UAV is ahead of the UGV's route.

Tracing (``trace_frontiers_m``)
    In flight, the UAV detours to the nearest frontier within that distance (a road node found
    missing from the map that no robot has looked at: :meth:`~.sortie_planner.SortiePlanner.frontiers`),
    dropping tour nodes from the end as needed to land on time with its reserve. Looking at it shows
    how the road goes on, often to the next frontier nearby: so it follows the roads it finds. Each
    frontier is flown to once.

The UAV assumes every UAV on the team has its specs (``slot_spacing``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from marsupial_search.core import MissionSetup, RobotState

from .common import dist
from .dock_booking import BookingUav, Sortie
from .sortie_planner import SortiePlanner


class GreedyTourUav(BookingUav):
    name = "uav_greedy_tour"

    def reset(self, robot_id: str, setup: MissionSetup) -> None:
        super().reset(robot_id, setup)
        self.planner = SortiePlanner(setup, setup.robots[self.ugv], self.spec, self.cfg)
        self.traced: set[int] = set()  # frontiers it has detoured to (trace_frontiers_m)

    # -------------------------------------------------------------- tracing
    def _step_sortie(self, s: RobotState, now: float, gs: Optional[dict], cmds: list) -> None:
        if self.cfg.trace_frontiers_m > 0 and self.booking is not None and self._may_trace():
            self._trace_frontier(s, now)
        super()._step_sortie(s, now, gs, cmds)

    def _may_trace(self) -> bool:
        """Whether this sortie may detour to frontiers (a subclass's errand may not)."""
        return True

    def _trace_frontier(self, s: RobotState, now: float) -> None:
        """Detour to the nearest frontier within ``trace_frontiers_m`` it has not flown to yet."""
        if self.tour and self.tour[0] == -1:
            return  # on the way to one
        r = self.cfg.trace_frontiers_m
        near = [n for n in self.planner.frontiers(self.belief)
                if n not in self.traced and dist(self.road.positions[n], s.position) <= r]
        if not near:
            return
        f = min(near, key=lambda n: dist(self.road.positions[n], s.position))
        if self._detour(s, now, tuple(self.road.positions[f])):
            self.traced.add(f)

    def _detour(self, s: RobotState, now: float, xy) -> bool:
        """Fly to ``xy`` next, dropping tour nodes from the end as needed to land on time with the
        reserve; False (and no change) if it cannot."""
        wps, tour = [tuple(xy)] + self.waypoints, [-1] + self.tour
        e, v, t_land = self.spec.energy, self.spec.speed, self.booking["t_land"]

        def length():
            pts = [s.position] + wps
            return sum(dist(a, b) for a, b in zip(pts, pts[1:]))
        while len(wps) > 2 and length() > v * (t_land - now):
            del wps[-2]
            tour.pop()
        L = length()
        hover = max(0.0, t_land - now - L / v) + self.setup.docking.dock_duration_s
        if L > v * (t_land - now) or \
                s.energy - e.travel_cost(L, v) - e.hover_cost(hover) < self.cfg.uav_reserve_fraction * e.capacity:
            return False
        self.waypoints, self.tour = wps, tour
        return True

    def _map_changed(self, s: RobotState, now: float) -> None:
        self.planner.set_road(self.road)

    def plan_sortie(self, start, t_start: float, energy: float, now: float) -> Optional[Sortie]:
        p, P = self.plan, self.planner
        e, v = self.spec.energy, self.spec.speed
        nodes, arr, base = np.asarray(p["nodes"], int), np.asarray(p["arrive"], float), p["cur"]
        first = p["pin"] - base + 1  # land after the last promised take-off
        idx = np.arange(first, len(nodes))
        idx = idx[(arr[idx] > t_start) & self._rv()[idx]]
        if p["free_from"] is not None:  # a standby UAV on the dock: once it can leave
            idx = idx[arr[idx] >= p["free_from"]]
        if not len(idx):
            return None
        idx = self._safe(idx)
        budget = P.energy_budget(energy)
        flight = max(budget, 0.0) / (e.idle_power + e.energy_per_m * v)
        last = p["last_land"] if p["last_land"] is not None else now
        target = min(last + self._slot(p), t_start + flight)
        reach = self._reach(start, t_start, budget)
        if self._stay_docked(idx, reach):
            return None
        later = [i for i in idx if arr[i] >= target]
        order = ([later[0]] if later else []) + [i for i in idx[::-1] if not later or i < later[0]]
        pick = next((i for i in order if reach(i) >= 0), int(idx[0]))  # none reachable: the earliest
        return self._sortie(int(pick), start, t_start, energy, now)

    def _stay_docked(self, idx: np.ndarray, reach) -> bool:
        """``DockingSpec.rendezvous_points_only``, on the dock: no landing it can reach (``reach``) among
        route indices ``idx`` (the UGV's route may run far from any rendezvous point). It then books
        none and stays on; the UGV carries it on to the next rendezvous point (``ugv_timed_route``).
        It used to book the earliest anyway, take off and run flat waiting there."""
        return self.phase == "docked" and self.setup.docking.rendezvous_points_only \
            and not any(reach(int(i)) >= 0 for i in idx)

    def _safe(self, idx: np.ndarray) -> np.ndarray:
        """The landing indices the UGV's plan says it gets to with no long detour on the way, with
        a chance of at least 1 - ``max_landing_risk`` (none: the safest)."""
        clear = self.plan.get("clear")
        if clear is None or self.cfg.max_landing_risk >= 1.0:
            return idx
        c = np.asarray(clear)[idx]
        safe = idx[c >= 1.0 - self.cfg.max_landing_risk]
        return safe if len(safe) else idx[c >= c.max() - 1e-9]

    def _reach(self, start, t_start: float, budget: float):
        """Per local route index: the longest tour that lands there in time (-1: out of reach)."""
        p, P, v = self.plan, self.planner, self.spec.speed
        nodes, arr = np.asarray(p["nodes"], int), np.asarray(p["arrive"], float)

        def reach(i):
            tau = arr[i] - t_start
            L = min(P.max_tour_length(budget, tau), v * tau)
            return L if L >= dist(start, self.road.positions[nodes[i]]) else -1.0
        return reach

    def _tour(self, pick: int, start, t_start: float, energy: float, now: float,
              claim: Optional[np.ndarray] = None):
        """The chain tour to local route index ``pick`` (``SortiePlanner.chain_tour``: rate, nodes,
        length, value; None if out of reach), skipping the tours other UAVs have booked (and the
        UAV-grid nodes ``claim`` marks -inf)."""
        p, P = self.plan, self.planner
        nodes, arr = np.asarray(p["nodes"], int), np.asarray(p["arrive"], float)
        tau = arr[pick] - t_start
        L_max = self._reach(start, t_start, P.energy_budget(energy))(pick)
        if L_max < 0:
            return None
        claim = np.full(P.air.n_nodes, np.inf) if claim is None else claim.copy()
        for b in p["queue"]:
            if b["uav"] != self.rid and b["t_land"] > now:
                claim[list(b["tour"])] = -np.inf
        future = arr >= t_start
        t_ugv = P.ugv_sweep_times(nodes[future], arr[future] - t_start)
        k = tuple(self.road.positions[nodes[pick]])
        m = self._tour_mass(P.searchable_mass(self.belief), t_start)
        return P.chain_tour(m, t_ugv, tuple(start), k, L_max, tau, 0.0, claim, t_start)

    def _tour_mass(self, m: np.ndarray, t_start: float) -> np.ndarray:
        """The belief per (layer, cell) a tour from ``t_start`` scores (a subclass may weigh it)."""
        return m

    def _sortie(self, pick: int, start, t_start: float, energy: float, now: float,
                claim: Optional[np.ndarray] = None, tour=None) -> Sortie:
        """The sortie to local route index ``pick`` with ``tour`` (default: ``_tour``)."""
        p, cfg = self.plan, self.cfg
        e = self.spec.energy
        nodes, arr, base = np.asarray(p["nodes"], int), np.asarray(p["arrive"], float), p["cur"]
        tau = arr[pick] - t_start
        k = tuple(self.road.positions[nodes[pick]])
        tour = self._tour(pick, start, t_start, energy, now, claim) if tour is None else tour
        nodes_t, length = (list(tour[1]), tour[2]) if tour is not None else ([], dist(start, k))
        dock_s = self.setup.docking.dock_duration_s
        e_land = energy - e.energy_per_m * length - e.idle_power * (tau + dock_s)
        slack = (e_land - cfg.uav_reserve_fraction * e.capacity) / e.idle_power
        return Sortie(int(base + pick), float(arr[pick]), float(e_land), float(max(slack, 0.0)),
                      tuple(int(n) for n in nodes_t))
