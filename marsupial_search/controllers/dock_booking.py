"""Dock booking: how the UAVs share the one dock on a UGV that drives a timed route.

The UGV (:mod:`.ugv_timed_route`) commits to a road route with an arrival time at each
node, and broadcasts it. Positions along it are *route indices*. A UAV books a landing at
a route index; the UGV adds a landing stop there and, once that UAV's battery is swapped,
a take-off stop further along. The landings take turns, so each sortie searches the stretch of route
between its take-off and its landing. The landing point and time are fixed before the UAV
takes off, so a sortie needs no messages in flight.

Messages
    ``"status"`` (every robot, every step, broadcast): position, mode, energy, its own new
        sensor updates, road nodes reached and the sighting it knows of.
        The UGV adds ``"holding"`` (the stop it is stationary for: UAV and kind) and, when it
        changes and every ``relay_period_s``, ``"plan"``: the route from the current index,
        its arrival times, the *pin* (last route index with a promised stop: the route is
        fixed up to here), the queue of accepted bookings with their tours, the take-off
        stop of each docked UAV, the UAVs it has written off and the road-map changes it knows
        (``"map"``: blocked nodes, and nodes and edges missing from the prior map).
        A UAV adds ``"map"``: the road-map changes it knows and the UGV's last plan did not,
        so it reports what it finds until the UGV has it; and in flight ``"free"``: where and
        when its tour ends and the energy it can spend after that, so a UGV running late can
        meet it elsewhere (``ugv_timed_route``).
    ``"book"`` (UAV → UGV): a :class:`Booking`, re-sent until it shows up in the queue.
        The UGV accepts a booking planned on its current route ``version`` that lands after
        the pin; accepting bumps the version, so bookings planned on the old route are
        refused and those UAVs plan again. Bookings only append: an accepted one never moves.
    ``"sync"`` (UAV → UGV after landing, and back, re-sent every ``relay_period_s`` until it
        comes back): the UAV's belief map; the UGV fuses it (``BeliefMap.fuse``: the looks by
        element-wise minimum, the uncertain sightings by union) and returns the fused map, so the
        next tour is planned on what every UAV has reported.

    Every robot relays the other robots' latest ``"status"`` (``core.Relay``: what a neighbour
    lacks by more than ``relay_period_s``), so a robot out of range of another may still hear it
    through a robot in between. A status sent within ``stale_s``, heard directly or relayed,
    keeps a robot *in touch*.

Standby UAVs
    A UAV whose status says ``"standby"`` (``uav_near_scout``) stays on the dock until the UGV calls
    it: a take-off stop listed in the plan's ``"calls"`` (``"for"``: the UAV it makes room for;
    ``"xy"``: a blocked node to scout). It books its landing wherever the dock is free (the
    plan's ``"busy"``: the route index ranges each UAV is on the dock), and the UGV adds no
    take-off after it. The other UAVs book after the pin and from ``"free_from"`` (when a
    standby UAV on the dock can leave it), and share the landing slots (``"standby"`` lists
    the standby UAVs).

A UAV out of touch with the UGV
    waits at its landing node, where the UGV meets it (``ugv_timed_route``), or a standby UAV the
    UGV sends brings it the new plan (``ugv_timed_route``'s messenger).

:class:`BookingUav` is the UAV side of the protocol: booking, take-off, flight, landing and
sync. A UAV policy subclasses it and implements :meth:`BookingUav.plan_sortie`, which picks
the landing and the tour flown on the way to it.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from marsupial_search.core import (
    BeliefMap,
    Command,
    Dock,
    GoToPoint,
    GraphKnowledge,
    Hold,
    MissionSetup,
    RobotController,
    RobotMode,
    RobotObservation,
    RobotState,
    RobotType,
    Relay,
    Transmit,
    Undock,
    register_payload_type,
)

from .common import dist
from .sortie_planner import SortieConfig

STATUS, BOOK, SYNC = "status", "book", "sync"
LAND, TAKEOFF = "land", "takeoff"


@dataclass
class DockBookingConfig(SortieConfig):
    """Settings the UGV and UAV policies of a team should agree on: ``slot_s``,
    ``stop_margin_s`` and ``uav_reserve_fraction`` set the landing spacing
    (:func:`slot_spacing`) on both sides."""
    slot_s: float = 0.0  # spacing of booked landings (0: automatic, see slot_spacing)
    stop_margin_s: float = 3.0  # planned on top of each landing and take-off
    # Relay the other robots' latest status to a neighbour whose copy is more than this much older (core.relay);
    # also how often the UGV re-sends an unchanged plan and a docked UAV re-sends its belief until it is fused
    relay_period_s: float = 5.0
    stale_s: float = 10.0  # another robot's status older than this: out of touch (do not plan or land on it)


@dataclass
class BookingUavConfig(DockBookingConfig):
    plan_lead_s: float = 30.0  # a docked UAV books its next sortie this long before its take-off
    dock_retry_s: float = 3.0  # wait after a rejected or aborted landing
    max_landing_risk: float = 1.0  # land only where the UGV's plan gives at least 1 - this chance of no long detour on its way (1: anywhere)
    # > 0: in flight, detour to the nearest frontier (SortiePlanner.frontiers: a road node found missing from the
    # map that no robot has looked at) within this distance, if it can still land on time with its reserve, so a
    # road it finds it follows. 0: off
    trace_frontiers_m: float = 150.0


@register_payload_type
@dataclass(frozen=True)
class Booking:
    """A UAV's request to land on the UGV, planned on route ``version``."""
    uav: str
    plan_id: int
    version: int
    land_idx: int  # route index of the landing node
    t_land: float  # the UAV is at the landing node by then
    e_land: float  # energy it expects to land with
    slack_s: float  # hover it can afford beyond t_land
    tour: tuple[int, ...]  # UAV-grid nodes (other UAVs skip them)


@dataclass(frozen=True)
class Sortie:
    """A UAV policy's choice for its next sortie (:meth:`BookingUav.plan_sortie`)."""
    land_idx: int  # route index of the landing node
    t_land: float  # when the UAV is at the landing node: the UGV's arrival time there
    e_land: float  # energy it expects to land with
    slack_s: float  # hover it can afford beyond t_land
    tour: tuple[int, ...]  # UAV-grid nodes to fly, in order, before the landing node


def slot_spacing(setup: MissionSetup, cfg: DockBookingConfig, n_uav: int) -> float:
    """Landing spacing: a full sortie plus a stay on the dock (landing, battery swap, take-off),
    shared by ``n_uav`` UAVs, and never shorter than one stay. ``cfg.slot_s`` overrides it."""
    if cfg.slot_s > 0:
        return cfg.slot_s
    uav = setup.robots[setup.robots_of(RobotType.UAV)[0]]
    e, dock = uav.energy, setup.docking
    sortie = (1.0 - cfg.uav_reserve_fraction) * e.capacity / (e.idle_power + e.energy_per_m * uav.speed)
    stay = dock.dock_duration_s + dock.swap_duration_s + dock.undock_duration_s + 2 * cfg.stop_margin_s
    return max(stay, (sortie + stay) / max(n_uav, 1))


# ------------------------------------------------------------------- both sides


class BookingRobot(RobotController):
    """Belief and ``"status"`` gossip shared by the UGV and UAV sides."""

    config_cls: type = DockBookingConfig

    def __init__(self, config: Optional[DockBookingConfig] = None):
        self.cfg = config or self.config_cls()

    def reset(self, robot_id: str, setup: MissionSetup) -> None:
        self.rid, self.setup = robot_id, setup
        self.spec = setup.robots[robot_id]
        self.type = self.spec.robot_type
        self.graph = setup.graphs[self.type]
        self.belief = BeliefMap(setup.grid, setup.prior, setup.layer_fractions, setup.sightings)
        self.roads = GraphKnowledge(setup.graphs[RobotType.UGV])  # the road map and the changes found to it
        self.road = self.roads.graph  # the current road map
        self.road_visited = np.zeros(self.road.n_nodes, dtype=bool)
        self.peers: dict[str, dict[str, Any]] = {}
        self.relay = Relay(robot_id, self.cfg.relay_period_s, self.cfg.relay_period_s)
        self.started = False
        self._new_visited: list[int] = []
        self._new_updates: list = []
        self.hidden: tuple[int, ...] = ()  # road nodes in sensor range it cannot make out (TraversabilityUpdate.hidden)
        self._done = False

    def is_done(self) -> bool:
        return self._done

    def step(self, obs: RobotObservation) -> list[Command]:
        s, now = obs.state, obs.time
        if not self.started:
            self.started = True
            self._start(s)
        for upd in obs.belief_updates:
            self.belief.apply(upd)
            self._new_updates.append(upd)
        for upd in obs.map_updates:
            self.roads.add(upd.blocked, upd.new_nodes, upd.new_edges, upd.rendezvous)
            self.hidden = upd.hidden
        if self.type == RobotType.UGV:
            reached = list(s.nodes_reached) + ([s.node] if s.node is not None else [])
            self._mark_visited(reached)
            self._new_visited += reached
        for msg in obs.messages(STATUS):
            self._receive(msg.sender, msg.payload, msg.sent_time, now)
        cmds: list[Command] = []
        self._step(s, now, obs, cmds)
        status = {"type": self.type.value, "pos": s.position, "mode": s.mode.value, "energy": s.energy,
                  "energy_fraction": s.energy_fraction, "visited": self._new_visited, "updates": self._new_updates,
                  "sighting": self.belief.detection_xy, "done": self._done, **self._status_extra(s, now)}
        report = self._map_report()
        if report is not None:
            status["map"] = report
        if self.hidden:  # so a robot inferring from its position what it saw open leaves these out
            status["hidden"] = list(self.hidden)
        self.relay.update(self.rid, now, _relayable(status))
        status["clock"] = self.relay.clock()
        out = self.relay.outgoing(now)
        if out:
            status["relay"] = out
        self._new_visited, self._new_updates = [], []
        cmds.append(Transmit(STATUS, status))
        return cmds

    def _receive(self, sender: str, p: dict, t: float, now: float) -> None:
        """A status heard directly, and the statuses of other robots it relays (those newer than held)."""
        if self.relay.update(sender, t, _relayable(p)):
            self._ingest(sender, p, t)
        else:  # a newer copy came relayed: keep its state, but this step's belief updates still count
            v, rec = self.relay.records[sender]
            self._ingest(sender, {**rec, "updates": p["updates"], "visited": p["visited"]}, v)
        self.relay.heard(sender, p.get("clock", {}), now)
        for origin, (v, rec) in p.get("relay", {}).items():
            if origin != self.rid and self.relay.update(origin, v, rec):
                self._ingest(origin, self.relay.records[origin][1], v)

    def _ingest(self, sender: str, p: dict, t: float) -> None:
        self.peers[sender] = {**p, "t": t}
        for upd in p["updates"]:
            self.belief.apply(upd)
        if "map" in p:
            self.roads.add(**p["map"])
        if p["type"] == RobotType.UGV.value:
            self._mark_visited(p["visited"])
        if p["sighting"] is not None and self.belief.detection_xy is None:
            self.belief.detection_xy = tuple(p["sighting"])

    def _fuse(self, payload: dict) -> None:
        """Fuse a ``"sync"`` belief map and sightings into this robot's belief."""
        self.belief.fuse(payload)

    def _mark_visited(self, nodes: list[int]) -> None:
        if nodes and max(nodes) >= len(self.road_visited):
            self.road_visited = np.pad(self.road_visited, (0, max(nodes) + 1 - len(self.road_visited)))
        self.road_visited[nodes] = True

    def _check_map(self, s: RobotState, now: float) -> None:
        """Once the road map has changed: plan on the new one (``_map_changed``)."""
        if self.road is self.roads.graph:
            return
        self.road = self.roads.graph
        if self.road.n_nodes > len(self.road_visited):
            self.road_visited = np.pad(self.road_visited, (0, self.road.n_nodes - len(self.road_visited)))
        self._map_changed(s, now)

    def _map_changed(self, s: RobotState, now: float) -> None: ...

    def _map_report(self) -> Optional[dict]:
        """Road-map changes to put in the status (None: nothing to report)."""
        return None

    def _start(self, s: RobotState) -> None: ...

    def _step(self, s: RobotState, now: float, obs: RobotObservation, cmds: list) -> None: ...

    def _status_extra(self, s: RobotState, now: float) -> dict:
        return {}


def _relayable(status: dict) -> dict:
    """The part of a status that may be applied more than once: without this step's belief updates
    and road nodes reached, nor the relay fields."""
    out = {k: v for k, v in status.items() if k not in ("clock", "relay")}
    out["updates"], out["visited"] = [], []
    return out


# --------------------------------------------------------------------- UAV side


class BookingUav(BookingRobot):
    """The UAV side of dock booking. Books a landing on the UGV's route, takes off when the UGV
    holds for it, flies the booked tour and lands in turn. Subclasses choose the sortie."""

    config_cls = BookingUavConfig
    standby = False  # True: stays on the dock until the UGV calls it (see the module docstring)

    def reset(self, robot_id: str, setup: MissionSetup) -> None:
        super().reset(robot_id, setup)
        ugvs = setup.robots_of(RobotType.UGV)
        if len(ugvs) != 1:
            raise ValueError(f"{self.name} supports exactly one UGV")
        self.ugv = ugvs[0]
        self.n_uav = len(setup.robots_of(RobotType.UAV))
        self.phase = "airborne"  # docked | airborne (no booking) | sortie | landing | lost
        self.plan: Optional[dict] = None  # the UGV's latest route broadcast (+ "t")
        self.pending: Optional[Booking] = None
        self.booking: Optional[dict] = None  # accepted: the UGV's queue entry
        self.waypoints: list[tuple[float, float]] = []
        self.tour: list[int] = []
        self.plan_count = 0
        self.docked_at = -np.inf
        self.synced = True
        self.last_sync = -np.inf
        self.next_dock_try = 0.0
        self.dock_tries = 0
        self.t0 = 0.0
        self.ugv_roads = GraphKnowledge(setup.graphs[RobotType.UGV])  # the road-map changes the UGV's plan had

    @abstractmethod
    def plan_sortie(self, start, t_start: float, energy: float, now: float) -> Optional[Sortie]:
        """The next sortie on the UGV's route ``self.plan``, taking off from ``start`` at
        ``t_start`` with ``energy`` (or now from where the UAV hovers). None: nothing to book yet.

        ``self.plan`` holds (route indices are absolute; the lists start at index ``cur``):
        ``nodes`` and ``arrive`` (road nodes and the UGV's arrival at each), ``pin`` (land
        after it), ``last_land`` (latest booked landing time, or None), ``queue`` (accepted
        bookings: ``uav``, ``t_land``, ``tour``, ...) and ``lost`` (UAVs written off)."""

    def _start(self, s: RobotState) -> None:
        self.phase = "docked" if s.mode == RobotMode.DOCKED else "airborne"

    def _open_handover(self) -> None:
        """``rendezvous_points_only``: the UGV's plan offers a hand-over (``"handover"``: the pin's route
        index and when the take-off there is done). Unless that take-off is this UAV's, it may land
        there from then: the plan's pin is put one index back and that index's time to then."""
        h = self.plan.get("handover")
        if h is None or any(u == self.rid and i == h[0] for u, (i, _) in self.plan["takeoffs"].items()):
            return
        k = h[0] - self.plan["cur"]
        if 0 <= k < len(self.plan["arrive"]):
            arr = list(self.plan["arrive"])
            arr[k] = max(arr[k], h[1])
            self.plan.update(arrive=arr, pin=h[0] - 1)

    def _rv(self) -> np.ndarray:
        """Per local index of the UGV's route ``self.plan``: may the UAV land there? (Everywhere,
        unless the plan lists the rendezvous points: ``DockingSpec.rendezvous_points_only``.)"""
        n = len(self.plan["nodes"])
        if "rv" not in self.plan:
            return np.ones(n, dtype=bool)
        ok = np.zeros(n, dtype=bool)
        ok[[i for i in self.plan["rv"] if i < n]] = True
        return ok

    def _ingest(self, sender: str, p: dict, t: float) -> None:
        super()._ingest(sender, p, t)
        if sender == self.ugv and "plan" in p:
            self.plan = {**p["plan"], "t": t}
            self._open_handover()
            if "map" in p["plan"]:
                self.roads.add(**p["plan"]["map"])
                self.ugv_roads.add(**p["plan"]["map"])

    def _map_report(self) -> Optional[dict]:
        news = self.roads.changes(exclude=self.ugv_roads)
        return news if any(news.values()) else None

    def _status_extra(self, s: RobotState, now: float) -> dict:
        out = {"home": self.ugv, "phase": self.phase}
        if self.standby:
            out["standby"] = True
        if self.phase == "sortie" and self.waypoints:  # when and where its tour ends, and the energy left to meet the UGV
            e, v = self.spec.energy, self.spec.speed
            pts = [s.position] + self.waypoints
            length = sum(dist(a, b) for a, b in zip(pts, pts[1:]))
            spare = s.energy - e.travel_cost(length, v) - e.hover_cost(self.setup.docking.dock_duration_s) \
                - self.cfg.uav_reserve_fraction * e.capacity
            out["free"] = (*self.waypoints[-1], now + length / v, spare)
        return out

    # ---------------------------------------------------------------- step
    def _step(self, s: RobotState, now: float, obs: RobotObservation, cmds: list) -> None:
        if s.mode == RobotMode.DEPLETED:
            self.phase = "lost"
        if self.phase == "lost":
            return
        self._check_map(s, now)
        gs = self.peers.get(self.ugv)
        self._done = gs is not None and gs["done"]
        self._check_booking(now)

        if self.phase == "landing":
            if s.mode == RobotMode.DOCKED:
                self.phase, self.docked_at, self.synced = "docked", now, False
                self.dock_tries, self.booking = 0, None  # spent: its take-off is in the UGV's "takeoffs"
            elif s.mode == RobotMode.ACTIVE:  # rejected or aborted: the UGV may be late
                self.dock_tries += 1
                self.phase = "sortie"
                self.next_dock_try = now + min(30.0, self.cfg.dock_retry_s * 2 ** (self.dock_tries - 1))
        if self.phase == "docked":
            if s.mode == RobotMode.ACTIVE:  # took off
                self._launched(now)
            else:
                self._step_docked(s, now, obs, gs, cmds)
                return
        if self.phase == "airborne":
            self._step_airborne(s, now, cmds)
        if self.phase == "sortie":
            self._step_sortie(s, now, gs, cmds)

    def _check_booking(self, now: float) -> None:
        """Pending booking: accepted once it is in the UGV's queue; dropped if the route moved on."""
        if self.plan is None:
            return
        mine = next((b for b in self.plan["queue"] if b["uav"] == self.rid), None)
        if self.pending is not None:
            if mine is not None and mine["plan_id"] == self.pending.plan_id:
                self.booking, self.pending = mine, None
            elif self.plan["version"] != self.pending.version:
                self.pending = None
        elif self.booking is not None and mine is not None and mine["plan_id"] == self.booking["plan_id"]:
            if self.phase == "sortie" and mine["land_node"] != self.booking["land_node"]:  # moved off a blocked node
                self.waypoints[-1] = tuple(self.road.positions[mine["land_node"]])
            self.booking = mine  # the UGV may have re-timed it (a detour)
        elif self.booking is not None and mine is None and self.phase == "sortie":
            self.booking, self.phase = None, "airborne"  # the UGV gave up on it: book again

    def _launched(self, now: float) -> None:
        self.t0 = now
        if self.booking is not None and self.booking["t_land"] > now:
            self._fly(self.booking)
        else:
            self.booking, self.phase = None, "airborne"

    def _fly(self, booking: dict) -> None:
        self.phase = "sortie"
        self.tour = list(booking["tour"])
        air = self.setup.graphs[RobotType.UAV]
        k = tuple(self.road.positions[booking["land_node"]])
        self.waypoints = [tuple(air.positions[n]) for n in self.tour] + [k]

    def _book(self, start, t_start: float, energy: float, now: float) -> None:
        """Plan the next sortie and make it the pending booking."""
        sortie = self.plan_sortie(start, t_start, energy, now)
        if sortie is None:
            return
        self.plan_count += 1
        self.pending = Booking(self.rid, self.plan_count, self.plan["version"], sortie.land_idx, sortie.t_land,
                               sortie.e_land, sortie.slack_s, sortie.tour)

    def _slot(self, p: dict) -> float:
        n = max(self.n_uav - len(set(p["lost"]) | set(p["standby"])), 1)  # the UAVs that book sorties take turns
        return slot_spacing(self.setup, self.cfg, n)

    def _takeoff(self, p: dict) -> Optional[tuple[int, float]]:
        """This UAV's next take-off stop in the UGV's plan ``p``: (route index, ready), or None."""
        return p["takeoffs"].get(self.rid)

    def _may_undock(self) -> bool:
        """Take off now that the UGV holds for this UAV's take-off (and its battery is swapped)? With
        ``DockingSpec.rendezvous_points_only``, only with a landing booked: it books none it cannot
        reach (e.g. no rendezvous point near enough on the UGV's route), and stays on."""
        return self.booking is not None or not self.setup.docking.rendezvous_points_only

    # --------------------------------------------------------------- docked
    def _step_docked(self, s: RobotState, now: float, obs: RobotObservation, gs: Optional[dict],
                     cmds: list) -> None:
        for msg in obs.messages(SYNC):
            if msg.sender == self.ugv and msg.payload["ack"] >= self.docked_at:
                self._fuse(msg.payload)
                self.synced = True
        if not self.synced and now - self.last_sync >= self.cfg.relay_period_s:
            cmds.append(Transmit(SYNC, self.belief.sync_payload(), to=(self.ugv,)))
            self.last_sync = now
        p = self.plan
        if p is None or now - p["t"] > self.cfg.stale_s:
            return
        off = self._takeoff(p)
        if off is not None and self.pending is None and self.booking is None and self.synced:
            idx, ready = off
            local = idx - p["cur"]
            if 0 <= local < len(p["arrive"]):
                t_off = max(p["arrive"][local], ready, now + s.mode_time_remaining) + self.setup.docking.undock_duration_s
                if t_off - now <= self.cfg.plan_lead_s + self.setup.docking.undock_duration_s:
                    swapped = t_off - self.setup.docking.undock_duration_s >= now + s.mode_time_remaining
                    energy = self.spec.energy.capacity if swapped else s.energy
                    pos = tuple(self.road.positions[p["nodes"][local]])
                    self._book(pos, t_off, energy, now)
        # The UGV holds at the take-off stop until this UAV has left, so a status a few seconds old is enough.
        h = gs.get("holding") if gs is not None and now - gs["t"] <= self.cfg.stale_s else None
        if h is not None and h["uav"] == self.rid and h["kind"] == TAKEOFF and s.mode == RobotMode.DOCKED \
                and s.mode_time_remaining <= 0 and self._may_undock():  # swap done
            cmds.append(Undock())
        if self.pending is not None:
            cmds.append(Transmit(BOOK, self.pending, to=(self.ugv,)))

    # -------------------------------------------------------------- airborne
    def _step_airborne(self, s: RobotState, now: float, cmds: list) -> None:
        """No booking yet: hover and book from here (out of touch with the UGV: fly to where it was last heard)."""
        if self.booking is not None:
            self._fly(self.booking)
            return
        p = self.plan
        fresh = p is not None and now - p["t"] <= self.cfg.stale_s
        gs = self.peers.get(self.ugv)
        if not fresh and gs is not None and dist(s.position, gs["pos"]) > 0.5 * self.setup.docking.dock_tolerance_m:
            if s.goal_point is None or dist(s.goal_point, gs["pos"]) > 0.5:  # out of touch: towards the UGV
                cmds.append(GoToPoint(tuple(gs["pos"])))
        elif s.goal_point is not None or s.moving:
            cmds.append(Hold())
        if self.pending is None and fresh:
            self._book(s.position, now, s.energy, now)
        if self.pending is not None:
            cmds.append(Transmit(BOOK, self.pending, to=(self.ugv,)))

    # --------------------------------------------------------------- flight
    def _step_sortie(self, s: RobotState, now: float, gs: Optional[dict], cmds: list) -> None:
        b = self.booking
        if not self._margin_ok(s, now):
            self.waypoints, self.tour = self.waypoints[-1:], []
        while len(self.waypoints) > 1 and dist(s.position, self.waypoints[0]) < 0.5:
            self.waypoints.pop(0)
            self.tour.pop(0)
        fresh = gs is not None and now - gs["t"] <= self.cfg.stale_s
        h = gs.get("holding") if fresh else None
        waiting = h is not None and h["uav"] == self.rid and h["kind"] == LAND  # the UGV holds for this UAV
        # Tour done and the UGV waits for it: straight to the UGV, wherever it is.
        target = tuple(gs["pos"]) if waiting and len(self.waypoints) == 1 else self.waypoints[0]
        if dist(s.position, target) >= 0.5:
            if s.goal_point is None or dist(s.goal_point, target) > 0.5:
                cmds.append(GoToPoint(target))
            return
        # At the landing node: land once the UGV holds there for this UAV (or, with no radio, is due).
        # With a radio, a UAV out of touch waits: the UGV meets it within radio range (ugv_timed_route).
        here = waiting and dist(gs["pos"], s.position) <= 0.5 * self.setup.docking.dock_tolerance_m
        due = self.setup.radio_range_m is None and now >= b["t_land"] + 2 * self.setup.dt
        if (here or due) and now >= self.next_dock_try:
            cmds.append(Dock(self.ugv))
            self.phase = "landing"

    def _margin_ok(self, s: RobotState, now: float) -> bool:
        """Can the UAV still fly the rest of its tour, wait for the UGV and land, with half the energy
        kept in reserve (``uav_reserve_fraction``) to spare: the tour was planned to keep all of it, so
        the rest covers flying more or waiting longer than planned."""
        e = self.spec.energy
        pts = [s.position] + self.waypoints
        length = sum(dist(a, b) for a, b in zip(pts, pts[1:]))
        arrive = now + length / self.spec.speed
        hover = max(0.0, self.booking["t_land"] - arrive) + self.setup.docking.dock_duration_s
        need = e.travel_cost(length, self.spec.speed) + e.hover_cost(hover)
        return s.energy - need >= 0.5 * self.cfg.uav_reserve_fraction * e.capacity
