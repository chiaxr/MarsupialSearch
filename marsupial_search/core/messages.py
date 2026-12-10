"""Message types exchanged between a mission controller and its environment.

The environment is the simulator during research and a deployment adapter (e.g. a
ROS node translating topics to/from these dataclasses) on hardware. Controllers
must only depend on this module, :mod:`marsupial_search.core.graph`, :mod:`marsupial_search.core.grid`,
:mod:`marsupial_search.core.belief` and :mod:`marsupial_search.core.types`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Sequence, Union

import numpy as np

from scipy.special import ndtr

from .graph import BlockageDetours, TraversabilityGraph
from .grid import GridSpec
from .types import N_LAYERS, Layer, RobotMode, RobotType

# --------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class EnergySpec:
    """Linear energy model: ``idle_power * duration + energy_per_m * distance``.

    ``idle_power`` is drawn whenever the robot is powered and not docked, so it
    covers UAV hover while waiting for a rendezvous.
    """

    capacity: float
    idle_power: float  # energy units per second
    energy_per_m: float  # additional energy units per metre travelled

    def travel_cost(self, distance: float, speed: float) -> float:
        return self.idle_power * distance / speed + self.energy_per_m * distance

    def hover_cost(self, duration: float) -> float:
        return self.idle_power * duration


@dataclass(frozen=True)
class RendezvousReach:
    """How far by road a road node may lie from the nearest rendezvous point (README §1.6).

    ``soft_m``: a landing falls due wherever the UGV is on its search route, and the UGV drives to the
    nearest rendezvous point while the UAV hovers on its slack and its reserve. Past this the search
    slows (the UGV leaves its route for them).
    ``hard_m``: half a UAV's flight on a full battery less its reserve, flying at full speed, in UGV
    driving: one UAV is always in the air (the dock takes one), so past this the UGV cannot get out and
    back before it lands. UAVs run flat, or the UGV keeps turning back and the search stalls.

    With road blockages (a share ``blocked_fraction`` of the road nodes, found from the node before),
    each blocked node met on the way costs its detour excess (:class:`~.graph.BlockageDetours`), so both
    limits shrink: by ``1 + p·ratio`` (the mean drive), or with ``confidence`` to the largest gap whose
    drive stays within the limit that often. ``loss_per_flight``: an upper bound on the share of UAV
    flights lost to blockages, at any spacing: the UGV meets them while a UAV waits for it at a booked
    landing, and a UAV out of radio contact runs flat once the detours add up to more than its slack and
    reserve. In the missions it held, 5-10 times too high (the UGV meets fewer, it skips part of its
    route, and a UAV in contact is met elsewhere)."""

    soft_m: float
    hard_m: float
    loss_per_flight: float = 0.0


def rendezvous_reach(ugv_speed: float, uav_speed: float, uav_energy: EnergySpec, reserve_fraction: float,
                     slack_s: float, blocked_fraction: float = 0.0, detours: Optional[BlockageDetours] = None,
                     confidence: Optional[float] = None, samples: int = 20_000) -> RendezvousReach:
    """:class:`RendezvousReach` from the robots' speeds, a UAV's battery, the energy it keeps in hand at
    landing (``reserve_fraction`` of its capacity) and the hover it budgets per landing (``slack_s``).

    With ``blocked_fraction`` > 0, ``detours`` (``BlockageDetours.of(road map)``) gives what a blocked
    node costs. Blocked nodes met on a drive of g metres are Poisson with mean p·g / spacing, each costing
    a detour drawn from ``detours``. ``confidence`` None: the limits over ``1 + p·ratio``; else the largest
    gap (to 5 m) whose drive is within the limit with that probability (``samples`` draws, fixed seed)."""
    e = uav_energy
    reserve = reserve_fraction * e.capacity
    hover_s = reserve / e.idle_power if e.idle_power > 0 else np.inf
    flight_s = (e.capacity - reserve) / (e.idle_power + e.energy_per_m * uav_speed)
    soft, hard = ugv_speed * (slack_s + hover_s), ugv_speed * 0.5 * flight_s
    p = blocked_fraction
    if p <= 0 or detours is None or not len(detours.detours_m) or detours.spacing_m <= 0:
        if p > 0 and detours is None:
            raise ValueError("a blocked fraction needs the map's detours (BlockageDetours.of)")
        return RendezvousReach(soft_m=soft, hard_m=hard)
    draws = _CompoundPoisson(p / detours.spacing_m, detours.detours_m, samples)
    loss = draws.tail(ugv_speed * flight_s, soft)
    if confidence is None:
        k = 1.0 + p * detours.ratio
        return RendezvousReach(soft_m=soft / k, hard_m=hard / k, loss_per_flight=loss)

    def largest(limit: float) -> float:
        lo, hi = 0.0, limit  # the drive is never shorter than the gap
        if draws.tail(lo, limit - lo) > 1.0 - confidence:
            return 0.0
        while hi - lo > 5.0:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if draws.tail(mid, limit - mid) <= 1.0 - confidence else (lo, mid)
        return lo

    return RendezvousReach(soft_m=largest(soft), hard_m=largest(hard), loss_per_flight=loss)


class _CompoundPoisson:
    """Sums of detours over a Poisson number of blocked nodes met per metre driven at ``rate``, with
    common random numbers across distances (so a longer drive never draws a shorter sum)."""

    def __init__(self, rate: float, detours: np.ndarray, samples: int):
        rng = np.random.default_rng(0)
        self.rate, self.u = rate, rng.random(samples)
        self.detours, self.rng, self.cum = detours, rng, np.zeros((samples, 1))

    def tail(self, metres: float, excess: float) -> float:
        """P(the detours met on a drive of ``metres`` add up to more than ``excess``)."""
        from scipy.stats import poisson
        n = poisson.ppf(self.u, self.rate * metres).astype(int)
        if n.max() >= self.cum.shape[1]:  # draw more detours per sample
            more = self.detours[self.rng.integers(0, len(self.detours), (len(self.u), n.max() + 1 - self.cum.shape[1]))]
            self.cum = np.hstack([self.cum, self.cum[:, -1:] + np.cumsum(more, axis=1)])
        return float(np.mean(self.cum[np.arange(len(n)), n] > excess))


@dataclass(frozen=True)
class SensorSpec:
    """A disk sensor. Each pass over a cell (the cell entering the footprint) is one look, which
    detects a target in layer ``l`` of the cell with probability ``layer_p()[l]``."""

    range_m: float
    visible_layers: tuple[Layer, ...]
    p_detect: float = 1.0  # detection probability per look in visible_layers (1 = perfect)
    layer_p_detect: tuple[tuple[Layer, float], ...] = ()  # per-layer overrides, e.g. ((Layer.GROUND, 0.3),)
    # Where it looks from: "air" or "ground" ("": ground for a UGV, air for a UAV); what that lets it
    # see is the environment's business (MissionSetup.detection)
    viewpoint: str = ""
    # From the ground, the share k of a tree's occlusion degree o that still hides a look: a look sees
    # past it with 1 - k o (parameters.md, Occlusion model). Unused from the air.
    ground_veg_occlusion: float = 0.3

    def layer_p(self) -> np.ndarray:
        """Detection probability per look, per layer: shape (N_LAYERS,)."""
        p = np.zeros(N_LAYERS)
        p[[int(l) for l in self.visible_layers]] = self.p_detect
        for l, q in self.layer_p_detect:
            p[int(l)] = q
        return p

    @property
    def seen_layers(self) -> tuple[int, ...]:
        """The layers this sensor can detect a target in (probability > 0)."""
        return tuple(int(l) for l in np.flatnonzero(self.layer_p() > 0))


@dataclass(frozen=True)
class RobotSpec:
    robot_id: str
    robot_type: RobotType
    speed: float  # m/s
    energy: EnergySpec
    sensor: SensorSpec

    @property
    def free_motion(self) -> bool:
        """Free-motion robots may fly straight to any point; others must follow graph edges."""
        return self.robot_type == RobotType.UAV


@dataclass(frozen=True)
class DockingSpec:
    dock_duration_s: float = 30.0  # landing time; UGV must stay stationary throughout
    undock_duration_s: float = 15.0  # take-off time; UGV must stay stationary throughout
    swap_duration_s: float = 60.0  # battery swap after landing: the UAV is full once it is done
    swap_while_moving: bool = True  # False: the swap only progresses while the UGV is stationary
    dock_tolerance_m: float = 3.0  # max UAV-UGV separation to start docking
    rendezvous_points_only: bool = True  # UAVs land and take off only where the UGV stands at a rendezvous point (False: anywhere)


@dataclass(frozen=True)
class SightingScores:
    """A detector's score ``s`` for what it sights: how well it matches the target.

    An object in view scores ``s = μ + ε``, ``ε ~ N(0, noise²)`` afresh on every look, and is sighted
    when ``s > threshold``. ``μ`` is the object's similarity to the target: ``target`` for the target;
    for each decoy, drawn once from ``N(decoy, decoy_spread²)`` (that car's likeness, the same on
    every pass); for each clutter sighting, afresh from ``N(clutter, clutter_spread²)``. So the target
    in view is sighted with :meth:`recall` ``(target)`` (0.9 by default), each decoy with its own
    chance, and a sighting's score tells, a little, what it is.
    """

    threshold: float = 0.0  # a sighting is reported when its score is above this
    noise: float = 1.0  # std of a score from look to look
    target: float = 1.2816  # the target's mean score (recall 0.9)
    decoy: float = 0.5  # decoys' mean scores are drawn from N(decoy, decoy_spread²) ...
    decoy_spread: float = 0.5
    clutter: float = -1.0  # ... and clutter's from N(clutter, clutter_spread²)
    clutter_spread: float = 0.5

    def recall(self, mu):
        """The chance an object of mean score ``mu`` in view is sighted."""
        return ndtr((np.asarray(mu, dtype=float) - self.threshold) / self.noise)

    def decoy_recall(self) -> float:
        """The chance a decoy in view is sighted, over the decoys' mean scores."""
        return float(ndtr((self.decoy - self.threshold) / np.hypot(self.noise, self.decoy_spread)))


@dataclass(frozen=True)
class SightingModel:
    """How a robot's sightings may be wrong, as the environment models them (a robot not given one
    sights only the target, exactly where it is).

    A look that would detect the target in a cell reports it at a position off by Gaussian error
    ``sigma_m`` (per axis), with a score (:class:`SightingScores`); and every look also reports, with
    no target there, sightings at ``false_alarms`` per square metre of the cells it covers (things a
    camera mistakes for it). Of those, ``decoys`` are things there on every pass (a parked car like
    the one sought), sighted on each pass with their own chance (their mean score's); the rest is
    clutter, there for one look only. The robot's detection map already holds the target's recall.
    :class:`~marsupial_search.core.belief.BeliefMap` weighs a sighting with them, and its score if
    ``use_scores``: a sighting near an earlier one is likelier the target where clutter is, and a
    high score likelier than a low one. With ``cue``, it weighs none: each sighting is only a place
    to check, from close up (by a robot that never sights wrongly), where such a robot can detect
    the target (``checkable``).

    Its maps are derived, not supplied: ``decoys`` from the look-alike density and the robot's
    detection map, ``false_alarms`` as the clutter plus ``decoys``
    (:func:`marsupial_search.interface.maps.sighting_model`; parameters.md, *False-sighting model*).
    """

    false_alarms: np.ndarray  # (H, W): expected false sightings per m² per look
    sigma_m: float  # std of a sighting's position error, per axis
    decoys: Optional[np.ndarray] = None  # (H, W): the part of false_alarms from decoys (None: all of it)
    scores: SightingScores = field(default_factory=SightingScores)
    use_scores: bool = True  # weigh each sighting's score (else only that it was made)
    cue: bool = False  # sightings are places to check, not evidence (the rest unused but sigma_m)
    checkable: Optional[np.ndarray] = None  # cue: (N_LAYERS, H, W) bool, where a robot that never sights wrongly can detect the target (None: everywhere)


@dataclass(frozen=True)
class MissionSetup:
    """Static information available to the team at mission start."""

    grid: GridSpec
    layer_fractions: np.ndarray  # (N_LAYERS, H, W): split of each cell's mass across layers
    prior: np.ndarray  # (H, W) global prior P(target in cell), sums to 1
    graphs: dict[RobotType, TraversabilityGraph]
    robots: dict[str, RobotSpec]
    docking: DockingSpec
    dt: float
    # Radio link range per robot type; a link needs both ends in range (None: no radio info).
    radio_range_m: Optional[dict[RobotType, float]] = None
    # Robots that end the mission on the target: by having it in sensor range (the UGV), or (a UAV
    # flying low to verify a sighting) by sighting it. Empty: no information (the UGV, as before).
    confirmers: tuple[str, ...] = ()
    # "range": a confirmer ends the mission once the target is in its sensor range (any layer);
    # "sighting": once it sights the target, a look detecting with its probability there.
    confirm_test: str = "range"
    # Per robot, shape (N_LAYERS, H, W): the chance a look by its sensor detects the target there, as
    # the environment knows it (e.g. with what hides it). A robot not in it: ``layer_p()`` everywhere.
    detection: dict[str, np.ndarray] = field(default_factory=dict)
    # Per robot whose sightings may be false or off (a UAV flying high): how (SightingModel). Its sightings
    # come as LocalBeliefUpdate.sightings. A robot not in it: a sighting is certain (``detected``).
    sightings: dict[str, SightingModel] = field(default_factory=dict)
    # (H, W) of Terrain values, for plots and statistics; no controller reads it (None: not known,
    # as in a deployment).
    terrain: Optional[np.ndarray] = None

    def robots_of(self, robot_type: RobotType) -> list[str]:
        return [rid for rid, spec in self.robots.items() if spec.robot_type == robot_type]


# -------------------------------------------------------------------- observations


@dataclass(frozen=True)
class RobotState:
    robot_id: str
    robot_type: RobotType
    position: tuple[float, float]
    mode: RobotMode
    energy: float  # current energy estimate
    energy_capacity: float
    moving: bool  # moved during the last step
    node: Optional[int]  # graph node the robot is currently at, if any
    last_node: Optional[int]  # most recently reached graph node
    nodes_reached: tuple[int, ...]  # graph nodes reached during the last step, in order
    path_remaining: tuple[int, ...]  # nodes left in the active FollowPath command
    goal_point: Optional[tuple[float, float]]  # active GoToPoint target, if any
    docked_uav: Optional[str] = None  # UGV only: UAV docked or docking/undocking on it
    host_ugv: Optional[str] = None  # UAV only: UGV it is docking/docked/undocking with
    mode_time_remaining: float = 0.0  # time left in a docking/undocking manoeuvre, or (docked) in the battery swap

    @property
    def energy_fraction(self) -> float:
        return self.energy / self.energy_capacity

    @property
    def idle(self) -> bool:
        return not self.path_remaining and self.goal_point is None


@dataclass(frozen=True)
class LocalBeliefUpdate:
    """Sensor measurement around one robot, expressed on the global grid.

    ``p_detect[l, i, j]`` is the probability that the sensor would have detected a
    target located in layer ``l`` of cell ``(row0 + i, col0 + j)``. If nothing was
    detected the Bayesian update is ``mass *= 1 - p_detect`` over the window.

    A robot with a :class:`SightingModel` reports what it sights in ``sightings`` (positions,
    each once, on the step it is made out), true or not, and the update keeps its looks; one
    without reports the target as certain: ``detected`` (every step it stays in view, with no looks).
    """

    robot_id: str
    robot_type: RobotType
    time: float
    row0: int
    col0: int
    p_detect: np.ndarray  # (N_LAYERS, h, w)
    detected: bool = False
    detection_xy: Optional[tuple[float, float]] = None
    sightings: tuple[tuple[float, float], ...] = ()  # uncertain sightings made this step (SightingModel)
    scores: tuple[float, ...] = ()  # ... and each one's score (SightingScores)


@dataclass(frozen=True)
class TraversabilityUpdate:
    """Mismatches between a graph in :class:`MissionSetup` (the prior map) and the world, found
    by one robot's sensor (only those it had not found before).

    ``blocked`` are nodes that cannot be traversed: prior nodes, or new nodes (given in ``new_nodes``
    too, with their edges). ``new_nodes`` (index -> position, indices
    from the prior graph's ``n_nodes`` on) are nodes missing from the prior map, with
    ``new_edges``: each new node's edges, and the position of a new node at their far end even
    if it is out of sensor range. :class:`~marsupial_search.core.graph.GraphKnowledge` keeps track of them.
    """

    robot_id: str
    time: float
    graph: RobotType  # whose graph: MissionSetup.graphs[graph]
    blocked: tuple[int, ...] = ()
    new_nodes: dict[int, tuple[float, float]] = field(default_factory=dict)
    new_edges: tuple[tuple[int, int], ...] = ()
    # Prior-map nodes in the robot's sensor range now that its look cannot make out (e.g. under trees):
    # whether they are blocked is not known from it. Every update carries the current set, and the
    # environment sends one whenever it changes.
    hidden: tuple[int, ...] = ()
    # Nodes missing from the prior map that this look found to be rendezvous points (open ground: a UAV
    # can dock and undock there). Only nodes the look made out; a far-end node gets its own once looked at.
    # The prior map's own are marked in it (``TraversabilityGraph.rendezvous``).
    rendezvous: tuple[int, ...] = ()


class EventType(str, Enum):
    DOCK_STARTED = "dock_started"
    DOCKED = "docked"
    DOCK_ABORTED = "dock_aborted"
    UNDOCK_STARTED = "undock_started"
    UNDOCKED = "undocked"
    UNDOCK_ABORTED = "undock_aborted"
    COMMAND_REJECTED = "command_rejected"
    PATH_BLOCKED = "path_blocked"  # the next node of a FollowPath cannot be traversed: the robot waits before it
    DEPLETED = "depleted"
    TARGET_SIGHTED = "target_sighted"  # detected by a robot that cannot end the mission
    TARGET_FOUND = "target_found"  # mission success


@dataclass(frozen=True)
class Event:
    time: float
    type: EventType
    robot_id: str
    other_id: Optional[str] = None
    detail: str = ""


@dataclass(frozen=True)
class RadioMessage:
    """A message received over the radio. ``payload`` is algorithm-defined."""

    sender: str
    topic: str  # algorithm-defined channel name, e.g. "claims", "belief", "rendezvous"
    payload: Any
    recipients: Optional[tuple[str, ...]]  # None: broadcast
    sent_time: float
    received_time: float
    size_bytes: int  # encoded payload size
    seq: int  # per-sender sequence number, for ordering and de-duplication


@dataclass(frozen=True)
class Observation:
    time: float
    robots: dict[str, RobotState]
    belief_updates: list[LocalBeliefUpdate] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    mission_complete: bool = False
    radio: dict[str, list[RadioMessage]] = field(default_factory=dict)  # inbox per receiving robot
    map_updates: list[TraversabilityUpdate] = field(default_factory=list)

    def inbox(self, robot_id: str, topic: Optional[str] = None) -> list[RadioMessage]:
        msgs = self.radio.get(robot_id, [])
        return msgs if topic is None else [m for m in msgs if m.topic == topic]

    def local_view(self, robot_id: str) -> "RobotObservation":
        """What ``robot_id`` can know without communication."""
        return RobotObservation(
            time=self.time,
            robot_id=robot_id,
            state=self.robots[robot_id],
            belief_updates=[u for u in self.belief_updates if u.robot_id == robot_id],
            events=[e for e in self.events if robot_id in (e.robot_id, e.other_id)],
            inbox=list(self.radio.get(robot_id, [])),
            mission_complete=self.mission_complete,
            map_updates=[u for u in self.map_updates if u.robot_id == robot_id],
        )


@dataclass(frozen=True)
class RobotObservation:
    """One robot's local view, the input of a decentralised :class:`RobotController`.

    It holds only the robot's own state, its own sensor updates (belief and map), events
    involving it (e.g. a dock abort on its dock), and the radio messages it received. Anything
    about other robots (positions, plans, what they have searched or found) must arrive by radio.
    """

    time: float
    robot_id: str
    state: RobotState
    belief_updates: list[LocalBeliefUpdate]
    events: list[Event]
    inbox: list[RadioMessage]
    mission_complete: bool = False
    map_updates: list[TraversabilityUpdate] = field(default_factory=list)

    def messages(self, topic: Optional[str] = None) -> list[RadioMessage]:
        return self.inbox if topic is None else [m for m in self.inbox if m.topic == topic]


# ------------------------------------------------------------------------ commands
# Motion commands persist until replaced. Dock/Undock are one-shot requests whose
# outcome is reported through events.


@dataclass(frozen=True)
class FollowPath:
    """Traverse graph nodes in order. For graph-bound robots the first node must be
    the current node, a neighbour of it, or an endpoint of the edge being driven."""

    nodes: tuple[int, ...]


@dataclass(frozen=True)
class GoToPoint:
    """Move in a straight line to a point (free-motion robots only)."""

    xy: tuple[float, float]


@dataclass(frozen=True)
class Hold:
    """Stop immediately and stay stationary (UAV: hover)."""


@dataclass(frozen=True)
class Dock:
    """UAV request to land on ``ugv_id``. Requires the UAV to be within
    ``dock_tolerance_m``, the UGV to be stationary and its dock to be free."""

    ugv_id: str


@dataclass(frozen=True)
class Undock:
    """UAV request to take off from its host UGV, which must be stationary."""


@dataclass(frozen=True)
class Transmit:
    """Send ``payload`` over the radio, to ``to`` (robot ids) or to everyone in range.

    Can be issued alongside a motion command: give the robot a list of commands.
    Delivery depends on link range, latency, loss and bandwidth; there is no ack,
    so algorithms that need reliability must re-send.
    """

    topic: str
    payload: Any
    to: Optional[tuple[str, ...]] = None


Command = Union[FollowPath, GoToPoint, Hold, Dock, Undock, Transmit]
# What a controller returns per robot: one command or several (e.g. a motion command plus Transmits).
RobotCommands = Union[Command, Sequence[Command]]
