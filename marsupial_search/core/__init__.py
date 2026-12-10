"""Portable core: message types, graphs, belief map and the controller interface.

Nothing in this package (or :mod:`marsupial_search.controllers`) may import :mod:`marsupial_search.sim`.
"""

from .belief import BeliefMap
from .controller import MissionController
from .graph import BlockageDetours, GraphKnowledge, TraversabilityGraph
from .grid import GridSpec
from .messages import (
    Command,
    Dock,
    DockingSpec,
    EnergySpec,
    Event,
    EventType,
    FollowPath,
    GoToPoint,
    Hold,
    LocalBeliefUpdate,
    MissionSetup,
    Observation,
    RadioMessage,
    RendezvousReach,
    RobotCommands,
    RobotObservation,
    RobotSpec,
    RobotState,
    SensorSpec,
    SightingModel,
    SightingScores,
    Transmit,
    TraversabilityUpdate,
    Undock,
    rendezvous_reach,
)
from .decentralized import DecentralizedTeam, RobotController, RobotControllerFactory
from .radio import MsgpackCodec, PayloadCodec, PayloadError, PickleCodec, payload_types, register_payload_type
from .relay import Relay
from .types import N_LAYERS, Layer, OcclusionType, RobotMode, RobotType, Terrain
from .belief import SightingEvent

# The core types robots send each other (interfaces.md §3); policies register their own.
for _cls in (LocalBeliefUpdate, SightingEvent, RobotType, RobotMode, Layer):
    register_payload_type(_cls)
del _cls
