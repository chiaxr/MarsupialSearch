"""The radio wire format (core.radio.MsgpackCodec): every payload type round-trips exactly, what is
not allowed is refused, and real missions' messages decode as pickle would give them."""

import dataclasses
import enum
import pickle

import msgpack
import numpy as np
import pytest

import marsupial_search.controllers  # noqa: F401  (registers Booking)
from marsupial_search.controllers import make_team
from marsupial_search.controllers.dock_booking import Booking
from marsupial_search.core import (
    Layer,
    LocalBeliefUpdate,
    MsgpackCodec,
    PayloadError,
    RobotType,
    payload_types,
    register_payload_type,
)
from marsupial_search.core.belief import SightingEvent
from marsupial_search.core.radio import WIRE_VERSION
from marsupial_search.sim import SimConfig, Simulator, generate_scenario
from marsupial_search.sim.config_io import DEFAULT_TEAMS
from marsupial_search.sim.radio import RadioConfig
from marsupial_search.sim.scenario_bases import small

CODEC = MsgpackCodec()


def same(a, b, path="") -> None:
    """``a`` and ``b`` equal, with the same types throughout (tuple is not list, np.float64 is not float)."""
    assert type(a) is type(b), f"{path}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, dict):
        assert list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            same(getattr(a, f.name), getattr(b, f.name), f"{path}<{type(a).__name__}>.{f.name}")
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b), path
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def roundtrip(payload):
    out = CODEC.decode(CODEC.encode(payload))
    same(payload, out)
    return out


# --------------------------------------------------------------- round trips
@pytest.mark.parametrize("payload", [
    None, True, False, 0, -7, 2 ** 62, 1.5, float("inf"), "uav0", "", b"\x00\x01",
    [], (), [1, (2, 3)], ((1.0, 2.0),), {"a": 1, "b": [None]}, {3: (1.0, 2.0), 7: (0.5, 0.25)}, {(1, 2): 3},
    np.float64(0.1), np.float32(2.5), np.int64(3), np.bool_(True),
    np.zeros((3, 4, 5), np.float32), np.arange(6, dtype=np.int64).reshape(2, 3), np.array([True, False]),
    np.zeros((0, 2)), np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    RobotType.UAV, Layer.GROUND,
])
def test_values_round_trip_with_their_types(payload):
    roundtrip(payload)


def test_float_nan_and_big_endian_arrays():
    out = CODEC.decode(CODEC.encode(float("nan")))
    assert isinstance(out, float) and np.isnan(out)
    big = np.arange(4, dtype=">f8")
    out = CODEC.decode(CODEC.encode(big))
    assert out.dtype == np.dtype("float64") and out.dtype.isnative
    np.testing.assert_array_equal(out, big)


def test_decoded_arrays_are_writable_copies():
    a = np.ones(3)
    out = CODEC.decode(CODEC.encode({"a": a}))["a"]
    out[0] = 5.0
    assert out.flags.writeable and a[0] == 1.0


def test_registered_dataclasses_round_trip():
    upd = LocalBeliefUpdate("uav1", RobotType.UAV, 12.5, 3, 4, np.random.default_rng(0).random((3, 2, 2)),
                            detection_xy=(np.float64(1.0), np.float64(2.0)), sightings=((1.0, 2.0),), scores=(0.7,))
    ev = SightingEvent("uav1", 3.0, 1, 2, np.zeros((3, 1, 1)), ((5.0, 6.0),), (1.2,))
    book = Booking("uav0", 2, 5, 7, 100.0, 1500.0, 30.0, (1, 2, 3))
    out = roundtrip({"updates": [upd], "events": [ev], "book": book})
    assert out["events"][0].key == ev.key
    assert {"Booking", "LocalBeliefUpdate", "SightingEvent", "RobotType"} <= set(payload_types())


def test_the_wire_format_is_plain_msgpack_after_the_version_byte():
    data = CODEC.encode({"pos": [1.0, 2.0], "type": "ugv"})
    assert data[0] == WIRE_VERSION
    assert msgpack.unpackb(data[1:]) == {"pos": [1.0, 2.0], "type": "ugv"}  # (no extension types needed)


# ------------------------------------------------------------------- refusals
@dataclasses.dataclass
class _Unregistered:
    x: int = 0


class _MyInt(int):
    pass


class _Colour(enum.Enum):
    RED = 1


@pytest.mark.parametrize("payload, match", [
    ({1, 2}, "not allowed"),
    (object(), "not allowed"),
    (_Unregistered(), "register"),
    (_Colour.RED, "register"),
    (_MyInt(3), "subclass"),
    (np.array([object()]), "dtype"),
    (np.array(["a"]), "dtype"),
    (np.complex128(1j), "dtype"),
    (2 ** 70, "64-bit"),
])
def test_unsupported_payloads_are_refused(payload, match):
    with pytest.raises(PayloadError, match=match):
        CODEC.encode(payload)


@pytest.mark.parametrize("data, match", [
    (b"", "empty"),
    (bytes([WIRE_VERSION + 1]) + msgpack.packb(1), "version"),
    (bytes([WIRE_VERSION]) + msgpack.packb(msgpack.ExtType(9, b"\x90")), "extension type 9"),
    (bytes([WIRE_VERSION]) + msgpack.packb(msgpack.ExtType(3, msgpack.packb(["Nope", {}]))), "unknown payload type"),
    (bytes([WIRE_VERSION]) + msgpack.packb(msgpack.ExtType(3, msgpack.packb(["Booking", {"evil": 1}]))), "no fields"),
    (bytes([WIRE_VERSION]) + msgpack.packb(msgpack.ExtType(2, msgpack.packb(["|O", [1], b"x" * 8]))), "dtype"),
    (bytes([WIRE_VERSION]) + b"\xc1", "decode"),
])
def test_bad_messages_are_refused(data, match):
    with pytest.raises(PayloadError, match=match):
        CODEC.decode(data)


def test_a_pickle_is_not_run():
    class Boom:
        def __reduce__(self):
            return (exec, ("raise SystemExit('ran')",))

    with pytest.raises(PayloadError):
        CODEC.decode(bytes([WIRE_VERSION]) + pickle.dumps(Boom()))


def test_registration_is_by_unique_name():
    @dataclasses.dataclass
    class Booking:  # noqa: F811  (another class with a taken name)
        x: int = 0

    with pytest.raises(ValueError, match="taken"):
        register_payload_type(Booking)
    with pytest.raises(TypeError):
        register_payload_type(int)


# ------------------------------------------------- real missions' messages
class _Checking:
    """Encodes with msgpack, and checks each message decodes as pickle's round trip does."""

    def __init__(self):
        self.n = 0

    def encode(self, payload):
        self.n += 1
        data = CODEC.encode(payload)
        same(pickle.loads(pickle.dumps(payload)), CODEC.decode(data))
        return data

    def decode(self, data):
        return CODEC.decode(data)


@pytest.mark.parametrize("team", DEFAULT_TEAMS, ids=["greedy", "scouts"])
@pytest.mark.parametrize("variant", [
    dict(occlusion=True, target_object="hiker", road_unmapped_fraction=0.1, road_blocked_fraction=0.05),
    dict(false_alarms=True, decoys_per_km2=20.0, clutter_per_km2=5.0),
], ids=["occluded-mismatch", "false-alarms"])
def test_mission_messages_decode_as_pickle_gives_them(team, variant):
    codec = _Checking()
    for seed in (0, 1, 2):
        sc = generate_scenario(dataclasses.replace(small(seed), **variant))
        Simulator(sc, SimConfig(radio=RadioConfig(codec=codec))).run(make_team(team, {}))
    assert codec.n > 100
