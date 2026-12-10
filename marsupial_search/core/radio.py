"""Payload serialisation for robot-to-robot radio messages.

A radio payload is algorithm-defined: a dict of plain values, numpy arrays and a few registered
dataclasses. Each transmission is encoded once, which gives its on-air size, and decoded
separately for every recipient, so robots never share mutable objects.

:class:`MsgpackCodec` (the default) is the wire format between robots: a version byte, then
`msgpack <https://msgpack.org>`_. Plain values (``None``, bool, int, float, str, list, dict with
str or int keys) are msgpack's own; the rest travel as msgpack extension types, so any language
with a msgpack library can read them:

========  ==========  ==================================================================
ext code  Python      payload (itself msgpack)
========  ==========  ==================================================================
1         tuple       array of the items
2         ndarray     ``[dtype, shape, bytes]``: dtype a numpy type string (``"<f4"``), shape
                      an array of ints, bytes the C-order little-endian buffer
3         dataclass   ``[name, {field: value}]``: a type registered by name
                      (:func:`register_payload_type`)
4         enum        ``[name, value]``: a registered enum
5         numpy       ``[dtype, bytes]``: a numpy scalar (e.g. ``np.float64``)
========  ==========  ==================================================================

Anything else is refused when encoding, and only registered types are built when decoding:
unlike pickle, a message cannot run code on the receiver. The topics, their fields and the
registered types are in interfaces.md §3. :class:`PickleCodec` remains for tests and
Python-only experiments with trusted peers.
"""

from __future__ import annotations

import dataclasses
import enum
import pickle
from typing import Any, Protocol

import msgpack
import numpy as np

WIRE_VERSION = 1
_TUPLE, _NDARRAY, _DATACLASS, _ENUM, _NPSCALAR = 1, 2, 3, 4, 5
_ARRAY_KINDS = "biuf"  # bool, signed and unsigned ints, floats

_TYPES: dict[str, type] = {}  # registered payload types by name
_NAMES: dict[type, str] = {}


class PayloadCodec(Protocol):
    def encode(self, payload: Any) -> bytes: ...

    def decode(self, data: bytes) -> Any: ...


class PayloadError(ValueError):
    """A payload that cannot be encoded, or bytes that are not a valid message."""


def register_payload_type(cls: type, name: str | None = None) -> type:
    """Allow dataclass or enum ``cls`` in radio payloads, under ``name`` (default: its class name).
    Names are the wire format: keep them stable. Usable as a class decorator."""
    name = name or cls.__name__
    if not (dataclasses.is_dataclass(cls) or issubclass(cls, enum.Enum)):
        raise TypeError(f"{cls.__qualname__}: only dataclasses and enums can be payload types")
    if _TYPES.get(name, cls) is not cls:
        raise ValueError(f"payload type name {name!r} is taken by {_TYPES[name].__qualname__}")
    _TYPES[name], _NAMES[cls] = cls, name
    return cls


def payload_types() -> dict[str, type]:
    """The registered payload types, by wire name."""
    return dict(_TYPES)


def _dtype(arr_dtype: np.dtype) -> np.dtype:
    if arr_dtype.kind not in _ARRAY_KINDS:
        raise PayloadError(f"numpy dtype {arr_dtype} is not allowed in a payload (bool, int, float only)")
    return arr_dtype.newbyteorder("<") if arr_dtype.itemsize > 1 else arr_dtype


class MsgpackCodec:
    """The default codec: versioned msgpack with extension types (module docstring)."""

    def encode(self, payload: Any) -> bytes:
        try:
            return bytes([WIRE_VERSION]) + self._pack(payload)
        except PayloadError:
            raise
        except (TypeError, ValueError, OverflowError) as e:
            raise PayloadError(f"cannot encode payload: {e}") from e

    def decode(self, data: bytes) -> Any:
        if not data:
            raise PayloadError("empty message")
        if data[0] != WIRE_VERSION:
            raise PayloadError(f"message wire version {data[0]}, this codec reads {WIRE_VERSION}")
        try:
            return self._unpack(data[1:])
        except PayloadError:
            raise
        except (TypeError, ValueError, KeyError, msgpack.ExtraData, msgpack.FormatError, msgpack.StackError) as e:
            raise PayloadError(f"cannot decode message: {e}") from e

    # ---------------------------------------------------------------- packing
    def _pack(self, obj: Any) -> bytes:
        return msgpack.packb(obj, default=self._default, strict_types=True, use_bin_type=True)

    def _default(self, obj: Any) -> msgpack.ExtType:
        if isinstance(obj, tuple) and type(obj) is tuple:
            return msgpack.ExtType(_TUPLE, self._pack(list(obj)))
        if isinstance(obj, np.ndarray):
            dt = _dtype(obj.dtype)
            buf = np.ascontiguousarray(obj, dtype=dt).tobytes()
            return msgpack.ExtType(_NDARRAY, self._pack([dt.str, list(obj.shape), buf]))
        if isinstance(obj, np.generic):
            dt = _dtype(obj.dtype)
            return msgpack.ExtType(_NPSCALAR, self._pack([dt.str, np.asarray(obj, dtype=dt).tobytes()]))
        name = _NAMES.get(type(obj))
        if name is not None and isinstance(obj, enum.Enum):
            return msgpack.ExtType(_ENUM, self._pack([name, obj.value]))
        if name is not None:
            fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
            return msgpack.ExtType(_DATACLASS, self._pack([name, fields]))
        if type(obj) is int:  # (msgpack hands on ints it cannot pack)
            raise PayloadError(f"int {obj} is out of the 64-bit range")
        if isinstance(obj, (bool, int, float, str, bytes, list, dict)):  # a subclass (strict_types)
            raise PayloadError(f"{type(obj).__qualname__} is a subclass of {type(obj).__mro__[1].__name__}: "
                               f"register it or send the base type")
        raise PayloadError(f"{type(obj).__qualname__} is not allowed in a payload; register it "
                           f"(register_payload_type) or send plain values")

    # -------------------------------------------------------------- unpacking
    def _unpack(self, data: bytes) -> Any:
        return msgpack.unpackb(data, ext_hook=self._ext, raw=False, strict_map_key=False, use_list=True)

    def _ext(self, code: int, data: bytes) -> Any:
        body = self._unpack(data)
        if code == _TUPLE:
            return tuple(body)
        if code == _NDARRAY:
            dt, shape, buf = body
            arr = np.frombuffer(buf, dtype=_dtype(np.dtype(dt))).reshape(shape)
            return arr.astype(arr.dtype.newbyteorder("="), copy=True)
        if code == _NPSCALAR:
            dt, buf = body
            return np.frombuffer(buf, dtype=_dtype(np.dtype(dt)))[0].astype(np.dtype(dt).newbyteorder("="))
        if code in (_ENUM, _DATACLASS):
            name, value = body
            cls = _TYPES.get(name)
            if cls is None:
                raise PayloadError(f"unknown payload type {name!r}")
            if code == _ENUM:
                if not issubclass(cls, enum.Enum):
                    raise PayloadError(f"payload type {name!r} is not an enum")
                return cls(value)
            if not dataclasses.is_dataclass(cls) or not isinstance(value, dict):
                raise PayloadError(f"payload type {name!r} is not a dataclass")
            names = {f.name for f in dataclasses.fields(cls)}
            unknown = set(value) - names
            if unknown:
                raise PayloadError(f"payload type {name!r} has no fields {sorted(unknown)}")
            return cls(**value)
        raise PayloadError(f"unknown extension type {code}")


class PickleCodec:
    """Any picklable Python object (Python-only, trusted peers: decoding can run code)."""

    def encode(self, payload: Any) -> bytes:
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decode(self, data: bytes) -> Any:
        return pickle.loads(data)
