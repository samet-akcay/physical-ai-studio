# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pickle-free request/response frames shared by host and isolated RLDX workers.

Wire format: ``MAGIC (4B) | header_len (uint32 BE) | UTF-8 JSON header | raw array buffers``.
Only fixed-size numeric and boolean NumPy dtypes may cross the boundary.

This module runs on both sides of the process boundary (Python 3.12+/NumPy 2 on the host
and Python 3.10/NumPy 1.26 in RLDX worker venvs) and uses only stdlib + NumPy.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

import numpy as np

MAGIC = b"PRW1"
_PREFIX = struct.Struct(">4sI")
_ARRAY_KEY = "__ndarray__"
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024 * 1024
_ALLOWED_DTYPES = frozenset(
    {"|b1", "|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f2", "<f4", "<f8"},
)


class ProtocolError(RuntimeError):
    """Raised when a wire frame is malformed or contains a disallowed value."""


def encode(message: dict[str, Any]) -> bytes:
    """Serialize *message* into a single binary wire frame.

    Args:
        message: JSON-compatible dictionary that may contain NumPy arrays.

    Returns:
        Encoded wire bytes.

    Raises:
        ProtocolError: If the payload contains disallowed types/dtypes or exceeds size limits.
    """
    arrays: list[np.ndarray] = []
    body = _pack(message, arrays)
    header = json.dumps(
        {"body": body, "sizes": [array.nbytes for array in arrays]},
        separators=(",", ":"),
        allow_nan=False,
    )
    encoded = header.encode("utf-8")
    if len(encoded) > _MAX_HEADER_BYTES:
        msg = "Frame header exceeds the protocol limit."
        raise ProtocolError(msg)
    return b"".join([_PREFIX.pack(MAGIC, len(encoded)), encoded, *(array.tobytes() for array in arrays)])


def write_frame(stream: BinaryIO, message: dict[str, Any]) -> None:
    """Write one frame to *stream* and flush."""
    stream.write(encode(message))
    stream.flush()


def read_frame(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one frame from *stream*, or return ``None`` on clean EOF.

    Returns:
        Decoded message dictionary, or ``None`` when the stream reaches EOF.

    Raises:
        ProtocolError: If the frame prefix, header, or buffers are invalid.
    """
    prefix = _read_prefix(stream)
    if prefix is None:
        return None
    magic, header_size = _PREFIX.unpack(prefix)
    if magic != MAGIC or header_size > _MAX_HEADER_BYTES:
        msg = "Invalid frame prefix."
        raise ProtocolError(msg)
    try:
        header = json.loads(_read_exact(stream, header_size).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = "Malformed JSON frame header."
        raise ProtocolError(msg) from exc
    if not isinstance(header, dict) or not isinstance(header.get("sizes"), list):
        msg = "Frame header must be an object with a 'sizes' list."
        raise ProtocolError(msg)
    sizes = header["sizes"]
    if not all(isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in sizes):
        msg = "Frame buffer sizes must be non-negative integers."
        raise ProtocolError(msg)
    if sum(sizes) > _MAX_PAYLOAD_BYTES:
        msg = "Frame payload exceeds the protocol limit."
        raise ProtocolError(msg)
    buffers = [_read_exact(stream, size) for size in sizes]
    body = _unpack(header.get("body"), buffers)
    if not isinstance(body, dict):
        msg = "Frame body must be an object."
        raise ProtocolError(msg)
    return body


def _pack(value: Any, arrays: list[np.ndarray]) -> Any:  # noqa: ANN401
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        if array.dtype.byteorder == ">":
            array = array.astype(array.dtype.newbyteorder("<"))
        dtype = array.dtype.str
        if dtype not in _ALLOWED_DTYPES:
            msg = f"Arrays of dtype {array.dtype} cannot cross the worker boundary."
            raise ProtocolError(msg)
        arrays.append(array)
        return {_ARRAY_KEY: len(arrays) - 1, "dtype": dtype, "shape": list(array.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        packed: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or key == _ARRAY_KEY:
                msg = f"Invalid message key {key!r}."
                raise ProtocolError(msg)
            packed[key] = _pack(item, arrays)
        return packed
    if isinstance(value, (list, tuple)):
        return [_pack(item, arrays) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    msg = f"Values of type {type(value).__name__} cannot cross the worker boundary."
    raise ProtocolError(msg)


def _unpack(value: Any, buffers: list[bytes]) -> Any:  # noqa: ANN401
    if isinstance(value, dict):
        if _ARRAY_KEY in value:
            return _array(value, buffers)
        return {key: _unpack(item, buffers) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, buffers) for item in value]
    return value


def _array(spec: dict[str, Any], buffers: list[bytes]) -> np.ndarray:
    index, dtype, shape = spec.get(_ARRAY_KEY), spec.get("dtype"), spec.get("shape")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(buffers):
        msg = "Array placeholder references a missing buffer."
        raise ProtocolError(msg)
    if dtype not in _ALLOWED_DTYPES:
        msg = f"Disallowed array dtype {dtype!r}."
        raise ProtocolError(msg)
    if not isinstance(shape, list) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        msg = "Array shape must be a list of non-negative integers."
        raise ProtocolError(msg)
    array = np.frombuffer(buffers[index], dtype=np.dtype(dtype))
    expected = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if array.size != expected:
        msg = f"Array buffer holds {array.size} items, but shape {shape} needs {expected}."
        raise ProtocolError(msg)
    return array.reshape(shape).copy()


def _read_prefix(stream: BinaryIO) -> bytes | None:
    first = stream.read(1)
    if not first:
        return None
    return first + _read_exact(stream, _PREFIX.size - 1)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            msg = "Peer closed the stream in the middle of a frame."
            raise ProtocolError(msg)
        chunks.extend(chunk)
    return bytes(chunks)


__all__ = ["MAGIC", "ProtocolError", "encode", "read_frame", "write_frame"]
