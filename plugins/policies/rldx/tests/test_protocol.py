# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pickle-free RLDX binary worker protocol."""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest

from physicalai_rldx_policy_plugin._worker import protocol


def test_roundtrip_nested_message_with_arrays() -> None:
    payload = {
        "op": "predict",
        "seed": 42,
        "flag": True,
        "observation": {
            "video": {"cam_front": np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(1, 2, 4, 4, 3)},
            "state": {"arm": np.linspace(-1.0, 1.0, 7, dtype=np.float32).reshape(1, 1, 7)},
            "mask": np.array([True, False, True], dtype=np.bool_),
            "language": {"task": [["pick up cube"]]},
        },
    }
    buf = io.BytesIO()
    protocol.write_frame(buf, payload)
    buf.seek(0)

    decoded = protocol.read_frame(buf)
    assert decoded is not None
    assert decoded["op"] == "predict"
    assert decoded["seed"] == 42
    assert decoded["flag"] is True
    np.testing.assert_array_equal(
        decoded["observation"]["video"]["cam_front"],
        payload["observation"]["video"]["cam_front"],
    )
    np.testing.assert_array_equal(decoded["observation"]["state"]["arm"], payload["observation"]["state"]["arm"])
    np.testing.assert_array_equal(decoded["observation"]["mask"], payload["observation"]["mask"])
    assert protocol.read_frame(buf) is None


def test_big_endian_array_is_normalized() -> None:
    arr = np.array([1.5, -2.25], dtype=">f4")
    buf = io.BytesIO(protocol.encode({"arr": arr}))
    decoded = protocol.read_frame(buf)
    assert decoded is not None
    assert decoded["arr"].dtype == np.dtype("<f4")
    np.testing.assert_allclose(decoded["arr"], arr)


def test_disallowed_object_dtype_rejected() -> None:
    with pytest.raises(protocol.ProtocolError, match="cannot cross the worker boundary"):
        protocol.encode({"bad": np.array(["a", "b"], dtype=object)})


def test_disallowed_python_type_rejected() -> None:
    with pytest.raises(protocol.ProtocolError, match="cannot cross the worker boundary"):
        protocol.encode({"bad": {1, 2, 3}})


def test_corrupt_magic_rejected() -> None:
    bad = struct.pack(">4sI", b"XXXX", 2) + b"{}"
    with pytest.raises(protocol.ProtocolError, match="Invalid frame prefix"):
        protocol.read_frame(io.BytesIO(bad))


def test_truncated_stream_rejected() -> None:
    raw = protocol.encode({"x": np.zeros((4, 4), dtype=np.float32)})
    with pytest.raises(protocol.ProtocolError, match="middle of a frame"):
        protocol.read_frame(io.BytesIO(raw[:-5]))
