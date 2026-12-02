# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The LeRobot worker re-checks the policy allowlist on the config LeRobot resolved.

The host cannot read every input, such as a config file's ``policy.path``; the worker checks what
LeRobot will train after ``validate()``. Training through the real worker is covered by
``tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("physicalai_lerobot_policy_plugin", reason="needs the lerobot extra: uv sync --extra lerobot")


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> object:
    # Workers import the protocol module by its top-level name; on the host it lives in physicalai.engine.
    monkeypatch.setitem(sys.modules, "physicalai_worker", importlib.import_module("physicalai.engine.physicalai_worker"))
    from physicalai_lerobot_policy_plugin import _worker  # noqa: PLC0415

    return _worker


def _config(policy: str, reward_model: str | None = None) -> SimpleNamespace:
    reward = SimpleNamespace(type=reward_model) if reward_model else None
    return SimpleNamespace(policy=SimpleNamespace(type=policy), reward_model=reward)


def test_worker_allowlist_matches_the_plugin(worker: object) -> None:
    from physicalai_lerobot_policy_plugin import policy_support  # noqa: PLC0415

    assert worker._SUPPORTED_POLICY_TYPES == policy_support.SUPPORTED_POLICY_TYPES  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (_config("act"), None),
        (_config("groot"), "LeRobot policy 'groot' is not supported"),
        (_config("act", "reward_classifier"), "LeRobot reward model 'reward_classifier' is not supported"),
    ],
    ids=["supported", "policy", "reward-model"],
)
def test_worker_rejects_an_unsupported_resolved_model(worker: object, config: SimpleNamespace, error: str | None) -> None:
    check = worker._require_supported_training  # type: ignore[attr-defined]
    if error is None:
        check(config)
    else:
        with pytest.raises(ValueError, match=error):
            check(config)
