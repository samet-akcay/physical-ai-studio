# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The LeRobot worker validates the resolved policy identifier and rejects reward models.

The host cannot read every input, such as a config file's ``policy.path``; the worker checks what
LeRobot will train after ``validate()``. Training through the real worker is covered by
``tests/regression/test_plugin.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("physicalai_lerobot_policy_plugin", reason="needs the lerobot extra: uv sync --extra lerobot")

from physicalai_lerobot_policy_plugin import worker


def _config(policy: str, reward_model: str | None = None) -> SimpleNamespace:
    reward = SimpleNamespace(type=reward_model) if reward_model else None
    return SimpleNamespace(policy=SimpleNamespace(type=policy), reward_model=reward)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (_config("act"), None),
        (_config("groot"), None),
        (_config("xvla"), None),
        (_config("../escape"), "LeRobot policy type must match"),
        (_config(""), "LeRobot policy type must match"),
        (_config("act", "reward_classifier"), "LeRobot reward model 'reward_classifier' is not supported"),
    ],
    ids=["act", "groot", "xvla", "path-traversal", "empty", "reward-model"],
)
def test_worker_validates_resolved_model_and_rejects_reward_models(
    config: SimpleNamespace,
    error: str | None,
) -> None:
    if error is None:
        worker._require_supported_training(config)
    else:
        with pytest.raises(ValueError, match=error):
            worker._require_supported_training(config)
