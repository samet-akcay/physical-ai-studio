# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run LeRobot's native CLI inside the isolated worker environment.

``physicalai_worker`` handles the host protocol. Started by ``LeRobotEngine.cli()`` instead, the
same script runs ``lerobot-train`` with inherited streams, with the same checks.
"""

from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import physicalai_worker

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from lerobot.configs.train import TrainPipelineConfig

_NON_METRIC_FIELDS = frozenset({"steps", "samples", "episodes", "epochs"})
# Mirrors policy_support.SUPPORTED_POLICY_TYPES; kept inline because workers run without the plugin installed.
_SUPPORTED_POLICY_TYPES = frozenset({"act", "diffusion", "pi05", "smolvla"})
# LeRobot trains `reward_model` instead of `policy` when one is set. None is supported yet:
# reward_classifier, robometer and topreward load remote code without a pinned revision.
_SUPPORTED_REWARD_MODEL_TYPES: frozenset[str] = frozenset()


def _require_supported_training(config: TrainPipelineConfig) -> None:
    """Check the model LeRobot will train, after ``validate()`` resolved its CLI and config file.

    Raises:
        ValueError: If the resolved reward model or policy is not supported.
    """
    reward_model = getattr(config, "reward_model", None)
    if reward_model is not None:
        reward_type = getattr(reward_model, "type", None)
        if not isinstance(reward_type, str) or reward_type not in _SUPPORTED_REWARD_MODEL_TYPES:
            supported = ", ".join(sorted(_SUPPORTED_REWARD_MODEL_TYPES)) or "none"
            msg = f"LeRobot reward model {reward_type!r} is not supported; supported reward models: {supported}."
            raise ValueError(msg)
        return
    policy_type = getattr(getattr(config, "policy", None), "type", None)
    if not isinstance(policy_type, str) or policy_type not in _SUPPORTED_POLICY_TYPES:
        supported = ", ".join(sorted(_SUPPORTED_POLICY_TYPES))
        msg = f"LeRobot policy {policy_type!r} is not supported; supported policies: {supported}."
        raise ValueError(msg)


@contextmanager
def _capture_config(total_steps: list[int | None]) -> Iterator[list[TrainPipelineConfig]]:
    from lerobot.configs.train import TrainPipelineConfig  # ruff: ignore[import-outside-top-level]

    original_validate = TrainPipelineConfig.validate
    configs: list[TrainPipelineConfig] = []

    def capture(config: TrainPipelineConfig) -> None:
        original_validate(config)
        _require_supported_training(config)
        configs.append(config)
        steps = getattr(config, "steps", None)
        total_steps[0] = steps if isinstance(steps, int) and not isinstance(steps, bool) else None

    TrainPipelineConfig.validate = capture
    try:
        yield configs
    finally:
        TrainPipelineConfig.validate = original_validate


class _NativeTrainModule(Protocol):
    update_policy: Callable[..., object]


@contextmanager
def _report_steps(train_module: _NativeTrainModule, total_steps: list[int | None]) -> Iterator[None]:
    original_update = train_module.update_policy

    def report_update(*args: object, **kwargs: object) -> object:
        tracker = args[0] if args else kwargs.get("tracker")
        current_step = getattr(tracker, "steps", None)
        if physicalai_worker.cancelled.is_set():
            raise physicalai_worker.CancelledError(current_step if isinstance(current_step, int) else None)

        result = original_update(*args, **kwargs)
        if not isinstance(result, tuple) or not result:
            msg = "LeRobot update_policy must return a non-empty tuple."
            raise TypeError(msg)
        updated_tracker = result[0]
        updated_step = getattr(updated_tracker, "steps", None)
        if not isinstance(updated_step, int):
            msg = "LeRobot update_policy returned a tracker without an integer 'steps' counter."
            raise TypeError(msg)
        step = updated_step + 1
        physicalai_worker.progress(step, total_steps[0], _read_metrics(updated_tracker))
        if physicalai_worker.cancelled.is_set():
            raise physicalai_worker.CancelledError(step)
        return result

    train_module.update_policy = report_update
    try:
        yield
    finally:
        train_module.update_policy = original_update


def _read_metrics(tracker: object) -> dict[str, float]:
    to_dict = getattr(tracker, "to_dict", None)
    if not callable(to_dict):
        msg = "LeRobot update tracker does not expose to_dict()."
        raise TypeError(msg)
    values = to_dict(use_avg=False)
    if not isinstance(values, dict):
        msg = "LeRobot tracker to_dict() must return a dictionary."
        raise TypeError(msg)
    # Drop non-finite values (for example a skipped AMP step): the protocol is strict JSON, and
    # one bad metric must not stop training.
    return {
        name: float(value)
        for name, value in values.items()
        if isinstance(name, str)
        and name not in _NON_METRIC_FIELDS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    }


def _train_native() -> dict[str, str | None]:
    from lerobot.scripts import lerobot_train  # ruff: ignore[import-outside-top-level]

    total_steps: list[int | None] = [None]
    with _capture_config(total_steps) as configs:
        if physicalai_worker.hosted():
            with _report_steps(lerobot_train, total_steps):
                lerobot_train.main()
        else:
            # A command-line run: LeRobot's help, exits and errors propagate unchanged.
            lerobot_train.main()
    config = configs[-1] if configs else None
    output_dir = getattr(config, "output_dir", None)
    checkpoint = None
    if output_dir is not None:
        candidate = Path(output_dir) / "checkpoints" / "last" / "pretrained_model"
        if candidate.is_dir():
            checkpoint = str(candidate)
    return {"output_dir": str(output_dir) if output_dir is not None else None, "checkpoint": checkpoint}


def main() -> int:
    """Execute LeRobot's native train command.

    Returns:
        LeRobot's exit code, or the worker cancellation status.
    """
    sys.argv = ["lerobot-train", *sys.argv[1:]]
    return physicalai_worker.serve(_train_native)


if __name__ == "__main__":
    raise SystemExit(main())
