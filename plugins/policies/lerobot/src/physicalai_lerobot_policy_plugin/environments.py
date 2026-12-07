# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker environment declarations for the LeRobot plugin.

Uses only ``physicalai.isolate`` so Runtime-only installations (without
``physicalai-train``) can still prepare and launch the Tier 2 export/ExecuTorch
environment alongside Studio training and export jobs.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.
from typing import TYPE_CHECKING

from physicalai.isolate import BundledProject, Environment, SyncProfile

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"
PLUGIN_ROOT = resources.files(__package__)
LEROBOT_EXPORT_UPSTREAM_REV = "4e618de14b4a22e87a18d93f8ffe79bfa6efd6bc"
LEROBOT_EXPORT_UPSTREAM_REF = f"https://github.com/shoumikhin/lerobot@{LEROBOT_EXPORT_UPSTREAM_REV}"

_TRAINING_ACCELERATOR_EXTRAS = {"cpu": "cpu", "cuda": "cu132", "xpu": "xpu"}


def default_project_resource() -> Traversable:
    """Return the bundled stock LeRobot training project resource."""
    return PLUGIN_ROOT / "envs" / "default"


def export_project_resource() -> Traversable:
    """Return the bundled unified LeRobot export project resource."""
    return PLUGIN_ROOT / "envs" / "export"


def openvino_enablement_resource() -> Traversable:
    """Return the bundled temporary OpenVINO backend/runtime enablement directory."""
    return PLUGIN_ROOT / "_enablements" / "openvino"


def worker_resource() -> Traversable:
    """Return the unified LeRobot worker module resource (train, export, and Tier 2 inference)."""
    return PLUGIN_ROOT / "worker.py"


DEFAULT_ENV = Environment(
    source=BundledProject(default_project_resource()),
    profiles={accelerator: SyncProfile(extras=(extra,)) for accelerator, extra in _TRAINING_ACCELERATOR_EXTRAS.items()},
    name="default",
    owner="lerobot",
    package="lerobot",
    distribution=PLUGIN_DISTRIBUTION,
)

EXPORT_ENV = Environment(
    source=BundledProject(export_project_resource()),
    profiles={"cpu": SyncProfile(extras=("cpu",))},
    name="export",
    owner="lerobot",
    package="lerobot",
    distribution=PLUGIN_DISTRIBUTION,
)

__all__ = [
    "DEFAULT_ENV",
    "EXPORT_ENV",
    "LEROBOT_EXPORT_UPSTREAM_REF",
    "LEROBOT_EXPORT_UPSTREAM_REV",
    "PLUGIN_DISTRIBUTION",
    "PLUGIN_ROOT",
    "default_project_resource",
    "export_project_resource",
    "openvino_enablement_resource",
    "worker_resource",
]
