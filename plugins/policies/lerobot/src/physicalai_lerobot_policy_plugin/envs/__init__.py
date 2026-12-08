# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker environment declarations for the LeRobot plugin.

Uses only ``physicalai.isolate`` so Runtime-only installations (without
``physicalai-train``) can prepare and launch the Tier 2 export/ExecuTorch
environment alongside Studio training and export jobs.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.

from physicalai.isolate import BundledProject, Environment, SyncProfile

PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"
PLUGIN_ROOT = resources.files("physicalai_lerobot_policy_plugin")
ENVS_ROOT = resources.files(__package__)
LEROBOT_EXPORT_UPSTREAM_REV = "4e618de14b4a22e87a18d93f8ffe79bfa6efd6bc"
LEROBOT_EXPORT_UPSTREAM_REF = f"https://github.com/shoumikhin/lerobot@{LEROBOT_EXPORT_UPSTREAM_REV}"

WORKER_FILE = PLUGIN_ROOT / "worker.py"
OPENVINO_ENABLEMENT_DIR = PLUGIN_ROOT / "enablements" / "openvino"

_TRAINING_ACCELERATOR_EXTRAS = {"cpu": "cpu", "cuda": "cu132", "xpu": "xpu"}

DEFAULT_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "default"),
    profiles={accelerator: SyncProfile(extras=(extra,)) for accelerator, extra in _TRAINING_ACCELERATOR_EXTRAS.items()},
    name="default",
    owner="lerobot",
    package="lerobot",
    distribution=PLUGIN_DISTRIBUTION,
)

EXPORT_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "export"),
    profiles={"cpu": SyncProfile(extras=("cpu",))},
    name="export",
    owner="lerobot",
    package="lerobot",
    distribution=PLUGIN_DISTRIBUTION,
)

__all__ = [
    "DEFAULT_ENV",
    "ENVS_ROOT",
    "EXPORT_ENV",
    "LEROBOT_EXPORT_UPSTREAM_REF",
    "LEROBOT_EXPORT_UPSTREAM_REV",
    "OPENVINO_ENABLEMENT_DIR",
    "PLUGIN_DISTRIBUTION",
    "PLUGIN_ROOT",
    "WORKER_FILE",
]
