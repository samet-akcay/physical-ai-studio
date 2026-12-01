# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pinned RLWRLD/RLDX-1 sources and isolated worker environments.

Runtime-only helpers in this module depend only on ``physicalai.isolate`` so
that Runtime-only installs (without ``physicalai-train``) can prepare the
pinned Tier 2 native worker environment. Engine-side :class:`WorkerEnv` and
:class:`Enablement` declarations are built lazily when ``physicalai.engine`` is
imported.
"""

from __future__ import annotations

import os
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING

from physicalai import isolate

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

    from physicalai.engine import Enablement, WorkerEnv

FRAMEWORK = "rldx"
POLICY = "rldx"
DISTRIBUTION = "physicalai-rldx-policy-plugin"
PACKAGE_NAME = "rldx"
FORMAT_NATIVE = "native"
FORMAT_OPENVINO = "openvino"

PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
RLDX_UPSTREAM_REPO = "https://github.com/RLWRLD/RLDX-1.git"
# Release v1.1.0 (loads both RLDX-1 and RLDX-1.1 checkpoints).
RLDX_UPSTREAM_REV = "021f77618318b96eab3a7de2665a2e7813a1dfca"
RLDX_UPSTREAM_REF = f"https://github.com/RLWRLD/RLDX-1@{RLDX_UPSTREAM_REV}"

PLUGIN_ROOT = resources.files(__package__)


def train_worker_resource() -> Traversable:
    """Return the training worker entrypoint resource."""
    return PLUGIN_ROOT / "_worker" / "train.py"


def export_worker_resource() -> Traversable:
    """Return the OpenVINO export worker entrypoint resource."""
    return PLUGIN_ROOT / "_worker" / "export.py"


def infer_worker_resource() -> Traversable:
    """Return the Tier 2 native inference worker entrypoint resource."""
    return PLUGIN_ROOT / "_worker" / "infer.py"


def export_project_resource() -> Traversable:
    """Return the bundled CPU-only Python 3.10 export worker project resource."""
    return PLUGIN_ROOT / "envs" / "export"


def openvino_enablement_resource() -> Traversable:
    """Return the bundled OpenVINO exporter module directory."""
    return PLUGIN_ROOT / "_enablements" / "openvino"


def upstream_git_project() -> isolate.GitProject:
    """Return the pinned upstream RLWRLD/RLDX-1 Git source."""
    return isolate.GitProject(repository=RLDX_UPSTREAM_REPO, revision=RLDX_UPSTREAM_REV)


def native_isolate_environment() -> isolate.Environment:
    """Build the Runtime-owned ``isolate.Environment`` for Tier 2 native inference.

    Works in Runtime-only installations without ``physicalai-train``.

    Returns:
        Pinned isolate environment targeting upstream ``RLWRLD/RLDX-1`` on Python 3.10.
    """
    return isolate.Environment(
        source=upstream_git_project(),
        profile=isolate.SyncProfile(python="3.10", extras=()),
    )


def export_isolate_environment() -> isolate.Environment:
    """Build the Runtime-owned ``isolate.Environment`` for the CPU OpenVINO export worker.

    Returns:
        Bundled isolate environment for Python 3.10 CPU OpenVINO export.
    """
    return isolate.Environment(
        source=isolate.BundledProject(export_project_resource()),
        profile=isolate.SyncProfile(python="3.10", extras=("cpu",)),
    )


def native_worker_env() -> WorkerEnv:
    """Declare the upstream RLWRLD/RLDX-1 training & native inference ``WorkerEnv``.

    Returns:
        Worker environment for native CUDA training and inference.
    """
    from physicalai.engine import WorkerEnv  # noqa: PLC0415

    return WorkerEnv(
        framework=FRAMEWORK,
        project=upstream_git_project(),
        worker=train_worker_resource(),
        distribution=DISTRIBUTION,
        package=PACKAGE_NAME,
        accelerators=("cuda",),
        name="default",
        python="3.10",
        extras={"cuda": ()},
    )


def export_worker_env() -> WorkerEnv:
    """Declare the CPU-only Python 3.10 OpenVINO export ``WorkerEnv``.

    Returns:
        Worker environment for isolated CPU OpenVINO compilation.
    """
    from physicalai.engine import WorkerEnv  # noqa: PLC0415

    return WorkerEnv(
        framework=FRAMEWORK,
        project=isolate.BundledProject(export_project_resource()),
        worker=export_worker_resource(),
        distribution=DISTRIBUTION,
        package=PACKAGE_NAME,
        accelerators=("cpu",),
        name="export",
        python="3.10",
        extras={"cpu": ("cpu",)},
    )


def openvino_enablement() -> Enablement:
    """Declare the OpenVINO export enablement for RLDX.

    Returns:
        Enablement adding ``openvino`` export support for ``rldx``.
    """
    from physicalai.engine import Enablement  # noqa: PLC0415

    return Enablement(
        name="openvino",
        provides={POLICY: {"export": (FORMAT_OPENVINO,)}},
        upstream=RLDX_UPSTREAM_REF,
        env=export_worker_env(),
    )


def resolve(
    env: WorkerEnv,
    *,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
) -> tuple[Path, Path | None, bool]:
    """Return ``(python, project_dir, managed)`` for *env*.

    Args:
        env: Worker environment to prepare when *interpreter* is omitted.
        accelerator: Accelerator profile passed to ``prepare_environment``.
        interpreter: Optional user-managed Python executable bypassing provisioning.
        project: Optional upstream RLDX checkout used with *interpreter*.

    Returns:
        Interpreter path, optional checkout path, and whether the environment is managed.
    """
    if interpreter is None:
        from physicalai.engine import prepare_environment  # noqa: PLC0415

        prepared = prepare_environment(env, accelerator)
        return prepared.python, prepared.project, True
    checkout_raw = project if project is not None else os.environ.get(PROJECT_ENV)
    checkout = Path(checkout_raw).expanduser() if checkout_raw else None
    return Path(interpreter).expanduser(), checkout, False


def provenance(env: WorkerEnv) -> dict[str, object]:
    """Return provenance metadata for a package or run record."""
    return {
        "framework": env.framework,
        "name": env.name,
        "key": env.key(),
        "source": env.source.provenance(),
    }


__all__ = [
    "DISTRIBUTION",
    "FORMAT_NATIVE",
    "FORMAT_OPENVINO",
    "FRAMEWORK",
    "PACKAGE_NAME",
    "PLUGIN_ROOT",
    "POLICY",
    "PROJECT_ENV",
    "RLDX_UPSTREAM_REF",
    "RLDX_UPSTREAM_REPO",
    "RLDX_UPSTREAM_REV",
    "export_isolate_environment",
    "export_project_resource",
    "export_worker_env",
    "export_worker_resource",
    "infer_worker_resource",
    "native_isolate_environment",
    "native_worker_env",
    "openvino_enablement",
    "openvino_enablement_resource",
    "provenance",
    "resolve",
    "train_worker_resource",
    "upstream_git_project",
]
