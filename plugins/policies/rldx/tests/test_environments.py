# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pinned RLDX worker environments, lockfile hygiene, and OpenVINO enablement."""

from __future__ import annotations

import tomllib
from importlib import resources

from physicalai.engine import GitProject, locked_version

from physicalai_rldx_policy_plugin.engine import RLDXEngine
from physicalai_rldx_policy_plugin.environments import (
    RLDX_UPSTREAM_REPO,
    RLDX_UPSTREAM_REV,
    export_worker_env,
    native_worker_env,
)


def test_environments_are_distinct_and_pinned() -> None:
    envs = RLDXEngine.environments()
    names = [env.name for env in envs]
    assert names == ["default", "export"]

    native = native_worker_env()
    assert isinstance(native.project, GitProject)
    assert native.project.repository == RLDX_UPSTREAM_REPO
    assert native.project.revision == RLDX_UPSTREAM_REV
    assert native.python == "3.10"
    assert native.accelerators == ("cuda",)

    export = export_worker_env()
    assert export.python == "3.10"
    assert export.accelerators == ("cpu",)
    assert export.key() != native.key()


def test_export_worker_lock_excludes_flash_attn_and_physicalai() -> None:
    project = resources.files("physicalai_rldx_policy_plugin") / "envs" / "export"
    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    lock_packages = {pkg["name"]: pkg for pkg in lock["package"]}

    assert pyproject["project"]["requires-python"] == "==3.10.*"
    assert "rldx" in lock_packages
    assert "openvino" in lock_packages
    assert "nncf" in lock_packages
    assert "physicalai" not in lock_packages
    assert "physicalai-train" not in lock_packages

    # flash-attn must never be installed in the CPU export environment
    rldx_deps = lock_packages["rldx"].get("dependencies", [])
    for dep in rldx_deps:
        if dep["name"] == "flash-attn":
            assert dep.get("marker") == "sys_platform == 'never'"

    assert str(locked_version(export_worker_env())) == "1.1.0"
