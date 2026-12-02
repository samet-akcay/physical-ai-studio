# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from physicalai.engine import copy_files, staged_package


def _checkpoint(root: Path) -> Path:
    (root / "processor").mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "processor" / "stats.json").write_text("{}", encoding="utf-8")
    (root / "optimizer.pt").write_bytes(b"state")
    return root


def test_staged_package_appears_only_when_complete(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "checkpoint")
    output = tmp_path / "exports" / "package"

    with staged_package(output, sources=(checkpoint,)) as package:
        copied = copy_files(checkpoint, package / "model", ("*.json", "*.safetensors"))
        assert not output.exists()

    assert copied == ["config.json", "model.safetensors", "processor/stats.json"]
    assert sorted(path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()) == [
        "model/config.json",
        "model/model.safetensors",
        "model/processor/stats.json",
    ]
    assert [path.name for path in output.parent.iterdir()] == ["package"]


def test_staged_package_leaves_nothing_after_a_failure(tmp_path: Path) -> None:
    output = tmp_path / "package"

    with pytest.raises(RuntimeError, match="boom"), staged_package(output) as package:
        (package / "manifest.json").write_text("{}", encoding="utf-8")
        raise RuntimeError("boom")

    assert list(tmp_path.iterdir()) == []


def test_staged_package_rejects_existing_and_nested_outputs(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "checkpoint")

    with pytest.raises(FileExistsError), staged_package(checkpoint):
        pass
    with pytest.raises(ValueError, match="contain one another"), staged_package(checkpoint / "export", sources=(checkpoint,)):
        pass


def test_copy_files_rejects_symbolic_links(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "checkpoint")
    (checkpoint / "linked.json").symlink_to(checkpoint / "config.json")

    with pytest.raises(ValueError, match="symbolic link"):
        copy_files(checkpoint, tmp_path / "out")
    assert copy_files(checkpoint, tmp_path / "out", ("*.safetensors",)) == ["model.safetensors"]
