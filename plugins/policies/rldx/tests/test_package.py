# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for RLDX Runtime package writing, validation, and security checks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from physicalai_rldx_policy_plugin.package import (
    ARTIFACT_NAME,
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    IoSpec,
    load_descriptor,
    validate_checkpoint_dir,
    write_native_package,
    write_openvino_package,
)


def _make_fake_checkpoint(root: Path) -> Path:
    ckpt = root / "rldx_ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps({"backbone_model_type": "vtc_qwen3_vl"}), encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"fake-weights")
    (ckpt / "untrusted.py").write_text("raise RuntimeError('must not be copied')", encoding="utf-8")
    proc = ckpt / "processor"
    proc.mkdir()
    (proc / "processor_config.json").write_text(
        json.dumps(
            {
                "modality_configs": {
                    "general_embodiment": {
                        "video": {"delta_indices": [0], "modality_keys": ["video.front"]},
                        "state": {"delta_indices": [0], "modality_keys": ["state.arm", "state.gripper"]},
                        "action": {"delta_indices": [0, 1, 2, 3], "modality_keys": ["action.arm", "action.gripper"]},
                        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.task_description"]},
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    (proc / "statistics.json").write_text(
        json.dumps(
            {
                "general_embodiment": {
                    "state": {
                        "arm": {"min": [-1.0] * 6, "max": [1.0] * 6},
                        "gripper": {"min": [0.0], "max": [1.0]},
                    },
                    "action": {
                        "arm": {"min": [-1.0] * 6, "max": [1.0] * 6},
                        "gripper": {"min": [0.0], "max": [1.0]},
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    (proc / "embodiment_id.json").write_text(json.dumps({"general_embodiment": 0}), encoding="utf-8")
    return ckpt


def test_iospec_from_modality_and_roundtrip(tmp_path: Path) -> None:
    modality_path = tmp_path / "modality.json"
    modality_path.write_text(
        json.dumps(
            {
                "video": {"front": {"original_key": "observation.images.front"}},
                "state": {"arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
                "action": {"arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
                "annotation": {"human.task_description": {}},
            },
        ),
        encoding="utf-8",
    )
    io = IoSpec.from_modality(modality_path)
    assert io.cameras == {"front": "front"}
    assert io.state_dim == 7
    assert io.action_dim == 7
    assert io.language_key == "annotation.human.task_description"
    assert IoSpec.from_dict(io.to_dict()) == io


def test_iospec_from_checkpoint_metadata(tmp_path: Path) -> None:
    ckpt = _make_fake_checkpoint(tmp_path)
    io = IoSpec.from_checkpoint_metadata(ckpt, "GENERAL_EMBODIMENT")
    assert io.cameras == {"video.front": "front"}
    assert io.state == {"state.arm": (0, 6), "state.gripper": (6, 7)}
    assert io.action == {"action.arm": (0, 6), "action.gripper": (6, 7)}


def test_iospec_from_v2_checkpoint_metadata(tmp_path: Path) -> None:
    ckpt = _make_fake_checkpoint(tmp_path)
    v1_cfg = json.loads((ckpt / "processor" / "processor_config.json").read_text(encoding="utf-8"))
    v2_cfg = {"processor_class": "RLDXProcessor", "processor_kwargs": {"format_version": 2, **v1_cfg}}
    (ckpt / "processor" / "processor_config.json").write_text(json.dumps(v2_cfg), encoding="utf-8")

    io = IoSpec.from_checkpoint_metadata(ckpt, "GENERAL_EMBODIMENT")
    assert io.cameras == {"video.front": "front"}
    assert io.state == {"state.arm": (0, 6), "state.gripper": (6, 7)}
    assert io.action == {"action.arm": (0, 6), "action.gripper": (6, 7)}


def test_write_native_package_copies_allowlist_only(tmp_path: Path) -> None:
    ckpt = _make_fake_checkpoint(tmp_path)
    io = IoSpec.from_checkpoint_metadata(ckpt, "GENERAL_EMBODIMENT")
    pkg = write_native_package(
        ckpt,
        tmp_path / "out_native",
        io=io,
        embodiment_tag="GENERAL_EMBODIMENT",
        run_info={},
        environment={"framework": "rldx", "name": "default"},
        n_action_steps=8,
    )
    artifact = pkg / ARTIFACT_NAME
    assert (pkg / "manifest.json").is_file()
    manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["artifacts"] == {"rldx": ARTIFACT_NAME}
    assert (artifact / "model" / "config.json").is_file()
    assert (artifact / "model" / "model.safetensors").is_file()
    assert not (artifact / "model" / "untrusted.py").exists()

    descriptor = load_descriptor(artifact)
    assert descriptor["format"] == FORMAT_NATIVE
    assert descriptor["n_action_steps"] == 8


def test_symlink_in_checkpoint_rejected(tmp_path: Path) -> None:
    ckpt = _make_fake_checkpoint(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (ckpt / "link.json").symlink_to(outside)

    with pytest.raises(ValueError, match="disallowed symbolic link"):
        validate_checkpoint_dir(ckpt)


def test_load_descriptor_rejects_path_escape_and_symlink(tmp_path: Path) -> None:
    ov_stage = tmp_path / "ov_stage"
    ov_stage.mkdir()
    for name in (
        "export_metadata.json",
        "backbone.xml",
        "backbone.bin",
        "state_encoder.xml",
        "state_encoder.bin",
        "action_step.xml",
        "action_step.bin",
    ):
        (ov_stage / name).write_text("{}", encoding="utf-8")

    io = IoSpec(cameras={"front": "front"}, state={"arm": (0, 4)}, action={"arm": (0, 4)})
    pkg = write_openvino_package(
        ov_stage,
        tmp_path / "out_ov",
        io=io,
        embodiment_tag="GENERAL_EMBODIMENT",
        run_info={},
        environment={"framework": "rldx", "name": "export"},
        export_metadata={"quantize": "int8"},
    )
    artifact = pkg / ARTIFACT_NAME
    desc = load_descriptor(artifact)
    assert desc["format"] == FORMAT_OPENVINO

    # Mutate descriptor to attempt directory traversal
    desc["model_dir"] = "../outside"
    (artifact / "package.json").write_text(json.dumps(desc), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid RLDX package model_dir"):
        load_descriptor(artifact)
