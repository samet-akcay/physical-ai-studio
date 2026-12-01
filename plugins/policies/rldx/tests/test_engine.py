# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for RLDXEngine discovery, capabilities, config validation, and export dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from physicalai.engine import Engine, Run, TrainingEngine

from physicalai_rldx_policy_plugin.config import RLDXExportOptions, RLDXTrainConfig
from physicalai_rldx_policy_plugin.engine import RLDXEngine


def test_engine_contract_and_capabilities() -> None:
    assert issubclass(RLDXEngine, TrainingEngine)
    assert RLDXEngine.framework == "rldx"
    assert RLDXEngine.policies() == ["rldx"]

    caps = RLDXEngine.capabilities("rldx")
    assert caps.training_accelerators == ("cuda",)
    assert caps.export_formats == ("native", "openvino")
    assert caps.enablements == ("openvino",)

    schema = RLDXEngine.config_schema("rldx")
    assert "dataset_paths" in schema["properties"]
    assert "embodiment_tag" in schema["properties"]


def test_engine_discovery_via_entrypoint() -> None:
    assert "rldx" in Engine.names()
    assert Engine.get("rldx") is RLDXEngine
    instance = Engine.create("rldx")
    assert isinstance(instance, RLDXEngine)


def test_train_config_to_argv_with_optional_modules() -> None:
    cfg = RLDXTrainConfig(
        dataset_paths=("/data/ds1",),
        output_dir="/tmp/out",
        embodiment_tag="GENERAL_EMBODIMENT",
        modality_config_path="/cfg/mod.py",
        video_length=4,
        use_memory=True,
        memory_length=4,
        use_motion=True,
        motion_insert_layer=9,
        physics_keys=("tactile", "torque"),
        physics_dims=(30, 7),
        action_model_lora_rank=16,
        backbone_lora_rank=8,
        rtc_training_max_delay=4,
    )
    argv = cfg.to_argv()
    assert "data:paths" in argv
    assert "memory:on" in argv
    assert "motion:on" in argv
    assert "physics:on" in argv
    assert "action-model-lora:on" in argv
    assert "backbone-lora:on" in argv
    assert "--rtc-training-max-delay" in argv


def test_export_options_validation_and_tolerances() -> None:
    assert RLDXExportOptions().effective_tolerance() == 0.075
    assert RLDXExportOptions(quantize="fp16").effective_tolerance() == 0.15
    assert RLDXExportOptions(quantize="int8").effective_tolerance() == 0.25
    assert RLDXExportOptions(quantize="int4").effective_tolerance() == 0.50
    assert RLDXExportOptions(quantize="int8", tolerance=0.1).effective_tolerance() == 0.1

    with pytest.raises(ValueError, match="Unsupported OpenVINO quantize mode"):
        RLDXExportOptions(quantize="int2")  # type: ignore[arg-type]


def test_export_rejects_unknown_backend_and_conflicting_options(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="supports export backends"):
        RLDXEngine.export(tmp_path, tmp_path / "out", backend="onnx")

    with pytest.raises(ValueError, match="not both"):
        RLDXEngine.export(
            tmp_path,
            tmp_path / "out",
            backend="openvino",
            options=RLDXExportOptions(),
            quantize="int8",
        )


def test_export_openvino_invokes_isolated_export_worker(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"backbone_model_type": "vtc_qwen3_vl"}), encoding="utf-8")
    (ckpt / "processor_config.json").write_text(
        json.dumps(
            {
                "modality_configs": {
                    "general_embodiment": {
                        "video": {"delta_indices": [0], "modality_keys": ["video.front"]},
                        "state": {"delta_indices": [0], "modality_keys": ["state.arm"]},
                        "action": {"delta_indices": [0, 1], "modality_keys": ["action.arm"]},
                        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.task_description"]},
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    (ckpt / "statistics.json").write_text(
        json.dumps(
            {
                "general_embodiment": {
                    "state": {"arm": {"min": [-1.0, -1.0], "max": [1.0, 1.0]}},
                    "action": {"arm": {"min": [-1.0, -1.0], "max": [1.0, 1.0]}},
                },
            },
        ),
        encoding="utf-8",
    )
    (ckpt / "embodiment_id.json").write_text(json.dumps({"general_embodiment": 0}), encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_run_worker(env: object, args: list[str], **kwargs: object) -> Run:
        captured["env_name"] = getattr(env, "name", None)
        captured["kwargs"] = kwargs
        req = json.loads(args[0])
        captured["request"] = req
        out = Path(req["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        for name in (
            "export_metadata.json",
            "backbone.xml",
            "backbone.bin",
            "state_encoder.xml",
            "state_encoder.bin",
            "action_step.xml",
            "action_step.bin",
        ):
            (out / name).write_text("{}", encoding="utf-8")
        (out / "physicalai_export.json").write_text(
            json.dumps({"quantize": req["quantize"], "verification": {"max_abs_diff": 0.001}}),
            encoding="utf-8",
        )
        return Run(framework="rldx", output_dir=out, checkpoint=out)

    with patch("physicalai_rldx_policy_plugin.engine.run_worker", side_effect=fake_run_worker):
        pkg = RLDXEngine.export(
            ckpt,
            tmp_path / "pkg_ov",
            backend="openvino",
            quantize="int8",
            task="pick up block",
            n_action_steps=2,
        )

    assert captured["env_name"] == "export"
    assert captured["request"]["quantize"] == "int8"  # type: ignore[index]
    assert captured["request"]["task"] == "pick up block"  # type: ignore[index]
    assert (pkg / "rldx.rldx" / "openvino" / "backbone.xml").is_file()
    desc = json.loads((pkg / "rldx.rldx" / "package.json").read_text(encoding="utf-8"))
    assert desc["format"] == "openvino"
    assert desc["n_action_steps"] == 2
    assert desc["export"]["quantize"] == "int8"
