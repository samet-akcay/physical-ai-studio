# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""First-party Trainer Engine compatibility tests."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import lightning
import pytest

from physicalai.engine import Engine
from physicalai.policies.base.policy import Policy
from physicalai.train import Trainer

if TYPE_CHECKING:

    pass


@pytest.mark.parametrize("method_name", ["fit", "validate", "test", "predict"])
def test_trainer_training_methods_are_unchanged_lightning_methods(method_name: str) -> None:
    trainer_method = getattr(Trainer, method_name)
    lightning_method = getattr(lightning.Trainer, method_name)

    assert trainer_method is lightning_method
    assert inspect.signature(trainer_method) == inspect.signature(lightning_method)


def test_physicalai_engine_is_registered_and_create_preserves_trainer_options() -> None:
    engine_class = Engine.get("physicalai")
    trainer = Engine.create("physicalai", max_epochs=2, logger=False)

    assert engine_class is Trainer
    assert isinstance(trainer, Trainer)
    assert trainer.max_epochs == 2


def test_first_party_engine_exposes_policy_schema_and_capabilities() -> None:
    schema = Trainer.config_schema("act")
    capabilities = Trainer.capabilities("act")

    assert schema["type"] == "object"
    assert schema["title"] == "ACTConfig"
    assert "cpu" in capabilities.training_accelerators
    assert capabilities.export_formats


def test_studio_owned_first_party_run_path_remains_separate() -> None:
    with pytest.raises(NotImplementedError, match="run_training_job"):
        Trainer.run({}, dataset=Path("dataset"), output_dir=Path("output"), device="cpu")


def test_policy_names_resolve_without_importing_unrelated_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short name imports only its own policy; a class path skips policies that fail to import."""
    import physicalai.policies as policies
    from physicalai.train import trainer as trainer_module

    class SmolVLA(Policy):  # type: ignore[misc]
        pass

    imported: list[str] = []

    def get_class(name: str) -> type[Policy]:
        imported.append(name)
        if name == "act":
            msg = "an unrelated optional dependency is missing"
            raise ImportError(msg)
        return SmolVLA

    monkeypatch.setattr(policies, "list_physicalai_policies", lambda: ["act", "smolvla"])
    monkeypatch.setattr(policies, "get_physicalai_policy_class", get_class)

    assert trainer_module._resolve_policy_class("smolvla", Policy) is SmolVLA
    assert imported == ["smolvla"]
    imported.clear()
    assert trainer_module._resolve_policy_class(f"{SmolVLA.__module__}.SmolVLA", Policy) is SmolVLA
    assert imported == ["act", "smolvla"]
    with pytest.raises(ValueError, match="Unknown first-party policy class 'nope'"):
        trainer_module._resolve_policy_class("nope", Policy)


def test_first_party_export_requires_an_explicit_backend(tmp_path: Path) -> None:
    """Like `Policy.export()` and `pai export`, `Trainer.export()` has no default backend."""
    with pytest.raises(ValueError, match="Choose an export backend: executorch, onnx, openvino, torch"):
        Trainer.export(object(), tmp_path / "export")
