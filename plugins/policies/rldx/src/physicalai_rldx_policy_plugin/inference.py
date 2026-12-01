# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lazy Runtime adapter registration for RLWRLD RLDX policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .package import ARTIFACT_SUFFIX, BACKEND

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry

_RUNTIME_ADAPTER_MODULE = "physicalai_rldx_policy_plugin.runtime"


def register(registry: RuntimeAdapterRegistry) -> None:
    """Register the RLDX Runtime adapter without importing training or PyTorch code.

    Args:
        registry: Runtime's inference-adapter registry.
    """
    registry.register_lazy_module(
        BACKEND,
        _RUNTIME_ADAPTER_MODULE,
        extensions=(ARTIFACT_SUFFIX,),
    )


__all__ = ["register"]
