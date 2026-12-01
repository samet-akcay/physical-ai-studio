# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated Tier 2 native inference worker running ``rldx.serving.policy.load_policy``."""

from __future__ import annotations

import importlib.metadata
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, BinaryIO

# Ensure sibling protocol module is importable when launched via `-P` or absolute path.
_WORKER_DIR = str(Path(__file__).resolve().parent)
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

import protocol  # noqa: E402


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return requested


def _resolve_embodiment(name: str) -> object:
    from rldx.data.embodiment_tags import EmbodimentTag

    if name in EmbodimentTag.__members__:
        return EmbodimentTag[name]
    for member in EmbodimentTag:
        if member.value == name or member.name.lower() == name.lower():
            return member
    valid = ", ".join(m.name for m in EmbodimentTag)
    msg = f"Unknown RLDX embodiment tag {name!r}; available: {valid}."
    raise ValueError(msg)


class _SessionState:
    """Mutable session state owned by one isolated Tier 2 inference worker."""

    def __init__(self) -> None:
        self.policy: Any = None
        self.has_memory = False
        self.session_id = "physicalai-runtime-session"
        self.episode_start = True

    def handle_load(self, request: dict[str, Any]) -> dict[str, Any]:
        import importlib.util

        started = time.monotonic()
        device = _resolve_device(str(request.get("device", "auto")))
        if device == "cpu" or importlib.util.find_spec("flash_attn") is None:
            os.environ.setdefault("RLDX_ATTN_IMPL", "sdpa")
        from rldx.configs.execution import InferenceRuntimeProfile
        from rldx.serving.policy import load_policy

        profile_name = str(request.get("runtime_profile", "eager" if device == "cpu" else "compile"))
        profile = InferenceRuntimeProfile(backend=profile_name)
        embodiment = _resolve_embodiment(str(request["embodiment_tag"]))
        self.policy = load_policy(
            embodiment,
            str(request["path"]),
            device=device,
            runtime_profile=profile,
        )
        self.has_memory = self.policy.get_memory() is not None
        self.episode_start = True
        modality = self.policy.get_modality_config()
        return {
            "ok": True,
            "device": device,
            "has_memory": self.has_memory,
            "load_seconds": round(time.monotonic() - started, 3),
            "video_keys": list(modality["video"].modality_keys),
            "state_keys": list(modality["state"].modality_keys),
            "action_keys": list(modality["action"].modality_keys),
            "language_keys": list(modality["language"].modality_keys),
            "video_length": len(modality["video"].delta_indices),
            "state_horizon": len(modality["state"].delta_indices),
            "action_horizon": len(modality["action"].delta_indices),
        }

    def handle_reset(self) -> dict[str, Any]:
        if self.policy is not None:
            if self.has_memory:
                self.policy.reset({"session_ids": [self.session_id]})
            else:
                self.policy.reset()
        self.episode_start = True
        return {"ok": True}

    def handle_predict(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.policy is None:
            return {"ok": False, "error": "RuntimeError", "message": "RLDX policy not loaded."}
        observation = request["observation"]
        seed = request.get("seed")
        options: dict[str, Any] = {}
        if self.has_memory:
            options["session_ids"] = [self.session_id]
            options["reset_memory"] = [self.episode_start]
            self.episode_start = False

        if seed is not None:
            actions = _predict_seeded(self.policy, observation, options or None, int(seed))
        else:
            actions, _info = self.policy.get_action(observation, options or None)
        return {"ok": True, "actions": actions}


def _predict_seeded(
    policy: object,
    observation: dict[str, Any],
    options: dict[str, Any] | None,
    seed: int,
) -> dict[str, Any]:
    import torch
    from rldx.model.inference_noise import noise_source

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _seeded_noise(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)

    with noise_source(_seeded_noise):
        actions, _info = policy.get_action(observation, options)  # type: ignore[attr-defined]
    return actions


def _handle_hello() -> dict[str, Any]:
    try:
        version = importlib.metadata.version("rldx")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return {"ok": True, "framework": "rldx", "package": "rldx", "version": version}


def _dispatch(state: _SessionState, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    op = request.get("op")
    if op == "hello":
        return _handle_hello(), False
    if op == "close":
        return {"ok": True}, True
    if op == "load":
        return state.handle_load(request), False
    if op == "reset":
        return state.handle_reset(), False
    if op == "predict":
        return state.handle_predict(request), False
    return {"ok": False, "error": "ValueError", "message": f"Unknown RLDX worker operation: {op!r}"}, False


def _serve(protocol_out: BinaryIO) -> int:
    stdin = sys.stdin.buffer
    state = _SessionState()
    while True:
        try:
            request = protocol.read_frame(stdin)
        except protocol.ProtocolError as exc:
            protocol.write_frame(protocol_out, {"ok": False, "error": "ProtocolError", "message": str(exc)})
            return 1
        if request is None:
            return 0
        try:
            reply, should_exit = _dispatch(state, request)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            reply, should_exit = {"ok": False, "error": type(exc).__name__, "message": str(exc)}, False
        protocol.write_frame(protocol_out, reply)
        if should_exit:
            return 0


def main() -> int:
    """Serve native RLDX inference over a pickle-free stdin/stdout pipe.

    Returns:
        Process exit code.
    """
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    protocol_out = os.fdopen(protocol_fd, "wb", buffering=0)
    try:
        return _serve(protocol_out)
    finally:
        protocol_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
