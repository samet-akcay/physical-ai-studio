# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OpenVINO export + Tier 3 Runtime parity and Tier 2 isolated worker tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from physicalai.engine import Engine
from torch import nn

from physicalai_rldx_policy_plugin._enablements.openvino.exporter import (
    export_modular_rldx_to_openvino,
    f16_safe_residual_stream,
)
from physicalai_rldx_policy_plugin.package import ARTIFACT_NAME, IoSpec, write_native_package, write_openvino_package
from physicalai_rldx_policy_plugin.runtime import RLDXRuntimeAdapter


class _TinyBackbone(nn.Module):
    def __init__(self, patch_dim: int, hidden: int, n_cog: int) -> None:
        super().__init__()
        self.proj = nn.Linear(patch_dim, hidden)
        self.tok_emb = nn.Embedding(256, hidden)
        self.n_cog = n_cog

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        vis = self.proj(pixel_values).mean(dim=0, keepdim=True)
        txt = self.tok_emb(input_ids.clamp(0, 255)).mean(dim=1, keepdim=True)
        fused = vis.unsqueeze(1) + txt
        return fused.expand(input_ids.shape[0], self.n_cog, -1).contiguous()


class _TinyMemory(nn.Module):
    def __init__(self, hidden: int, mem_len: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.mem_len = mem_len

    def forward(
        self,
        backbone_features: torch.Tensor,
        memory: torch.Tensor,
        reset_memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_cog, _ = backbone_features.shape
        fresh = backbone_features.repeat(1, self.mem_len, 1)
        shifted = torch.cat([memory[:, n_cog:, :], backbone_features], dim=1)
        next_memory = torch.where(reset_memory.view(bsz, 1, 1), fresh, shifted)
        aug = self.proj(next_memory[:, -n_cog:, :])
        return backbone_features + 0.1 * aug, next_memory


class _TinyStateEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden: int) -> None:
        super().__init__()
        self.vlln = nn.LayerNorm(hidden)
        self.fc = nn.Linear(state_dim, hidden)

    def forward(
        self,
        backbone_features: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del embodiment_id
        return self.vlln(backbone_features), self.fc(state)


class _TinyActionStep(nn.Module):
    def __init__(self, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.act_in = nn.Linear(action_dim, hidden)
        self.t_in = nn.Linear(1, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.act_out = nn.Linear(hidden, action_dim)

    def forward(
        self,
        actions: torch.Tensor,
        t_scalar: torch.Tensor,
        t_tok: torch.Tensor,
        vl_embeds: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        action_dim_mask: torch.Tensor,
    ) -> torch.Tensor:
        del t_scalar, embodiment_id
        h = self.act_in(actions * action_dim_mask)
        h += self.t_in(t_tok.unsqueeze(-1))
        h = h + vl_embeds.mean(dim=1, keepdim=True) + state_features.mean(dim=1, keepdim=True)
        return self.act_out(self.norm(h)) * action_dim_mask


@pytest.mark.parametrize("quantize", [None, "int8"])
@pytest.mark.parametrize("use_memory", [False, True])
def test_end_to_end_openvino_export_and_tier3_runtime_parity(
    tmp_path: Path,
    quantize: str | None,
    use_memory: bool,
) -> None:
    torch.manual_seed(7)
    patch_dim = 3 * 2 * 16 * 16
    hidden = 16
    n_cog = 4
    state_dim = 8
    action_dim = 8
    horizon = 4
    mem_len = 2

    backbone = _TinyBackbone(patch_dim, hidden, n_cog)
    memory = _TinyMemory(hidden, mem_len) if use_memory else None
    state_enc = _TinyStateEncoder(state_dim, hidden)
    action_step = _TinyActionStep(action_dim, hidden)

    pixel_values = torch.randn(4, patch_dim)
    input_ids = torch.randint(0, 50, (1, 12), dtype=torch.int64)
    state_tensor = torch.randn(1, 1, state_dim)
    emb_id = torch.tensor([0], dtype=torch.int64)
    mask = torch.ones(1, horizon, action_dim)
    mask[:, :, 3:] = 0.0
    noise = torch.randn(1, horizon, action_dim)

    ov_stage = tmp_path / f"ov_stage_{quantize}_{use_memory}"
    artifacts = export_modular_rldx_to_openvino(
        backbone_module=backbone,
        backbone_inputs=(pixel_values, input_ids),
        state_encoder_module=state_enc,
        state_tensor=state_tensor,
        embodiment_id=emb_id,
        action_step_module=action_step,
        action_dim_mask=mask,
        noise=noise,
        output_dir=ov_stage,
        num_inference_timesteps=4,
        memory_module=memory,
        memory_shape=(mem_len * n_cog, hidden) if use_memory else None,
        quantize=quantize,
        ov_device="CPU",
        tolerance=0.25 if quantize == "int8" else 1e-4,
        extra_metadata={
            "embodiment_tag": "general_embodiment",
            "embodiment_id": 0,
            "action_horizon": horizon,
            "max_action_dim": action_dim,
            "max_state_dim": state_dim,
            "n_cog_tokens": n_cog,
            "mask_padded_action_dims": True,
            "use_memory": use_memory,
            "memory_shape": [mem_len * n_cog, hidden] if use_memory else None,
            "image": {
                "max_area": 32 * 32,
                "resize_m": 32,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "video_length": 1,
                "num_views": 1,
            },
        },
    )
    assert "backbone" in artifacts.parts
    assert ("memory" in artifacts.parts) is use_memory
    assert artifacts.max_abs_diff <= artifacts.tolerance

    # Add statistics.json so Tier 3 codec maps state/action cleanly.
    (ov_stage / "statistics.json").write_text(
        json.dumps(
            {
                "general_embodiment": {
                    "state": {"arm": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}},
                    "action": {"arm": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}},
                },
            },
        ),
        encoding="utf-8",
    )

    io = IoSpec(cameras={"front": "front"}, state={"arm": (0, 3)}, action={"arm": (0, 3)})
    pkg = write_openvino_package(
        ov_stage,
        tmp_path / f"pkg_{quantize}_{use_memory}",
        io=io,
        embodiment_tag="general_embodiment",
        run_info={},
        environment={"framework": "rldx", "name": "export"},
        export_metadata={"quantize": quantize},
        n_action_steps=2,
    )

    obs = {
        "images": {"front": np.full((32, 32, 3), 128, dtype=np.uint8)},
        "state": np.array([0.1, -0.2, 0.3], dtype=np.float32),
        "task": "pick up the cube",
    }
    with RLDXRuntimeAdapter(device="CPU", seed=99) as adapter:
        adapter.load(pkg / ARTIFACT_NAME)
        assert adapter.output_names == ["action"]
        first = adapter.predict(obs)["action"]
        assert first.shape == (1, 2, 3)  # trimmed by n_action_steps=2
        assert np.isfinite(first).all()

        # Reset restores seed & memory carry so the next prediction matches identically.
        adapter.reset()
        repeated = adapter.predict(obs)["action"]
        np.testing.assert_allclose(first, repeated, atol=1e-6)

    # Also verify full Physical AI Runtime discovery via Engine.load() + RLDXResetCallback.
    with Engine.load(pkg, device="CPU", seed=99) as model:
        assert model.backend == "rldx"
        out = model.predict_action_chunk(obs)
        assert out.shape in {(1, 2, 3), (2, 3)}
        model.reset()


def test_f16_safe_residual_stream_preserves_exact_output() -> None:
    class _FakeMLP(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.w3 = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w3(x)

    class _FakeDouble(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.sa_norm1 = nn.LayerNorm(dim)
            self.sa_proj = nn.Linear(dim, dim)
            self.sa_norm2_attn = nn.Identity()
            self.sa_norm2_mlp = nn.LayerNorm(dim)
            self.sa_mlp = _FakeMLP(dim)
            self.sa_norm3_mlp = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.sa_proj(self.sa_norm1(x))
            return h + self.sa_mlp(self.sa_norm2_mlp(h))

    class _FakeMSAT(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.use_physics = False
            self.double_blocks = nn.ModuleList([_FakeDouble(dim)])
            self.single_blocks = nn.ModuleList()
            self.norm_out = nn.LayerNorm(dim)
            self.out_proj = nn.Linear(dim, dim)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            h = self.double_blocks[0](hidden_states)
            return self.out_proj(self.norm_out(h))

    torch.manual_seed(0)
    msat = _FakeMSAT(8)
    x = torch.randn(1, 4, 8) * 100.0
    ref = msat(x)

    with f16_safe_residual_stream(msat, scale=16.0):
        scaled_out = msat(x)
    torch.testing.assert_close(scaled_out, ref, atol=1e-4, rtol=1e-4)

    # Exiting the context restores weights & eps cleanly.
    restored = msat(x)
    torch.testing.assert_close(restored, ref, atol=1e-6, rtol=1e-6)


def test_tier2_native_worker_protocol_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise RLDXRuntimeAdapter's Tier 2 subprocess IPC using a lightweight mock worker."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "processor_config.json").write_text("{}", encoding="utf-8")
    (ckpt / "statistics.json").write_text("{}", encoding="utf-8")
    (ckpt / "embodiment_id.json").write_text("{}", encoding="utf-8")

    io = IoSpec(cameras={"front": "front"}, state={"arm": (0, 3)}, action={"arm": (0, 3)})
    pkg = write_native_package(
        ckpt,
        tmp_path / "pkg_native",
        io=io,
        embodiment_tag="GENERAL_EMBODIMENT",
        run_info={},
        environment={"framework": "rldx", "name": "default"},
    )

    proto_dir = Path(__file__).resolve().parents[1] / "src" / "physicalai_rldx_policy_plugin" / "_worker"
    mock_worker = tmp_path / "mock_infer.py"
    mock_worker.write_text(
        f"""
import os, sys
sys.path.insert(0, {str(proto_dir)!r})
import numpy as np
import protocol

fd = os.dup(1)
os.dup2(2, 1)
out = os.fdopen(fd, "wb", buffering=0)
while True:
    req = protocol.read_frame(sys.stdin.buffer)
    if req is None:
        break
    op = req["op"]
    if op == "hello":
        protocol.write_frame(out, {{"ok": True, "version": "1.1.0"}})
    elif op == "load":
        protocol.write_frame(out, {{"ok": True, "device": "cpu", "video_length": 1, "state_horizon": 1}})
    elif op == "predict":
        seed = req.get("seed", 0)
        act = np.full((1, 4, 3), float(seed), dtype=np.float32)
        protocol.write_frame(out, {{"ok": True, "actions": {{"arm": act}}}})
    elif op == "reset":
        protocol.write_frame(out, {{"ok": True}})
    elif op == "close":
        protocol.write_frame(out, {{"ok": True}})
        break
out.close()
""",
        encoding="utf-8",
    )

    monkeypatch.setattr("physicalai_rldx_policy_plugin.runtime.infer_worker_resource", lambda: mock_worker)
    obs = {
        "images": {"front": np.zeros((16, 16, 3), dtype=np.uint8)},
        "state": np.zeros(3, dtype=np.float32),
        "task": "move arm",
    }
    with RLDXRuntimeAdapter(device="cpu", interpreter=sys.executable, seed=5) as adapter:
        adapter.load(pkg / ARTIFACT_NAME)
        out1 = adapter.predict(obs)["action"]
        out2 = adapter.predict(obs)["action"]
        assert out1.shape == (1, 4, 3)
        np.testing.assert_allclose(out1, 5.0)
        np.testing.assert_allclose(out2, 6.0)
        adapter.reset()
        out3 = adapter.predict(obs)["action"]
        np.testing.assert_allclose(out3, 5.0)
