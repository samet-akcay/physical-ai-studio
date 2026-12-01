# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pure-NumPy Tier 3 RLDX preprocessing, planning, and torch-free import guarantees."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from physicalai_rldx_policy_plugin.ov_preprocessing import (
    PromptTemplateSpec,
    StateActionCodecNP,
    TensorImageSpecNP,
    compute_deepstack_np,
    compute_rope_index_np,
    compute_text_cu_seqlens_np,
    compute_token_compression_np,
    compute_vision_layout_np,
    extend_for_cog_tokens_np,
    formalize_language_text,
    preprocess_image_frame,
    resize_preserve_aspect_area_then_crop,
)


def test_aspect_area_resize_and_crop_matches_rldx_geometry() -> None:
    assert resize_preserve_aspect_area_then_crop(480, 640, max_area=65536, align_m=32) == ((192, 256), (192, 256))
    assert resize_preserve_aspect_area_then_crop(256, 256, max_area=65536, align_m=32) == ((256, 256), (256, 256))

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = preprocess_image_frame(frame, max_area=65536, align_m=32)
    assert out.shape == (192, 256, 3)
    assert out.dtype == np.uint8


def test_tensor_image_patchify_shapes_and_values() -> None:
    spec = TensorImageSpecNP(patch_size=16, temporal_patch_size=2, merge_size=2)
    imgs = np.full((2, 64, 64, 3), 255, dtype=np.uint8)
    patches = spec.patchify(imgs)
    # 2 images * (64/16)*(64/16) = 32 patches; each patch = 3 * 2 * 16 * 16 = 1536
    assert patches.shape == (32, 1536)
    assert patches.dtype == np.float32
    np.testing.assert_allclose(patches, 1.0, atol=1e-6)


def test_host_planners_pure_numpy_consistency() -> None:
    grid = np.array([[1, 4, 4], [1, 4, 4]], dtype=np.int64)
    layout = compute_vision_layout_np(grid, spatial_merge_size=2, max_seqlen=64)
    assert layout["rotary_position_ids"].shape == (32, 2)
    assert layout["merge_index"].shape == (32,)
    assert layout["cu_seqlens"].tolist() == [0, 16, 32]
    assert layout["split_sizes"] == (4, 4)

    tmpl = PromptTemplateSpec(
        left_ids=(1, 2),
        before_text="task: ",
        after_text="",
        right_ids=(151652, 151655, 151655, 151655, 151655, 151653, 151652, 151655, 151655, 151655, 151655, 151653, 3),
        pad_token_id=0,
        total_len=28,
        vision_start_token_id=151652,
        image_token_id=151655,
    )
    input_ids, attn_mask = tmpl.compose("go")
    assert input_ids.shape == (1, 28)
    assert input_ids[0, 0] == 0  # left-padded
    assert attn_mask.sum() == 2 + len("task: go") + 13

    ext_ids, ext_mask = extend_for_cog_tokens_np(input_ids, attn_mask, n_cog_tokens=4)
    pos_ids = compute_rope_index_np(
        ext_ids,
        grid,
        ext_mask,
        spatial_merge_size=2,
        image_token_id=151655,
        vision_start_token_id=151652,
    )
    assert pos_ids.shape == (3, 1, ext_ids.shape[1])

    comp_plan, comp_mask = compute_token_compression_np(input_ids, attn_mask, 4, 151652, num_views=1)
    assert comp_plan["compress"].tolist() == [True]
    assert comp_mask.shape == comp_plan["gather_index"].shape

    visual_rows = compute_deepstack_np(input_ids, 4, 151655)
    assert visual_rows.size == 8

    cu_before = compute_text_cu_seqlens_np(ext_mask)
    cu_after = compute_text_cu_seqlens_np(comp_mask)
    assert cu_before.dtype == np.int32
    assert cu_after.dtype == np.int32


def test_state_action_codec_roundtrip() -> None:
    stats = {
        "arm": {"min": [-2.0, -1.0], "max": [2.0, 1.0], "q01": [-1.5, -0.5], "q99": [1.5, 0.5]},
        "gripper": {"min": [0.0], "max": [1.0]},
    }
    codec = StateActionCodecNP(
        state_stats=stats,
        action_stats=stats,
        state_keys=("arm", "gripper"),
        action_keys=("arm", "gripper"),
        max_state_dim=8,
        max_action_dim=8,
    )
    encoded = codec.encode_state({
        "arm": np.array([[0.0, 0.5]], dtype=np.float32),
        "gripper": np.array([[1.0]], dtype=np.float32),
    })
    assert encoded.shape == (1, 1, 8)
    np.testing.assert_allclose(encoded[0, 0, :3], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(encoded[0, 0, 3:], 0.0)

    mask = codec.action_dim_mask(action_horizon=4)
    assert mask.shape == (1, 4, 8)
    np.testing.assert_allclose(mask[0, :, :3], 1.0)
    np.testing.assert_allclose(mask[0, :, 3:], 0.0)

    decoded = codec.decode_action(encoded)
    np.testing.assert_allclose(decoded["arm"], [[[0.0, 0.5]]], atol=1e-6)
    np.testing.assert_allclose(decoded["gripper"], [[[1.0]]], atol=1e-6)


def test_formalize_language_and_relative_action_decoding() -> None:
    assert formalize_language_text("Pick up the RED bowl, please!") == "pick up the red bowl please"

    stats = {
        "joints": {"min": [-1.0, -1.0], "max": [1.0, 1.0]},
        "eef": {"min": [-1.0] * 6, "max": [1.0] * 6},
    }
    codec = StateActionCodecNP(
        state_stats=stats,
        action_stats=stats,
        state_keys=("joints", "eef"),
        action_keys=("joints", "eef"),
        max_state_dim=16,
        max_action_dim=16,
        apply_sincos_state_encoding=True,
        use_relative_action=True,
        state_sin_cos_keys=("joints",),
        action_configs=[
            {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": "joints"},
            {"rep": "RELATIVE", "type": "EEF", "format": "XYZ_ROTVEC", "state_key": "eef"},
        ],
    )
    state_groups = {
        "joints": np.array([[0.25, -0.5]], dtype=np.float32),
        "eef": np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    }
    enc_state = codec.encode_state(state_groups)
    # sin/cos doubles joints (2 -> 4), eef stays 6 -> total active = 10
    np.testing.assert_allclose(enc_state[0, 0, :2], np.sin([0.25, -0.5]), atol=1e-6)
    np.testing.assert_allclose(enc_state[0, 0, 2:4], np.cos([0.25, -0.5]), atol=1e-6)

    norm_action = np.zeros((1, 2, 16), dtype=np.float32)
    norm_action[0, :, :2] = 0.1  # relative joint delta
    norm_action[0, :, 2:5] = 0.5  # relative xyz translation delta
    decoded = codec.decode_action(norm_action, state_groups=state_groups)
    np.testing.assert_allclose(decoded["joints"], [[[0.35, -0.4], [0.35, -0.4]]], atol=1e-6)
    np.testing.assert_allclose(decoded["eef"][0, :, :3], [[1.5, 2.5, 3.5], [1.5, 2.5, 3.5]], atol=1e-6)


def test_tier3_runtime_modules_import_without_torch() -> None:
    """Layer 1 boundary: importing runtime/preprocessing/package/inference must never pull in PyTorch."""
    code = (
        "import sys; "
        "import physicalai_rldx_policy_plugin.inference; "
        "import physicalai_rldx_policy_plugin.package; "
        "import physicalai_rldx_policy_plugin.ov_preprocessing; "
        "import physicalai_rldx_policy_plugin.runtime; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by Tier 3 Runtime modules'; "
        "assert 'rldx' not in sys.modules, 'rldx must not be imported by host Runtime modules'"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
