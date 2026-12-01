# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch-free pure-NumPy host preprocessing, planning, and state/action codecs for RLDX Tier 3 OpenVINO inference.

This module mirrors the host-side algorithms of upstream ``RLWRLD/RLDX-1``
(``rldx/data/augmentations.py``, ``rldx/planner/input/*``, ``rldx/data/state_action/*``)
using only the standard library, NumPy, Pillow (with optional OpenCV), and ``tokenizers``.
It must never import ``torch`` or ``rldx``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

COG_PLACEHOLDER_TOKEN_ID = 248068
DEFAULT_IMAGE_MEAN = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD = (0.5, 0.5, 0.5)
_RANK_2 = 2
_RANK_3 = 3
_RGBA_CHANNELS = 4
_ROT_MAT_DIM = 3
_HOMO_DIM = 4
_XYZ_ROTVEC_DIM = 6
_XYZ_ROT6D_DIM = 9
_IMAGE_CHANNEL_COUNTS = frozenset({1, 3, 4})
_STAT_EPS = 1e-8
_ROT_EPS = 1e-12
_FORMALIZE_RE = re.compile(r"[^\w\s]")


def formalize_language_text(text: str) -> str:
    """Apply RLDX's ``formalize_language`` normalization (lowercase + strip punctuation).

    Returns:
        Normalized instruction string.
    """
    return _FORMALIZE_RE.sub("", text.lower())


def resize_preserve_aspect_area_then_crop(
    height: int,
    width: int,
    max_area: int = 256**2,
    align_m: int = 32,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute aspect-ratio-preserving resize and ``align_m``-aligned center-crop sizes.

    Mirrors ``rldx.data.augmentations.resize_preserve_aspect_area_then_crop`` exactly.

    Args:
        height: Input image height.
        width: Input image width.
        max_area: Maximum pixel area budget.
        align_m: Spatial alignment multiple.

    Returns:
        ``((h_resized, w_resized), (h_cropped, w_cropped))``.
    """
    smax = min(1.0, math.sqrt(max_area / (height * width)))
    short, long_ = (height, width) if height <= width else (width, height)

    short_r = max(align_m, int((short * smax) // align_m) * align_m)
    scale = short_r / short
    long_r = int(long_ * scale)

    h_r, w_r = (short_r, long_r) if height <= width else (long_r, short_r)
    h_c = h_r - (h_r % align_m)
    w_c = w_r - (w_r % align_m)
    return (h_r, w_r), (h_c, w_c)


def preprocess_image_frame(
    frame: np.ndarray,
    *,
    max_area: int = 256**2,
    align_m: int = 32,
    crop_fraction: float | None = None,
) -> np.ndarray:
    """Apply RLDX deterministic eval image preprocessing to one RGB ``(H, W, C)`` uint8 frame.

    Args:
        frame: Image array in ``(H, W, C)`` or ``(C, H, W)`` layout, ``uint8`` or float in ``[0, 1]``.
        max_area: Maximum area budget for ``AspectAreaResizeAndCrop``.
        align_m: Alignment multiple for center crop.
        crop_fraction: Optional eval center crop fraction resized back to ``(h_c, w_c)``.

    Returns:
        ``uint8`` array of shape ``(h_c, w_c, 3)``.
    """
    img = _normalize_hwc_uint8(frame)
    height, width = img.shape[:2]
    (h_r, w_r), (h_c, w_c) = resize_preserve_aspect_area_then_crop(
        height,
        width,
        max_area=max_area,
        align_m=align_m,
    )
    if (h_r, w_r) != (height, width):
        img = _resize_uint8(img, w_r, h_r)
    if (h_c, w_c) != (h_r, w_r):
        top = (h_r - h_c) // 2
        left = (w_r - w_c) // 2
        img = img[top : top + h_c, left : left + w_c]
    if crop_fraction is not None:
        crop_h = max(1, int(h_c * crop_fraction))
        crop_w = max(1, int(w_c * crop_fraction))
        top = (h_c - crop_h) // 2
        left = (w_c - crop_w) // 2
        window = img[top : top + crop_h, left : left + crop_w]
        img = _resize_uint8_bilinear(window, w_c, h_c)
    return np.ascontiguousarray(img, dtype=np.uint8)


def _normalize_hwc_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == _RANK_2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == _RANK_3 and arr.shape[0] in _IMAGE_CHANNEL_COUNTS and arr.shape[-1] not in _IMAGE_CHANNEL_COUNTS:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != _RANK_3:
        msg = f"Expected 2D or 3D image frame, got shape {arr.shape}."
        raise ValueError(msg)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == _RGBA_CHANNELS:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(arr.max()) if arr.size else 0.0
        scaled = arr * 255.0 if max_val <= 1.0 + 1e-6 else arr
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return np.asarray(arr, dtype=np.uint8)


def _resize_uint8(img: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        import cv2  # noqa: PLC0415

        return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    except ImportError:
        pil = Image.fromarray(img)
        return np.asarray(pil.resize((width, height), resample=Image.Resampling.BOX), dtype=np.uint8)


def _resize_uint8_bilinear(img: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(img)
    return np.asarray(pil.resize((width, height), resample=Image.Resampling.BILINEAR), dtype=np.uint8)


@dataclass(frozen=True)
class TensorImageSpecNP:
    """Pure-NumPy counterpart of ``rldx.planner.input.tensor_image.TensorImageSpec``."""

    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    rescale_factor: float = 1.0 / 255.0
    image_mean: tuple[float, ...] = DEFAULT_IMAGE_MEAN
    image_std: tuple[float, ...] = DEFAULT_IMAGE_STD

    def lookup(self) -> np.ndarray:
        """Build the ``(C, 256)`` float32 uint8->normalized LUT.

        Returns:
            Float32 lookup table of shape ``(channels, 256)``.
        """
        values = np.arange(256, dtype=np.float64) * self.rescale_factor
        scaled = values.astype(np.float32)
        channels = [
            (scaled - np.float32(mean)) / np.float32(std)
            for mean, std in zip(self.image_mean, self.image_std, strict=True)
        ]
        return np.stack(channels, axis=0)

    def patchify(self, images: np.ndarray) -> np.ndarray:
        """Convert ``(N, H, W, C)`` uint8 frames into Qwen3-VL ``pixel_values`` patches.

        Returns:
            Float32 patch matrix of shape ``(N * grid_h * grid_w, C * temporal * patch^2)``.
        """
        lut = self.lookup()
        count, height, width, channels = images.shape
        channel_idx = np.arange(channels, dtype=np.int64)[None, None, None, :]
        normalized = lut[channel_idx, images.astype(np.int64)]

        patch = self.patch_size
        temporal = self.temporal_patch_size
        merge = self.merge_size
        grid_h, grid_w = height // patch, width // patch

        patches = np.broadcast_to(normalized[:, None], (count, temporal, height, width, channels))
        patches = patches.reshape(
            count,
            1,
            temporal,
            grid_h // merge,
            merge,
            patch,
            grid_w // merge,
            merge,
            patch,
            channels,
        )
        patches = np.transpose(patches, (0, 1, 3, 6, 4, 7, 9, 2, 5, 8))
        return np.ascontiguousarray(
            patches.reshape(count * grid_h * grid_w, channels * temporal * patch * patch),
            dtype=np.float32,
        )

    def grid_thw(self, count: int, height: int, width: int) -> np.ndarray:
        """Return ``(count, 3)`` int64 ``[t, h, w]`` grid rows."""
        row = np.array([1, height // self.patch_size, width // self.patch_size], dtype=np.int64)
        return np.repeat(row[None, :], count, axis=0)


def compute_vision_layout_np(  # noqa: PLR0914
    grid_thw: np.ndarray,
    spatial_merge_size: int = 2,
    *,
    max_seqlen: int = 256,
) -> dict[str, Any]:
    """Pure-NumPy counterpart of ``rldx.planner.input.vision_layout.compute_vision_layout_plan``.

    Returns:
        Mapping with ``shapes``, ``rotary_position_ids``, ``merge_index``, ``cu_seqlens``,
        ``max_seqlen``, and ``split_sizes``.
    """
    shapes = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw.tolist())
    observed_max = max(h * w for _, h, w in shapes)
    if observed_max > max_seqlen:
        max_seqlen = 1 << (observed_max - 1).bit_length()

    merge = spatial_merge_size
    rotary_parts: list[np.ndarray] = []
    merge_parts: list[np.ndarray] = []
    patch_offset = 0
    for frames, height, width in shapes:
        rows = np.arange(height // merge, dtype=np.int64)
        cols = np.arange(width // merge, dtype=np.int64)
        inner_r = np.arange(merge, dtype=np.int64)
        inner_c = np.arange(merge, dtype=np.int64)
        row = rows[:, None, None, None] * merge + inner_r[None, None, :, None]
        col = cols[None, :, None, None] * merge + inner_c[None, None, None, :]
        row_b = np.broadcast_to(row, (height // merge, width // merge, merge, merge)).reshape(-1)
        col_b = np.broadcast_to(col, (height // merge, width // merge, merge, merge)).reshape(-1)
        positions = np.stack((row_b, col_b), axis=-1)
        rotary_parts.append(np.tile(positions, (frames, 1)))

        source_grid = np.arange(height * width, dtype=np.int64).reshape(height // merge, merge, width // merge, merge)
        source_flat = np.transpose(source_grid, (0, 2, 1, 3)).reshape(-1) + patch_offset
        merge_parts.append(np.tile(source_flat, frames))
        patch_offset += height * width

    frame_lengths = np.array(
        [h * w for frames, h, w in shapes for _ in range(frames)],
        dtype=np.int32,
    )
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(frame_lengths, dtype=np.int32)])
    split_sizes = tuple(frames * h * w // (merge**2) for frames, h, w in shapes)
    return {
        "shapes": shapes,
        "rotary_position_ids": np.concatenate(rotary_parts, axis=0).astype(np.int64),
        "merge_index": np.concatenate(merge_parts, axis=0).astype(np.int64),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": int(max_seqlen),
        "split_sizes": split_sizes,
    }


def extend_for_cog_tokens_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    n_cog_tokens: int,
    placeholder_token_id: int = COG_PLACEHOLDER_TOKEN_ID,
) -> tuple[np.ndarray, np.ndarray]:
    """Append cognition placeholder tokens and valid attention mask entries.

    Returns:
        ``(extended_input_ids, extended_attention_mask)``.
    """
    bsz = input_ids.shape[0]
    meta_ids = np.full((bsz, n_cog_tokens), placeholder_token_id, dtype=input_ids.dtype)
    meta_ones = np.ones((bsz, n_cog_tokens), dtype=attention_mask.dtype)
    return np.concatenate([input_ids, meta_ids], axis=1), np.concatenate([attention_mask, meta_ones], axis=1)


def compute_rope_index_np(  # noqa: PLR0914
    extended_input_ids: np.ndarray,
    image_grid_thw: np.ndarray,
    extended_attention_mask: np.ndarray,
    *,
    spatial_merge_size: int,
    image_token_id: int,
    vision_start_token_id: int,
) -> np.ndarray:
    """Pure-NumPy counterpart of ``rldx.planner.input.positioning.get_rope_index`` for image inputs.

    Returns:
        3D M-RoPE position IDs of shape ``(3, batch, seq_len)``.
    """
    bsz, seq_len = extended_input_ids.shape
    position_ids = np.ones((3, bsz, seq_len), dtype=np.int64)
    image_index = 0

    for i in range(bsz):
        valid_mask = extended_attention_mask[i] == 1
        valid_ids = extended_input_ids[i][valid_mask]
        tokens = valid_ids.tolist()

        vision_starts = np.nonzero(valid_ids == vision_start_token_id)[0]
        image_nums = int(np.sum(valid_ids[vision_starts + 1] == image_token_id)) if vision_starts.size else 0

        pos_parts: list[np.ndarray] = []
        cursor = 0
        for _ in range(image_nums):
            ed = tokens.index(image_token_id, cursor)
            t, h, w = (int(v) for v in image_grid_thw[image_index])
            image_index += 1
            llm_t = t
            llm_h = h // spatial_merge_size
            llm_w = w // spatial_merge_size

            text_len = ed - cursor
            st_idx = int(pos_parts[-1].max()) + 1 if pos_parts else 0
            if text_len > 0:
                text_pos = np.broadcast_to(np.arange(text_len, dtype=np.int64)[None, :], (3, text_len)) + st_idx
                pos_parts.append(text_pos)

            t_idx = np.broadcast_to(np.arange(llm_t, dtype=np.int64)[:, None], (llm_t, llm_h * llm_w)).reshape(-1)
            h_idx = np.broadcast_to(np.arange(llm_h, dtype=np.int64)[None, :, None], (llm_t, llm_h, llm_w)).reshape(-1)
            w_idx = np.broadcast_to(np.arange(llm_w, dtype=np.int64)[None, None, :], (llm_t, llm_h, llm_w)).reshape(-1)
            pos_parts.append(np.stack([t_idx, h_idx, w_idx], axis=0) + text_len + st_idx)
            cursor = ed + llm_t * llm_h * llm_w

        if cursor < len(tokens):
            st_idx = int(pos_parts[-1].max()) + 1 if pos_parts else 0
            text_len = len(tokens) - cursor
            pos_parts.append(np.broadcast_to(np.arange(text_len, dtype=np.int64)[None, :], (3, text_len)) + st_idx)

        llm_positions = np.concatenate(pos_parts, axis=1).reshape(3, -1)
        position_ids[:, i, valid_mask] = llm_positions

    return position_ids


def compute_token_compression_np(  # noqa: PLR0914
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    n_cog_tokens: int,
    pattern_token_id: int,
    num_views: int | Sequence[int] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pure-NumPy counterpart of ``rldx.planner.input.token_compression.compute_token_compression_plan``.

    Returns:
        ``(compression_plan_dict, compressed_attention_mask)``.

    Raises:
        ValueError: If a sample does not contain *pattern_token_id*.
    """
    extended_ids, extended_mask = extend_for_cog_tokens_np(input_ids, attention_mask, n_cog_tokens)
    bsz, seq_len = extended_ids.shape
    begin = np.empty((bsz,), dtype=np.int64)
    end = np.empty((bsz,), dtype=np.int64)

    views_per_sample: list[int] | None = None
    if num_views is not None:
        views_per_sample = [int(num_views)] * bsz if isinstance(num_views, int) else [int(v) for v in num_views]

    for b in range(bsz):
        matches = np.nonzero(extended_ids[b] == pattern_token_id)[0]
        if matches.size == 0:
            msg = "Token compression plan requires at least one vision_start token per sample."
            raise ValueError(msg)
        begin[b] = int(matches[0])
        if views_per_sample is not None:
            views = views_per_sample[b]
            end[b] = int(matches[-views])
        else:
            end[b] = int(matches[-1])

    compress = end > begin
    new_len = seq_len - (end - begin) + compress.astype(np.int64)
    out_len = int(new_len.max())

    gather_index = np.zeros((bsz, out_len), dtype=np.int64)
    pad_mask = np.ones((bsz, out_len), dtype=np.bool_)
    motion_slot = np.zeros((bsz, out_len), dtype=np.bool_)
    compressed_mask = np.zeros((bsz, out_len), dtype=extended_mask.dtype)

    for b in range(bsz):
        front = np.arange(begin[b], dtype=np.int64)
        back = np.arange(end[b], seq_len, dtype=np.int64)
        source = np.concatenate([front, begin[b : b + 1], back]) if compress[b] else np.concatenate([front, back])
        offset = out_len - source.size
        gather_index[b, offset:] = source
        pad_mask[b, offset:] = False
        if compress[b]:
            motion_slot[b, offset + front.size] = True
        compressed_mask[b, offset:] = extended_mask[b, source]
        if compress[b]:
            compressed_mask[b, offset + front.size] = 1

    plan = {
        "gather_index": gather_index,
        "pad_mask": pad_mask,
        "motion_slot": motion_slot,
        "begin": begin,
        "end": end,
        "compress": compress,
    }
    return plan, compressed_mask


def compute_deepstack_np(input_ids: np.ndarray, n_cog_tokens: int, image_token_id: int) -> np.ndarray:
    """Return 1D int64 indices of image placeholder tokens in the flattened cog-extended sequence."""
    extended_ids, _ = extend_for_cog_tokens_np(input_ids, np.ones_like(input_ids), n_cog_tokens)
    return np.nonzero(extended_ids.reshape(-1) == image_token_id)[0].astype(np.int64)


def compute_text_cu_seqlens_np(mask: np.ndarray) -> np.ndarray:
    """Build left-padded FlashAttention/SDPA ``cu_seqlens`` from a 2D attention mask.

    Returns:
        1D ``int32`` cumulative sequence lengths array.
    """
    rows, width = mask.shape
    lengths = mask.sum(axis=-1, dtype=np.int32)
    ends = np.arange(1, rows + 1, dtype=np.int32) * width
    bounds = np.stack([ends - lengths, ends], axis=1).reshape(-1)
    return np.concatenate([np.zeros(1, dtype=np.int32), bounds])


@dataclass(frozen=True)
class PromptTemplateSpec:
    """Exact left-padded token composer mirroring upstream ``PromptFrame`` + ``PromptEncoder``.

    Attributes:
        left_ids: Token IDs before the plain-text boundary (contains special tokens & vision spans
            when ``image_first=True``, or chat header when ``image_first=False``).
        before_text: Plain-text prefix concatenated directly onto the prompt string before tokenizing.
        after_text: Plain-text suffix concatenated directly after the prompt string before tokenizing.
        right_ids: Token IDs after the plain-text boundary (contains vision spans when
            ``image_first=False``, plus assistant/turn suffix).
        pad_token_id: Pad token ID placed on the left.
        total_len: Fixed traced ``input_ids`` sequence length produced at export time.
        vision_start_token_id: Token ID for ``<|vision_start|>``.
        image_token_id: Token ID for ``<|image_pad|>``.
    """

    left_ids: tuple[int, ...]
    before_text: str
    after_text: str
    right_ids: tuple[int, ...]
    pad_token_id: int
    total_len: int
    vision_start_token_id: int = 151652
    image_token_id: int = 151655

    def compose(
        self,
        prompt: str,
        tokenizer_path: Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compose a left-padded ``(1, total_len)`` ``(input_ids, attention_mask)`` pair.

        Returns:
            ``(input_ids, attention_mask)`` matching ``PromptEncoder._tokenize_prompts``.

        Raises:
            ValueError: If the encoded prompt exceeds the fixed traced ``total_len``.
        """
        middle_ids = encode_instruction_tokens(tokenizer_path, f"{self.before_text}{prompt}{self.after_text}")
        active = [*self.left_ids, *middle_ids, *self.right_ids]
        if len(active) > self.total_len:
            msg = (
                f"Encoded prompt length ({len(active)} tokens) exceeds exported static "
                f"sequence length ({self.total_len}). Re-export with a larger max_prompt_tokens."
            )
            raise ValueError(msg)
        pad_count = self.total_len - len(active)
        ids = [self.pad_token_id] * pad_count + active
        mask = [0] * pad_count + [1] * len(active)
        return np.array([ids], dtype=np.int64), np.array([mask], dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary.

        Returns:
            Serialized template fields.
        """
        return {
            "left_ids": list(self.left_ids),
            "before_text": self.before_text,
            "after_text": self.after_text,
            "right_ids": list(self.right_ids),
            "pad_token_id": self.pad_token_id,
            "total_len": self.total_len,
            "vision_start_token_id": self.vision_start_token_id,
            "image_token_id": self.image_token_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PromptTemplateSpec:
        """Deserialize from JSON dictionary.

        Returns:
            Reconstructed :class:`PromptTemplateSpec`.
        """
        return cls(
            left_ids=tuple(int(v) for v in value["left_ids"]),
            before_text=str(value["before_text"]),
            after_text=str(value["after_text"]),
            right_ids=tuple(int(v) for v in value["right_ids"]),
            pad_token_id=int(value["pad_token_id"]),
            total_len=int(value["total_len"]),
            vision_start_token_id=int(value.get("vision_start_token_id", 151652)),
            image_token_id=int(value.get("image_token_id", 151655)),
        )


def encode_instruction_tokens(tokenizer_path: Path | None, text: str) -> list[int]:
    """Encode a string using a saved Hugging Face ``tokenizer.json`` without PyTorch.

    Returns:
        List of integer token IDs.
    """
    if tokenizer_path is None or not tokenizer_path.is_file():
        return [ord(ch) % 256 for ch in text]
    from tokenizers import Tokenizer  # noqa: PLC0415

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return [int(tid) for tid in tokenizer.encode(text, add_special_tokens=False).ids]


class StateActionCodecNP:
    """Pure-NumPy state normalization and action denormalization matching RLDX's ``StateActionProcessor``."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        state_stats: Mapping[str, Mapping[str, list[float]]],
        action_stats: Mapping[str, Mapping[str, list[float]]],
        state_keys: Sequence[str],
        action_keys: Sequence[str],
        max_state_dim: int = 64,
        max_action_dim: int = 64,
        normalization_type: str = "min_max",
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        mask_padded_action_dims: bool = True,
        apply_sincos_state_encoding: bool = False,
        use_relative_action: bool = False,
        state_sin_cos_keys: Sequence[str] | None = None,
        state_mean_std_keys: Sequence[str] | None = None,
        action_mean_std_keys: Sequence[str] | None = None,
        action_configs: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> None:
        """Initialize codec from checkpoint statistics and model configuration."""
        self.state_stats = dict(state_stats)
        self.action_stats = dict(action_stats)
        self.state_keys = tuple(state_keys)
        self.action_keys = tuple(action_keys)
        self.max_state_dim = int(max_state_dim)
        self.max_action_dim = int(max_action_dim)
        self.normalization_type = normalization_type
        self.use_percentiles = use_percentiles
        self.clip_outliers = clip_outliers
        self.mask_padded_action_dims = mask_padded_action_dims
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action
        self.state_sin_cos_keys = frozenset(state_sin_cos_keys or ())
        self.state_mean_std_keys = frozenset(state_mean_std_keys or ())
        self.action_mean_std_keys = frozenset(action_mean_std_keys or ())
        self.action_configs = tuple(action_configs) if action_configs is not None else (None,) * len(self.action_keys)

    def encode_state(self, state_groups: Mapping[str, np.ndarray]) -> np.ndarray:
        """Normalize named state groups, concatenate, and zero-pad to ``(1, T, max_state_dim)``.

        Returns:
            Normalized, zero-padded float32 state tensor.
        """
        encoded_parts: list[np.ndarray] = []
        for key in self.state_keys:
            raw = np.asarray(state_groups[key], dtype=np.float32)
            if raw.ndim == 1:
                raw = raw[None, :]
            if self.apply_sincos_state_encoding and key in self.state_sin_cos_keys:
                encoded_parts.append(np.concatenate([np.sin(raw), np.cos(raw)], axis=-1))
                continue
            stats = self.state_stats.get(key) or self.state_stats.get(key.split(".", 1)[-1])
            mode = "mean_std" if key in self.state_mean_std_keys else self.normalization_type
            normed = _normalize_array(
                raw,
                stats,
                mode=mode,
                use_percentiles=self.use_percentiles,
                clip_outliers=self.clip_outliers,
            )
            encoded_parts.append(normed)

        joined = np.concatenate(encoded_parts, axis=-1) if encoded_parts else np.zeros((1, 0), dtype=np.float32)
        horizon, width = joined.shape
        padded = np.zeros((1, horizon, self.max_state_dim), dtype=np.float32)
        padded[0, :, :width] = joined
        return padded

    def action_dim_mask(self, action_horizon: int) -> np.ndarray:
        """Return ``(1, action_horizon, max_action_dim)`` float32 mask for active action dimensions."""
        mask = np.ones((1, action_horizon, self.max_action_dim), dtype=np.float32)
        if not self.mask_padded_action_dims:
            return mask
        active_dim = 0
        for key in self.action_keys:
            stats = self.action_stats.get(key) or self.action_stats.get(key.split(".", 1)[-1])
            active_dim += _stat_dim(stats)
        if 0 < active_dim < self.max_action_dim:
            mask[:, :, active_dim:] = 0.0
        return mask

    def decode_action(
        self,
        normalized_actions: np.ndarray,
        state_groups: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Slice, unnormalize, and optionally convert RELATIVE->ABSOLUTE predictions.

        Returns:
            Mapping of action group name to float32 array of shape ``(1, H, group_dim)``.
        """
        arr = np.asarray(normalized_actions, dtype=np.float32)
        if arr.ndim == _RANK_2:
            arr = arr[None, :, :]
        decoded: dict[str, np.ndarray] = {}
        cursor = 0
        for key, act_cfg in zip(self.action_keys, self.action_configs, strict=True):
            stats = self.action_stats.get(key) or self.action_stats.get(key.split(".", 1)[-1])
            width = _stat_dim(stats)
            chunk = arr[:, :, cursor : cursor + width]
            cursor += width
            mode = "mean_std" if key in self.action_mean_std_keys else self.normalization_type
            unnormed = _unnormalize_array(
                chunk,
                stats,
                mode=mode,
                use_percentiles=self.use_percentiles,
            )
            if self.use_relative_action and act_cfg is not None and act_cfg.get("rep") == "RELATIVE":
                unnormed = _relative_to_absolute(unnormed, key=key, act_cfg=act_cfg, state_groups=state_groups)
            decoded[key] = unnormed.astype(np.float32)
        return decoded


def _relative_to_absolute(
    action: np.ndarray,
    *,
    key: str,
    act_cfg: Mapping[str, Any],
    state_groups: Mapping[str, np.ndarray] | None,
) -> np.ndarray:
    if state_groups is None:
        msg = f"State groups required to convert relative action {key!r} to absolute."
        raise ValueError(msg)
    state_key = act_cfg.get("state_key") or key
    if state_key not in state_groups:
        msg = f"Reference state key {state_key!r} not found for relative action {key!r}."
        raise KeyError(msg)
    ref_raw = np.asarray(state_groups[state_key], dtype=np.float64)
    ref_vec = ref_raw.reshape(-1, ref_raw.shape[-1])[-1]
    action_type = str(act_cfg.get("type", "NON_EEF"))
    action_format = str(act_cfg.get("format", "DEFAULT"))

    if action_type == "NON_EEF":
        return action.astype(np.float64) + ref_vec[None, None, :]

    action_f64 = action.astype(np.float64)
    batch_out = []
    for batch_idx in range(action_f64.shape[0]):
        ref_mat = _pose_to_homogeneous(ref_vec, action_format)
        sample = action_f64[batch_idx]
        abs_steps = []
        for step_idx in range(sample.shape[0]):
            rel_mat = _pose_to_homogeneous(sample[step_idx], action_format)
            abs_steps.append(_homogeneous_to_pose(ref_mat @ rel_mat, action_format))
        batch_out.append(np.stack(abs_steps, axis=0))
    return np.stack(batch_out, axis=0)


def _pose_to_homogeneous(vec: np.ndarray, action_format: str) -> np.ndarray:
    mat = np.eye(_HOMO_DIM, dtype=np.float64)
    if action_format == "XYZ_ROT6D" and vec.shape[0] == _XYZ_ROT6D_DIM:
        mat[:3, 3] = vec[:3]
        c1 = vec[3:6].copy()
        c1 /= max(float(np.linalg.norm(c1)), _ROT_EPS)
        c2 = vec[6:9] - np.dot(c1, vec[6:9]) * c1
        c2 /= max(float(np.linalg.norm(c2)), _ROT_EPS)
        c3 = np.cross(c1, c2)
        mat[:3, :3] = np.stack([c1, c2, c3], axis=1)
        return mat
    if vec.shape[0] == _XYZ_ROTVEC_DIM:
        mat[:3, 3] = vec[:3]
        mat[:3, :3] = _rotvec_to_matrix(vec[3:6])
        return mat
    msg = f"Unsupported relative EEF action format {action_format!r} with shape {vec.shape}."
    raise ValueError(msg)


def _homogeneous_to_pose(mat: np.ndarray, action_format: str) -> np.ndarray:
    xyz = mat[:3, 3]
    rot = mat[:3, :3]
    if action_format == "XYZ_ROT6D":
        return np.concatenate([xyz, rot[:, 0], rot[:, 1]], axis=0)
    if action_format == "XYZ_ROTVEC":
        return np.concatenate([xyz, _matrix_to_rotvec(rot)], axis=0)
    msg = f"Unsupported EEF output format {action_format!r}."
    raise ValueError(msg)


def _rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < _ROT_EPS:
        return np.eye(_ROT_MAT_DIM, dtype=np.float64)
    axis = rotvec / angle
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(_ROT_MAT_DIM, dtype=np.float64) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _matrix_to_rotvec(rot: np.ndarray) -> np.ndarray:
    trace_val = max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) * 0.5))
    angle = math.acos(trace_val)
    if angle < _ROT_EPS:
        return np.zeros(_ROT_MAT_DIM, dtype=np.float64)
    vec = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]], dtype=np.float64)
    return vec * (angle / (2.0 * math.sin(angle)))


def _stat_dim(stats: Mapping[str, list[float]] | None) -> int:
    if not stats:
        return 1
    for field in ("mean", "min", "max", "q01", "q99"):
        values = stats.get(field)
        if values:
            return len(values)
    return 1


def _normalize_array(
    values: np.ndarray,
    stats: Mapping[str, list[float]] | None,
    *,
    mode: str,
    use_percentiles: bool,
    clip_outliers: bool,
) -> np.ndarray:
    if not stats:
        return values.astype(np.float32)
    if mode == "mean_std" and "mean" in stats and "std" in stats:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        safe_std = np.where(np.abs(std) < _STAT_EPS, 1.0, std)
        return (values - mean) / safe_std

    lo_key, hi_key = ("q01", "q99") if use_percentiles and "q01" in stats and "q99" in stats else ("min", "max")
    if lo_key not in stats or hi_key not in stats:
        return values.astype(np.float32)
    lo = np.asarray(stats[lo_key], dtype=np.float32)
    hi = np.asarray(stats[hi_key], dtype=np.float32)
    span = hi - lo
    safe_span = np.where(np.abs(span) < _STAT_EPS, 1.0, span)
    normed = np.where(np.abs(span) < _STAT_EPS, 0.0, 2.0 * (values - lo) / safe_span - 1.0)
    if clip_outliers:
        normed = np.clip(normed, -1.0, 1.0)
    return normed.astype(np.float32)


def _unnormalize_array(
    values: np.ndarray,
    stats: Mapping[str, list[float]] | None,
    *,
    mode: str,
    use_percentiles: bool,
) -> np.ndarray:
    if not stats:
        return values.astype(np.float32)
    if mode == "mean_std" and "mean" in stats and "std" in stats:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        return values * std + mean

    lo_key, hi_key = ("q01", "q99") if use_percentiles and "q01" in stats and "q99" in stats else ("min", "max")
    if lo_key not in stats or hi_key not in stats:
        return values.astype(np.float32)
    lo = np.asarray(stats[lo_key], dtype=np.float32)
    hi = np.asarray(stats[hi_key], dtype=np.float32)
    return ((values + 1.0) * 0.5) * (hi - lo) + lo


__all__ = [
    "COG_PLACEHOLDER_TOKEN_ID",
    "DEFAULT_IMAGE_MEAN",
    "DEFAULT_IMAGE_STD",
    "PromptTemplateSpec",
    "StateActionCodecNP",
    "TensorImageSpecNP",
    "compute_deepstack_np",
    "compute_rope_index_np",
    "compute_text_cu_seqlens_np",
    "compute_token_compression_np",
    "compute_vision_layout_np",
    "encode_instruction_tokens",
    "extend_for_cog_tokens_np",
    "formalize_language_text",
    "preprocess_image_frame",
    "resize_preserve_aspect_area_then_crop",
]
