# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch-free Physical AI Runtime adapter for RLDX packages.

Supports two execution tiers from one ``.rldx`` Runtime package format:

- **Tier 3 (in-process OpenVINO, ``format == "openvino"``)**: Compiles ``backbone.xml``,
  optional ``memory.xml``, ``state_encoder.xml``, and ``action_step.xml`` directly in-process
  with ``openvino``, ``numpy``, ``Pillow``, and ``tokenizers`` — **zero PyTorch, zero RLDX,
  zero worker subprocess**.
- **Tier 2 (isolated worker, ``format == "native"``)**: Launches ``_worker/infer.py`` inside
  the pinned Python 3.10 ``RLWRLD/RLDX-1`` environment via ``physicalai.isolate`` (or a
  user-supplied ``interpreter``) and exchanges observations/actions over the pickle-free
  binary protocol (``_worker/protocol.py``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess  # noqa: S404  # Fixed worker argv; shell=False.  # nosec B404
import threading
import weakref
from collections import deque
from collections.abc import Mapping, Sequence
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Self, cast

import numpy as np
from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.callbacks.base import Callback

from ._worker import protocol
from .environments import FORMAT_NATIVE, FORMAT_OPENVINO, infer_worker_resource, native_isolate_environment
from .ov_preprocessing import (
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
)
from .package import ARTIFACT_SUFFIX, BACKEND, IoSpec, load_descriptor

if TYPE_CHECKING:
    from physicalai.inference.model import InferenceModel

logger = logging.getLogger(__name__)

_CLOSE_TIMEOUT_SECONDS = 30.0
_CACHE_ENV = "PHYSICALAI_RLDX_CACHE"
_IMAGE_CHANNELS = frozenset({1, 3, 4})
_NDIM_2 = 2
_NDIM_3 = 3
_NDIM_4 = 4
_MEM_SHAPE_LEN = 2
_BACKBONE_INPUTS_TWO = 2
_BACKBONE_INPUTS_THREE = 3


@adapter_registry.register(BACKEND, extensions=(ARTIFACT_SUFFIX,))
class RLDXRuntimeAdapter(RuntimeAdapter):
    """Load and execute native (Tier 2) or OpenVINO (Tier 3) RLDX Runtime packages."""

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        seed: int | None = None,
        cache_dir: str | Path | None = None,
        n_action_steps: int | None = None,
        runtime_profile: str | None = None,
        **kwargs: Any,  # noqa: ANN401  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the RLDX Runtime adapter.

        Args:
            device: Target device (``"auto"``, ``"CPU"``, ``"GPU"``, ``"NPU"`` for OpenVINO;
                ``"auto"``, ``"cuda:0"``, ``"cpu"`` for native).
            interpreter: Optional user-managed Python 3.10 interpreter for native Tier 2 packages.
            seed: Optional deterministic RNG seed for flow-matching initial noise.
            cache_dir: Optional writable directory for OpenVINO compiled-model caching.
            n_action_steps: Optional override for action chunk trimming length.
            runtime_profile: Optional RLDX native runtime profile (``"eager"`` or ``"compile"``).
            **kwargs: Additional Runtime options forwarded to :class:`RuntimeAdapter`.
        """
        super().__init__(device=device, **kwargs)
        self._interpreter = Path(interpreter).expanduser() if interpreter is not None else None
        self._seed = seed
        self._cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self._n_action_steps_override = n_action_steps
        self._runtime_profile = runtime_profile

        self._calls = 0
        self._io: IoSpec | None = None
        self._n_action_steps: int | None = None
        self._native_worker: _NativeWorkerClient | None = None
        self._ov_executor: _OpenVINOExecutor | None = None
        self.descriptor: dict[str, Any] | None = None
        self.model_info: dict[str, Any] | None = None

    def default_device(self) -> str:  # noqa: PLR6301
        """Let the active backend choose its optimal default device.

        Returns:
            ``"auto"``.
        """
        return "auto"

    def load(self, model_path: Path | str) -> None:
        """Load either a Tier 3 OpenVINO or Tier 2 native RLDX Runtime artifact.

        Raises:
            ValueError: If the package descriptor specifies an unsupported format.
        """
        artifact = Path(model_path).expanduser().resolve(strict=True)
        descriptor = load_descriptor(artifact)
        io = IoSpec.from_dict(descriptor["io"])
        fmt = descriptor["format"]
        model_dir = (artifact / descriptor["model_dir"]).resolve(strict=True)
        n_steps = self._n_action_steps_override
        if n_steps is None and descriptor.get("n_action_steps") is not None:
            n_steps = int(descriptor["n_action_steps"])

        self.close()

        if fmt == FORMAT_OPENVINO:
            ov_device = "CPU" if self.device.strip().lower() == "auto" else self.device.strip()
            cache_dir = self._resolve_ov_cache(artifact)
            executor = _OpenVINOExecutor(
                model_dir=model_dir,
                io=io,
                embodiment_tag=str(descriptor["embodiment_tag"]),
                device=ov_device,
                cache_dir=cache_dir,
            )
            self._ov_executor = executor
            self.model_info = executor.model_info
        elif fmt == FORMAT_NATIVE:
            worker, info = self._start_and_load_native_worker(
                model_dir=model_dir,
                embodiment_tag=str(descriptor["embodiment_tag"]),
            )
            self._native_worker = worker
            self.model_info = info
        else:
            msg = f"Unsupported RLDX package format: {fmt!r}."
            raise ValueError(msg)

        self._io = io
        self._n_action_steps = n_steps
        self.descriptor = descriptor
        self._calls = 0

    def _start_and_load_native_worker(
        self,
        *,
        model_dir: Path,
        embodiment_tag: str,
    ) -> tuple[_NativeWorkerClient, dict[str, Any]]:
        worker = _NativeWorkerClient.start(interpreter=self._interpreter)
        try:
            hello = worker.request({"op": "hello"})
            _require_worker_ok(hello, "RLDX native worker handshake failed")
            load_req: dict[str, Any] = {
                "op": "load",
                "path": str(model_dir),
                "embodiment_tag": embodiment_tag,
                "device": self.device,
            }
            if self._runtime_profile is not None:
                load_req["runtime_profile"] = self._runtime_profile
            info = worker.request(load_req)
            _require_worker_ok(info, "RLDX native worker load failed")
        except BaseException:
            worker.close()
            raise
        return worker, info

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Predict one action chunk from a structured Runtime observation.

        Returns:
            ``{"action": array}`` of shape ``(1, horizon, action_dim)`` as ``float32``.

        Raises:
            RuntimeError: If :meth:`load` has not been called.
        """
        if self._io is None or (self._ov_executor is None and self._native_worker is None):
            msg = "RLDX model not loaded. Call load() first."
            raise RuntimeError(msg)

        call_seed = None if self._seed is None else self._seed + self._calls
        self._calls += 1

        if self._ov_executor is not None:
            actions_dict = self._ov_executor.predict(inputs, seed=call_seed)
        else:
            assert self._native_worker is not None  # noqa: S101
            video_length = int((self.model_info or {}).get("video_length", 1))
            state_horizon = int((self.model_info or {}).get("state_horizon", 1))
            observation = to_rldx_observation(
                inputs,
                self._io,
                video_length=video_length,
                state_horizon=state_horizon,
            )
            request: dict[str, Any] = {"op": "predict", "observation": observation}
            if call_seed is not None:
                request["seed"] = call_seed
            response = self._native_worker.request(request)
            if not response.get("ok"):
                msg = f"RLDX native worker predict failed ({response.get('error')}): {response.get('message')}"
                raise RuntimeError(msg)
            actions_dict = response["actions"]

        flat = flatten_rldx_actions(actions_dict, self._io)
        if self._n_action_steps is not None:
            flat = flat[:, : self._n_action_steps, :]
        return {"action": np.ascontiguousarray(flat, dtype=np.float32)}

    def reset(self) -> None:
        """Reset episode state (memory carry, video frame buffer, RNG call counter)."""
        self._calls = 0
        if self._ov_executor is not None:
            self._ov_executor.reset()
        if self._native_worker is not None:
            response = self._native_worker.request({"op": "reset"})
            _require_worker_ok(response, "RLDX native worker reset failed")

    def close(self) -> None:
        """Release worker subprocesses and compiled runtime state."""
        if self._native_worker is not None:
            self._native_worker.close()
            self._native_worker = None
        self._ov_executor = None
        self._io = None
        self._n_action_steps = None

    def __enter__(self) -> Self:
        """Return *self* when entering a context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the adapter when leaving a context manager."""
        self.close()

    @property
    def input_names(self) -> list[str]:
        """Empty list so Runtime forwards the structured observation mapping untouched.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._io is None:
            msg = "RLDX model not loaded. Call load() first."
            raise RuntimeError(msg)
        return []

    @property
    def output_names(self) -> list[str]:
        """Output name exposed to Physical AI Runtime.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._io is None:
            msg = "RLDX model not loaded. Call load() first."
            raise RuntimeError(msg)
        return ["action"]

    def _resolve_ov_cache(self, artifact: Path) -> Path | None:
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            return self._cache_dir
        configured = os.environ.get(_CACHE_ENV)
        if not configured:
            return None
        digest = hashlib.sha256(str(artifact).encode("utf-8")).hexdigest()[:16]
        target = Path(configured).expanduser().resolve() / "ov_cache" / digest
        target.mkdir(parents=True, exist_ok=True)
        return target


class RLDXResetCallback(Callback):
    """Forward Physical AI Runtime episode reset and close hooks to :class:`RLDXRuntimeAdapter`."""

    def __init__(self) -> None:
        """Initialize an unbound callback."""
        self._adapter: RLDXRuntimeAdapter | None = None

    def on_load(self, model: InferenceModel) -> None:
        """Bind to the loaded RLDX adapter.

        Raises:
            TypeError: If attached to a non-RLDX backend or adapter.
        """
        if model.backend != BACKEND or not isinstance(model.adapter, RLDXRuntimeAdapter):
            msg = "RLDXResetCallback requires the rldx Runtime adapter."
            raise TypeError(msg)
        self._adapter = model.adapter

    def on_reset(self) -> None:
        """Forward episode reset."""
        if self._adapter is not None:
            self._adapter.reset()

    def on_close(self) -> None:
        """Stop any Tier 2 worker when Runtime closes the model."""
        if self._adapter is not None:
            self._adapter.close()


class _OpenVINOExecutor:
    """Tier 3 in-process torch-free OpenVINO executor for multi-part RLDX IR bundles."""

    def __init__(
        self,
        *,
        model_dir: Path,
        io: IoSpec,
        embodiment_tag: str,
        device: str,
        cache_dir: Path | None,
    ) -> None:
        import openvino as ov  # noqa: PLC0415

        self._model_dir = model_dir
        self._io = io
        self._device = device

        meta = json.loads((model_dir / "export_metadata.json").read_text(encoding="utf-8"))
        self._meta = meta

        core = ov.Core()
        if cache_dir is not None:
            core.set_property({"CACHE_DIR": str(cache_dir)})

        self._backbone = core.compile_model(str(model_dir / "backbone.xml"), device)
        self._state_encoder = core.compile_model(str(model_dir / "state_encoder.xml"), device)
        self._action_step = core.compile_model(str(model_dir / "action_step.xml"), device)
        memory_xml = model_dir / "memory.xml"
        self._memory = core.compile_model(str(memory_xml), device) if memory_xml.is_file() else None

        self._action_horizon = int(meta["action_horizon"])
        self._max_action_dim = int(meta["max_action_dim"])
        self._max_state_dim = int(meta.get("max_state_dim", 64))
        self._n_cog_tokens = int(meta.get("n_cog_tokens", 64))
        self._num_steps = int(meta.get("num_inference_timesteps", 4))
        self._embodiment_id = np.array([int(meta.get("embodiment_id", 0))], dtype=np.int64)

        image_meta = meta.get("image", {})
        self._image_max_area = int(image_meta.get("max_area", 256**2))
        self._image_resize_m = int(image_meta.get("resize_m", 32))
        self._image_crop_fraction = image_meta.get("crop_fraction")
        self._video_length = int(image_meta.get("video_length", 1))
        self._tensor_image = TensorImageSpecNP(
            patch_size=int(image_meta.get("patch_size", 16)),
            temporal_patch_size=int(image_meta.get("temporal_patch_size", 2)),
            merge_size=int(image_meta.get("merge_size", 2)),
            rescale_factor=float(image_meta.get("rescale_factor", 1.0 / 255.0)),
            image_mean=tuple(float(v) for v in image_meta.get("image_mean", (0.5, 0.5, 0.5))),
            image_std=tuple(float(v) for v in image_meta.get("image_std", (0.5, 0.5, 0.5))),
        )

        self._prompt_template = (
            PromptTemplateSpec.from_dict(meta["prompt_template"]) if "prompt_template" in meta else None
        )
        self._backbone_spec = meta.get("backbone_input_spec", {})
        tokenizer_candidate = model_dir / "tokenizer.json"
        self._tokenizer_path = tokenizer_candidate if tokenizer_candidate.is_file() else None

        stats_path = model_dir / "statistics.json"
        tag_stats: Mapping[str, Any] = {}
        if stats_path.is_file():
            all_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            tag_stats = all_stats.get(embodiment_tag) or all_stats.get(embodiment_tag.lower()) or {}

        self._formalize_language = bool(meta.get("formalize_language", True))
        self._codec = StateActionCodecNP(
            state_stats=tag_stats.get("state", {}),
            action_stats=tag_stats.get("action", {}),
            state_keys=list(io.state.keys()),
            action_keys=list(io.action.keys()),
            max_state_dim=self._max_state_dim,
            max_action_dim=self._max_action_dim,
            normalization_type=str(meta.get("normalization_type", "min_max")),
            use_percentiles=bool(meta.get("use_percentiles", False)),
            clip_outliers=bool(meta.get("clip_outliers", True)),
            mask_padded_action_dims=bool(meta.get("mask_padded_action_dims", True)),
            apply_sincos_state_encoding=bool(meta.get("apply_sincos_state_encoding", False)),
            use_relative_action=bool(meta.get("use_relative_action", False)),
            state_sin_cos_keys=list(meta.get("state_sin_cos_keys") or ()),
            state_mean_std_keys=list(meta.get("state_mean_std_keys") or ()),
            action_mean_std_keys=list(meta.get("action_mean_std_keys") or ()),
            action_configs=meta.get("action_configs"),
        )
        self._action_dim_mask = self._codec.action_dim_mask(self._action_horizon)

        memory_shape_raw = meta.get("memory_shape")
        self._memory_shape = (
            (int(memory_shape_raw[0]), int(memory_shape_raw[1]))
            if self._memory is not None
            and isinstance(memory_shape_raw, list)
            and len(memory_shape_raw) == _MEM_SHAPE_LEN
            else None
        )
        self._memory_carry: np.ndarray | None = None
        self._frame_buffers: dict[str, deque[np.ndarray]] = {
            video_key: deque(maxlen=self._video_length) for video_key in io.cameras
        }

        self.model_info: dict[str, Any] = {
            "format": FORMAT_OPENVINO,
            "device": device,
            "parts": list(meta.get("parts", [])),
            "quantize": meta.get("quantize"),
            "has_memory": self._memory is not None,
            "action_horizon": self._action_horizon,
            "video_length": self._video_length,
            "verification": meta.get("verification"),
        }

    def reset(self) -> None:
        """Clear recurrent memory carry and temporal frame buffers."""
        self._memory_carry = None
        for buf in self._frame_buffers.values():
            buf.clear()

    def predict(self, inputs: Mapping[str, Any], *, seed: int | None = None) -> dict[str, np.ndarray]:  # noqa: PLR0914
        """Run end-to-end pure-NumPy + OpenVINO IR inference for one observation.

        Returns:
            Decoded action group arrays keyed by RLDX action modality key.
        """
        # 1. Image preprocessing & temporal frame ring buffer
        camera_frames = _extract_camera_frames(inputs, self._io)
        ordered_frames: list[np.ndarray] = []
        grid_rows: list[np.ndarray] = []
        for video_key in self._io.cameras:
            processed = preprocess_image_frame(
                camera_frames[video_key],
                max_area=self._image_max_area,
                align_m=self._image_resize_m,
                crop_fraction=self._image_crop_fraction,
            )
            buf = self._frame_buffers[video_key]
            if not buf:
                for _ in range(self._video_length):
                    buf.append(processed)
            else:
                buf.append(processed)
            frame_stack = np.stack(list(buf), axis=0)
            ordered_frames.append(frame_stack)

        # Interleave frames in RLDX order: frame_0[view_0..view_V], frame_1[view_0..view_V], ...
        patch_chunks: list[np.ndarray] = []
        for frame_idx in range(self._video_length):
            for view_stack in ordered_frames:
                frame = view_stack[frame_idx : frame_idx + 1]
                h, w = frame.shape[1], frame.shape[2]
                patch_chunks.append(self._tensor_image.patchify(frame))
                grid_rows.append(self._tensor_image.grid_thw(1, h, w))
        pixel_values = np.concatenate(patch_chunks, axis=0)
        image_grid_thw = np.concatenate(grid_rows, axis=0)

        # 2. Prompt tokenization & pure-NumPy Qwen3-VL host planning
        task_text = _extract_task(inputs)
        if self._formalize_language:
            task_text = formalize_language_text(task_text)
        backbone_feed = self._build_backbone_inputs(pixel_values, image_grid_thw, task_text)

        # 3. Backbone -> optional Memory -> State encoder
        backbone_features = _run_compiled(self._backbone, backbone_feed)[0]
        if self._memory is not None and self._memory_shape is not None:
            reset_flag = np.array([self._memory_carry is None], dtype=np.bool_)
            carry = (
                self._memory_carry
                if self._memory_carry is not None
                else np.zeros((1, *self._memory_shape), dtype=np.float32)
            )
            cond_features, next_carry = _run_compiled(self._memory, [backbone_features, carry, reset_flag])
            self._memory_carry = next_carry
        else:
            cond_features = backbone_features

        state_groups = _extract_state_groups(inputs, self._io)
        state_tensor = self._codec.encode_state(state_groups)
        vl_embeds, state_features = _run_compiled(
            self._state_encoder,
            [cond_features, state_tensor, self._embodiment_id],
        )

        # 4. Flow-matching Euler denoising loop in pure NumPy
        rng = np.random.default_rng(seed)
        actions = rng.standard_normal((1, self._action_horizon, self._max_action_dim)).astype(np.float32)
        actions *= self._action_dim_mask
        dt = 1.0 / float(self._num_steps)

        for step_idx in range(self._num_steps):
            t_val = step_idx / float(self._num_steps)
            t_scalar = np.full((1,), t_val, dtype=np.float32)
            t_tok = np.full((1, self._action_horizon), t_val, dtype=np.float32)
            velocity = _run_compiled(
                self._action_step,
                [
                    actions,
                    t_scalar,
                    t_tok,
                    vl_embeds,
                    state_features,
                    self._embodiment_id,
                    self._action_dim_mask,
                ],
            )[0]
            actions = (actions + dt * velocity) * self._action_dim_mask

        return self._codec.decode_action(actions, state_groups=state_groups)

    def _build_backbone_inputs(  # noqa: PLR0914
        self,
        pixel_values: np.ndarray,
        image_grid_thw: np.ndarray,
        task_text: str,
    ) -> list[np.ndarray]:
        n_inputs = len(self._backbone.inputs)
        if n_inputs == 1:
            return [pixel_values]

        if self._prompt_template is not None:
            input_ids, attention_mask = self._prompt_template.compose(task_text, self._tokenizer_path)
        else:
            pshape = self._backbone.inputs[1].get_partial_shape()
            expected_len = int(pshape[-1].get_length()) if pshape[-1].is_static else 12
            input_ids = np.zeros((1, expected_len), dtype=np.int64)
            attention_mask = np.ones((1, expected_len), dtype=np.int64)

        if n_inputs == _BACKBONE_INPUTS_TWO:
            return [pixel_values, input_ids]
        if n_inputs == _BACKBONE_INPUTS_THREE:
            return [pixel_values, input_ids, attention_mask]

        spatial_merge = int(self._backbone_spec.get("spatial_merge_size", self._tensor_image.merge_size))
        vision_max_seqlen = int(self._backbone_spec.get("vision_max_seqlen", 256))
        image_token_id = int(
            self._backbone_spec.get(
                "image_token_id",
                self._prompt_template.image_token_id if self._prompt_template is not None else 151655,
            ),
        )
        vision_start_id = int(
            self._backbone_spec.get(
                "vision_start_token_id",
                self._prompt_template.vision_start_token_id if self._prompt_template is not None else 151652,
            ),
        )

        vision_layout = compute_vision_layout_np(image_grid_thw, spatial_merge, max_seqlen=vision_max_seqlen)
        ext_ids, ext_mask = extend_for_cog_tokens_np(input_ids, attention_mask, self._n_cog_tokens)
        position_ids = compute_rope_index_np(
            ext_ids,
            image_grid_thw,
            ext_mask,
            spatial_merge_size=spatial_merge,
            image_token_id=image_token_id,
            vision_start_token_id=vision_start_id,
        )
        comp_plan, comp_mask = compute_token_compression_np(
            input_ids,
            attention_mask,
            self._n_cog_tokens,
            vision_start_id,
            num_views=len(self._io.cameras),
        )
        visual_rows = compute_deepstack_np(input_ids, self._n_cog_tokens, image_token_id)
        cu_before = compute_text_cu_seqlens_np(ext_mask)
        cu_after = compute_text_cu_seqlens_np(comp_mask)

        ordered = [
            pixel_values,
            input_ids,
            attention_mask,
            position_ids,
            vision_layout["rotary_position_ids"],
            vision_layout["merge_index"],
            vision_layout["cu_seqlens"],
            comp_plan["gather_index"],
            comp_plan["pad_mask"],
            comp_plan["motion_slot"],
            comp_plan["begin"],
            comp_plan["end"],
            comp_plan["compress"],
            comp_mask,
            visual_rows,
            cu_before,
            cu_after,
        ]
        return ordered[:n_inputs]


def _require_worker_ok(reply: Mapping[str, Any], prefix: str) -> None:
    if not reply.get("ok"):
        msg = f"{prefix} ({reply.get('error')}): {reply.get('message')}"
        raise RuntimeError(msg)


def _run_compiled(compiled_model: Any, inputs: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:  # noqa: ANN401
    prepared: list[np.ndarray] = []
    for value, port in zip(inputs, compiled_model.inputs, strict=True):
        arr = np.ascontiguousarray(value)
        expected_dtype = port.get_element_type().to_dtype()
        if arr.dtype != expected_dtype:
            arr = arr.astype(expected_dtype, copy=False)
        prepared.append(arr)
    results = compiled_model(prepared)
    return tuple(np.array(results[output], copy=True) for output in compiled_model.outputs)


class _NativeWorkerClient:
    """Manage one isolated Tier 2 native RLDX inference worker subprocess."""

    def __init__(
        self,
        process: isolate.Session | subprocess.Popen[bytes],
        exit_stack: contextlib.ExitStack,
    ) -> None:
        self._process = process
        self._exit_stack = exit_stack
        self._lock = threading.Lock()
        self._closed = False
        self._finalizer = weakref.finalize(self, _terminate_process, process, exit_stack)

    @classmethod
    def start(cls, *, interpreter: Path | None = None) -> _NativeWorkerClient:
        """Launch ``_worker/infer.py`` in the managed isolate env or user interpreter.

        Returns:
            Connected :class:`_NativeWorkerClient`.
        """
        exit_stack = contextlib.ExitStack()
        try:
            entrypoint = infer_worker_resource()
            if interpreter is None:
                prepared = isolate.prepare(native_isolate_environment())
                session = isolate.start(
                    prepared,
                    entrypoint=entrypoint,
                    args=(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                )
                return cls(session, exit_stack)
            worker_path = exit_stack.enter_context(resources.as_file(entrypoint))
            proc = subprocess.Popen(  # noqa: S603  # nosec B603
                [str(interpreter), str(worker_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                shell=False,
            )
            return cls(proc, exit_stack)
        except BaseException:
            exit_stack.close()
            raise

    def request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Send one binary-framed request and wait for the worker's reply.

        Returns:
            Decoded reply message dictionary.

        Raises:
            RuntimeError: If the worker is closed, pipes are missing, or the worker exits early.
        """
        with self._lock:
            if self._closed:
                msg = "RLDX native worker is already closed."
                raise RuntimeError(msg)
            stdin = self._process.stdin
            stdout = self._process.stdout
            if stdin is None or stdout is None:
                msg = "RLDX native worker pipes are unavailable."
                raise RuntimeError(msg)
            protocol.write_frame(cast("BinaryIO", stdin), message)
            reply = protocol.read_frame(cast("BinaryIO", stdout))
            if reply is None:
                msg = "RLDX native worker exited unexpectedly while handling a request."
                raise RuntimeError(msg)
            return reply

    def close(self) -> None:
        """Politely shut down the worker process."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                if self._process.stdin is not None and self._process.poll() is None:
                    protocol.write_frame(cast("BinaryIO", self._process.stdin), {"op": "close"})
                    if self._process.stdout is not None:
                        protocol.read_frame(cast("BinaryIO", self._process.stdout))
            self._finalizer()


def _terminate_process(
    process: isolate.Session | subprocess.Popen[bytes],
    exit_stack: contextlib.ExitStack,
) -> None:
    try:
        if process.poll() is None:
            with contextlib.suppress(OSError):
                process.terminate()
            try:
                process.wait(timeout=_CLOSE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.kill()
                with contextlib.suppress(Exception):
                    process.wait(timeout=5.0)
        if isinstance(process, isolate.Session):
            with contextlib.suppress(Exception):
                process.close()
        else:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    with contextlib.suppress(Exception):
                        stream.close()
    finally:
        exit_stack.close()


def to_rldx_observation(
    inputs: Mapping[str, Any],
    io: IoSpec,
    *,
    video_length: int = 1,
    state_horizon: int = 1,
) -> dict[str, Any]:
    """Convert a structured Physical AI Runtime observation into an RLDX wire observation dict.

    Returns:
        ``{"video": {...}, "state": {...}, "language": {...}}`` (plus optional physics groups)
        matching ``rldx.serving.schema.RawObservation``.
    """
    camera_frames = _extract_camera_frames(inputs, io)
    video: dict[str, np.ndarray] = {}
    for video_key in io.cameras:
        frame = _to_uint8_hwc(camera_frames[video_key])
        stacked = np.repeat(frame[None, None, ...], video_length, axis=1)
        video[video_key] = np.ascontiguousarray(stacked, dtype=np.uint8)

    state_groups = _extract_state_groups(inputs, io)
    state: dict[str, np.ndarray] = {}
    for state_key, arr in state_groups.items():
        vec = np.asarray(arr, dtype=np.float32)
        if vec.ndim == 1:
            vec = np.repeat(vec[None, None, :], state_horizon, axis=1)
        elif vec.ndim == _NDIM_2:
            vec = vec[None, ...]
        state[state_key] = np.ascontiguousarray(vec, dtype=np.float32)

    task = _extract_task(inputs)
    observation: dict[str, Any] = {
        "video": video,
        "state": state,
        "language": {io.language_key: [[task]]},
    }
    if io.physics:
        for group_name, slices in io.physics.items():
            raw_group = inputs.get(group_name)
            if raw_group is None:
                continue
            if isinstance(raw_group, Mapping):
                observation[group_name] = {
                    sub_key: np.ascontiguousarray(np.atleast_3d(np.asarray(raw_group[sub_key], dtype=np.float32)))
                    for sub_key in slices
                    if sub_key in raw_group
                }
            else:
                flat = np.asarray(raw_group, dtype=np.float32).reshape(1, 1, -1)
                observation[group_name] = {
                    sub_key: np.ascontiguousarray(flat[:, :, start:end]) for sub_key, (start, end) in slices.items()
                }
    return observation


def flatten_rldx_actions(actions: Mapping[str, np.ndarray], io: IoSpec) -> np.ndarray:
    """Assemble RLDX named action groups into one ``(B, H, action_dim)`` float32 array.

    Returns:
        Flat float32 array of shape ``(batch, horizon, io.action_dim)``.

    Raises:
        KeyError: If *actions* is missing an action group declared in *io*.
    """
    first = next(iter(actions.values()))
    arr0 = np.asarray(first, dtype=np.float32)
    if arr0.ndim == _NDIM_2:
        batch, horizon = 1, arr0.shape[0]
    else:
        batch, horizon = arr0.shape[0], arr0.shape[1]

    out = np.zeros((batch, horizon, io.action_dim), dtype=np.float32)
    for key, (start, end) in io.action.items():
        if key not in actions:
            msg = f"RLDX action output is missing expected key {key!r} (got {sorted(actions)})."
            raise KeyError(msg)
        part = np.asarray(actions[key], dtype=np.float32)
        if part.ndim == _NDIM_2:
            part = part[None, :, :]
        out[:, :, start:end] = part
    return out


def _extract_camera_frames(inputs: Mapping[str, Any], io: IoSpec) -> dict[str, np.ndarray]:
    images_map = inputs.get("images")
    frames: dict[str, np.ndarray] = {}
    for video_key, camera_name in io.cameras.items():
        value: Any = None
        if isinstance(images_map, Mapping) and camera_name in images_map:
            value = images_map[camera_name]
        elif f"images.{camera_name}" in inputs:
            value = inputs[f"images.{camera_name}"]
        elif f"observation.images.{camera_name}" in inputs:
            value = inputs[f"observation.images.{camera_name}"]
        elif video_key in inputs:
            value = inputs[video_key]
        elif len(io.cameras) == 1 and "image" in inputs:
            value = inputs["image"]
        if value is None:
            msg = f"Missing camera {camera_name!r} (RLDX key {video_key!r}) in Runtime observation."
            raise KeyError(msg)
        frames[video_key] = np.asarray(value)
    return frames


def _extract_state_groups(inputs: Mapping[str, Any], io: IoSpec) -> dict[str, np.ndarray]:
    raw_state = inputs.get("state")
    if raw_state is None:
        raw_state = inputs.get("observation.state")
    if raw_state is None:
        msg = "Missing 'state' in Runtime observation."
        raise KeyError(msg)
    if isinstance(raw_state, Mapping):
        return {key: np.asarray(raw_state[key], dtype=np.float32) for key in io.state}
    flat = np.asarray(raw_state, dtype=np.float32)
    if flat.ndim == 1:
        return {key: flat[start:end] for key, (start, end) in io.state.items()}
    return {key: flat[..., start:end] for key, (start, end) in io.state.items()}


def _extract_task(inputs: Mapping[str, Any]) -> str:
    task = inputs.get("task", "")
    if isinstance(task, np.ndarray):
        task = task.item() if task.ndim == 0 else task.tolist()
    if isinstance(task, (list, tuple)):
        task = task[0] if task else ""
    return str(task)


def _to_uint8_hwc(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == _NDIM_4:
        arr = arr[0]
    if arr.ndim == _NDIM_3 and arr.shape[0] in _IMAGE_CHANNELS and arr.shape[-1] not in _IMAGE_CHANNELS:
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(arr.max()) if arr.size else 0.0
        scaled = arr * 255.0 if max_val <= 1.0 + 1e-6 else arr
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return np.asarray(arr, dtype=np.uint8)


__all__ = [
    "RLDXResetCallback",
    "RLDXRuntimeAdapter",
    "flatten_rldx_actions",
    "to_rldx_observation",
]
