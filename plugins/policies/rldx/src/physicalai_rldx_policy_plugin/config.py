# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Typed training and OpenVINO export configuration for the RLDX policy plugin."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pathlib import Path

_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ALLOWED_QUANTIZE = frozenset({"fp16", "int8", "int4"})
_ALLOWED_DTYPE = frozenset({"float32", "bfloat16", "float16"})
_MIN_PROMPT_TOKENS = 8


@dataclass(frozen=True)
class RLDXTrainConfig:
    """Typed wrapper over upstream ``rldx/experiment/launch_train.py`` CLI flags.

    Attributes:
        dataset_paths: One or more LeRobot v2.1 dataset directories (each with ``meta/modality.json``).
        output_dir: Destination directory for checkpoints and logs.
        embodiment_tag: Embodiment tag registered in ``rldx.data.embodiment_tags.EmbodimentTag``.
        base_model_path: Hugging Face Hub repo ID or local checkpoint directory to fine-tune from.
        modality_config_path: Optional Python file registering the embodiment's modality config.
        video_length: Temporal frames per camera observation (``1`` for ``-IMG``, ``4`` for video).
        video_stride: Frame stride in action-step units.
        n_cog_tokens: Number of cognition tokens appended to the backbone.
        num_gpus: Number of GPUs used by ``launch_train.py`` / ``torchrun``.
        global_batch_size: Total batch size across GPUs per optimization step.
        learning_rate: Peak learning rate.
        max_steps: Total optimization steps.
        save_steps: Checkpoint save interval in steps.
        use_memory: Enable ``memory:on`` temporal memory module.
        memory_length: Temporal memory window length when ``use_memory=True``.
        memory_concat: Concatenate memory tokens when ``use_memory=True``.
        use_motion: Enable ``motion:on`` motion module inside the VLM backbone.
        motion_insert_layer: Vision encoder layer index where the motion module is inserted.
        physics_keys: Optional physics stream keys (enables ``physics:on`` when non-empty).
        physics_dims: Matching feature dimensions for ``physics_keys``.
        action_model_lora_rank: Optional LoRA rank for the MSAT action model.
        action_model_lora_alpha: LoRA alpha for the MSAT action model.
        backbone_lora_rank: Optional LoRA rank for the Qwen3-VL backbone.
        backbone_lora_alpha: LoRA alpha for the Qwen3-VL backbone.
        backbone_lora_num_layers: Number of top backbone layers to adapt (``-1`` for all).
        rtc_training_max_delay: Optional training-time Real-Time Chunking max delay.
        model_revision: Optional pinned Hugging Face revision for ``base_model_path``.
        extra_args: Additional raw ``launch_train.py`` CLI tokens appended verbatim.
    """

    dataset_paths: tuple[str, ...]
    output_dir: str
    embodiment_tag: str = "GENERAL_EMBODIMENT"
    base_model_path: str = "RLWRLD/RLDX-1.1-PT-IMG"
    modality_config_path: str | None = None
    video_length: int = 1
    video_stride: int = 2
    n_cog_tokens: int = 64
    num_gpus: int = 1
    global_batch_size: int = 64
    learning_rate: float = 1e-4
    max_steps: int = 10_000
    save_steps: int = 1_000
    use_memory: bool = False
    memory_length: int = 4
    memory_concat: bool = True
    use_motion: bool = False
    motion_insert_layer: int = 9
    physics_keys: tuple[str, ...] = ()
    physics_dims: tuple[int, ...] = ()
    action_model_lora_rank: int | None = None
    action_model_lora_alpha: int = 32
    backbone_lora_rank: int | None = None
    backbone_lora_alpha: int = 32
    backbone_lora_num_layers: int = -1
    rtc_training_max_delay: int | None = None
    model_revision: str | None = None
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate training configuration invariants.

        Raises:
            ValueError: If any training hyperparameter or tag violates invariants.
        """
        if not self.dataset_paths:
            msg = "RLDXTrainConfig requires at least one dataset path."
            raise ValueError(msg)
        if not _SAFE_TAG_RE.fullmatch(self.embodiment_tag):
            msg = f"Invalid RLDX embodiment_tag: {self.embodiment_tag!r}."
            raise ValueError(msg)
        if self.video_length < 1:
            msg = f"video_length must be >= 1, got {self.video_length}."
            raise ValueError(msg)
        if self.num_gpus < 1:
            msg = f"num_gpus must be >= 1, got {self.num_gpus}."
            raise ValueError(msg)
        if self.global_batch_size < 1 or self.global_batch_size % self.num_gpus != 0:
            msg = (
                f"global_batch_size ({self.global_batch_size}) must be a positive multiple of "
                f"num_gpus ({self.num_gpus})."
            )
            raise ValueError(msg)
        if len(self.physics_keys) != len(self.physics_dims):
            msg = "physics_keys and physics_dims must have the same length."
            raise ValueError(msg)
        for key in self.physics_keys:
            if not _SAFE_KEY_RE.fullmatch(key):
                msg = f"Invalid RLDX physics key: {key!r}."
                raise ValueError(msg)

    def to_argv(self) -> list[str]:
        """Serialize this config to upstream ``rldx/experiment/launch_train.py`` CLI tokens.

        Returns:
            Ordered argv list suitable for ``launch_train.py``.
        """
        argv: list[str] = [
            "--base-model-path",
            self.base_model_path,
            "--video-length",
            str(self.video_length),
            "--video-stride",
            str(self.video_stride),
            "--n-cog-tokens",
            str(self.n_cog_tokens),
            "--num-gpus",
            str(self.num_gpus),
            "--global-batch-size",
            str(self.global_batch_size),
            "--learning-rate",
            str(self.learning_rate),
            "--max-steps",
            str(self.max_steps),
            "--save-steps",
            str(self.save_steps),
            "--output-dir",
            self.output_dir,
        ]
        if self.modality_config_path is not None:
            argv.extend(["--modality-config-path", self.modality_config_path])
        if self.model_revision is not None:
            argv.extend(["--model.model-revision", self.model_revision])
        if self.rtc_training_max_delay is not None:
            argv.extend(["--rtc-training-max-delay", str(self.rtc_training_max_delay)])

        argv.extend(["data:paths", "--data.paths", *self.dataset_paths, "--data.embodiment-tag", self.embodiment_tag])

        if self.use_memory:
            argv.extend(["memory:on", "--memory.length", str(self.memory_length)])
            if self.memory_concat:
                argv.append("--memory.concat")
        if self.use_motion:
            argv.extend(["motion:on", "--motion.insert-layer", str(self.motion_insert_layer)])
        if self.physics_keys:
            argv.extend(
                [
                    "physics:on",
                    "--physics.keys",
                    *self.physics_keys,
                    "--physics.dims",
                    *(str(dim) for dim in self.physics_dims),
                ],
            )
        if self.action_model_lora_rank is not None:
            argv.extend(
                [
                    "action-model-lora:on",
                    "--action-model-lora.rank",
                    str(self.action_model_lora_rank),
                    "--action-model-lora.alpha",
                    str(self.action_model_lora_alpha),
                ],
            )
        if self.backbone_lora_rank is not None:
            argv.extend(
                [
                    "backbone-lora:on",
                    "--backbone-lora.rank",
                    str(self.backbone_lora_rank),
                    "--backbone-lora.alpha",
                    str(self.backbone_lora_alpha),
                    "--backbone-lora.num-layers",
                    str(self.backbone_lora_num_layers),
                ],
            )
        argv.extend(self.extra_args)
        return argv

    @classmethod
    def from_settings(
        cls,
        settings: dict[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
    ) -> RLDXTrainConfig:
        """Build a training config from headless Studio ``Engine.run()`` settings.

        Args:
            settings: User-provided key-value mapping.
            dataset: Studio-owned local dataset directory.
            output_dir: Studio-owned run output directory.

        Returns:
            Validated :class:`RLDXTrainConfig`.
        """
        data = dict(settings)
        raw_extra = data.pop("extra_args", ())
        extra_args = tuple(str(item) for item in raw_extra) if isinstance(raw_extra, (list, tuple)) else ()
        raw_physics_keys = data.pop("physics_keys", ())
        raw_physics_dims = data.pop("physics_dims", ())
        return cls(
            dataset_paths=(str(dataset),),
            output_dir=str(output_dir),
            embodiment_tag=str(data.pop("embodiment_tag", "GENERAL_EMBODIMENT")),
            base_model_path=str(data.pop("base_model_path", "RLWRLD/RLDX-1.1-PT-IMG")),
            modality_config_path=(
                str(data.pop("modality_config_path")) if data.get("modality_config_path") is not None else None
            ),
            video_length=int(data.pop("video_length", 1)),
            video_stride=int(data.pop("video_stride", 2)),
            n_cog_tokens=int(data.pop("n_cog_tokens", 64)),
            num_gpus=int(data.pop("num_gpus", 1)),
            global_batch_size=int(data.pop("global_batch_size", 64)),
            learning_rate=float(data.pop("learning_rate", 1e-4)),
            max_steps=int(data.pop("max_steps", 10_000)),
            save_steps=int(data.pop("save_steps", 1_000)),
            use_memory=bool(data.pop("use_memory", False)),
            memory_length=int(data.pop("memory_length", 4)),
            memory_concat=bool(data.pop("memory_concat", True)),
            use_motion=bool(data.pop("use_motion", False)),
            motion_insert_layer=int(data.pop("motion_insert_layer", 9)),
            physics_keys=tuple(str(k) for k in raw_physics_keys),
            physics_dims=tuple(int(d) for d in raw_physics_dims),
            action_model_lora_rank=(
                int(data.pop("action_model_lora_rank")) if data.get("action_model_lora_rank") is not None else None
            ),
            action_model_lora_alpha=int(data.pop("action_model_lora_alpha", 32)),
            backbone_lora_rank=(
                int(data.pop("backbone_lora_rank")) if data.get("backbone_lora_rank") is not None else None
            ),
            backbone_lora_alpha=int(data.pop("backbone_lora_alpha", 32)),
            backbone_lora_num_layers=int(data.pop("backbone_lora_num_layers", -1)),
            rtc_training_max_delay=(
                int(data.pop("rtc_training_max_delay")) if data.get("rtc_training_max_delay") is not None else None
            ),
            model_revision=str(data.pop("model_revision")) if data.get("model_revision") is not None else None,
            extra_args=extra_args,
        )


@dataclass(frozen=True)
class RLDXExportOptions:
    """Options controlling isolated RLDX OpenVINO IR compilation and packaging.

    Attributes:
        embodiment_tag: Embodiment tag whose modality config and projector slot are exported.
        dataset_path: Optional dataset directory carrying ``meta/modality.json`` for I/O mapping.
        task: Reference task instruction used for export tracing and parity validation.
        max_prompt_tokens: Fixed token length (bucket) for static Qwen3-VL text sequence tracing.
        image_size: Optional ``(height, width)`` override for camera inputs before aspect-area resize.
        quantize: Optional NNCF/OpenVINO weight compression mode (``"fp16"``, ``"int8"``, ``"int4"``).
        device: OpenVINO target device for export-time parity check (e.g. ``"CPU"``, ``"GPU"``).
        dtype: PyTorch eager reference dtype during parity check (``"float32"`` or ``"bfloat16"``).
        num_inference_timesteps: Optional override for flow-matching Euler denoising steps.
        tolerance: Maximum allowed normalized action diff against eager PyTorch.
        f16_safe_residual_scale: Divisor applied to MSAT residual writers to keep f16 activations
            within range (``16.0`` by default; set to ``1.0`` to disable).
        n_action_steps: Optional action chunk trimming limit applied at Runtime inference.
        seed: Random seed for parity test noise and synthetic observation.
        revision: Optional pinned Hugging Face commit SHA/tag when exporting a Hub ``repo_id``.
        trust_remote_code: Whether to allow HF remote code when resolving backbone configs.
    """

    embodiment_tag: str = "GENERAL_EMBODIMENT"
    dataset_path: str | None = None
    task: str = "perform the manipulation task"
    max_prompt_tokens: int = 64
    image_size: tuple[int, int] | None = None
    quantize: Literal["fp16", "int8", "int4"] | None = None
    device: str = "CPU"
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    num_inference_timesteps: int | None = None
    tolerance: float | None = None
    f16_safe_residual_scale: float = 16.0
    n_action_steps: int | None = None
    seed: int = 1000
    revision: str | None = None
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        """Validate OpenVINO export options.

        Raises:
            ValueError: If any export option value is out of range or unsupported.
        """
        if not _SAFE_TAG_RE.fullmatch(self.embodiment_tag):
            msg = f"Invalid RLDX embodiment_tag: {self.embodiment_tag!r}."
            raise ValueError(msg)
        if self.quantize is not None and self.quantize not in _ALLOWED_QUANTIZE:
            allowed = ", ".join(sorted(_ALLOWED_QUANTIZE))
            msg = f"Unsupported OpenVINO quantize mode {self.quantize!r}; expected one of: {allowed}."
            raise ValueError(msg)
        if self.dtype not in _ALLOWED_DTYPE:
            allowed = ", ".join(sorted(_ALLOWED_DTYPE))
            msg = f"Unsupported export dtype {self.dtype!r}; expected one of: {allowed}."
            raise ValueError(msg)
        if self.max_prompt_tokens < _MIN_PROMPT_TOKENS:
            msg = f"max_prompt_tokens must be >= {_MIN_PROMPT_TOKENS}, got {self.max_prompt_tokens}."
            raise ValueError(msg)
        if self.image_size is not None:
            height, width = self.image_size
            if height <= 0 or width <= 0:
                msg = f"image_size dimensions must be positive, got {self.image_size!r}."
                raise ValueError(msg)
        if self.num_inference_timesteps is not None and self.num_inference_timesteps < 1:
            msg = f"num_inference_timesteps must be >= 1, got {self.num_inference_timesteps}."
            raise ValueError(msg)
        if self.tolerance is not None and self.tolerance <= 0:
            msg = f"tolerance must be positive, got {self.tolerance}."
            raise ValueError(msg)
        if self.f16_safe_residual_scale <= 0:
            msg = f"f16_safe_residual_scale must be positive, got {self.f16_safe_residual_scale}."
            raise ValueError(msg)
        if self.n_action_steps is not None and self.n_action_steps < 1:
            msg = f"n_action_steps must be >= 1, got {self.n_action_steps}."
            raise ValueError(msg)

    def effective_tolerance(self) -> float:
        """Return the active parity tolerance for the chosen compression mode.

        Returns:
            Configured ``tolerance`` or a mode-appropriate default.
        """
        if self.tolerance is not None:
            return self.tolerance
        defaults = {
            None: 0.075,
            "fp16": 0.15,
            "int8": 0.25,
            "int4": 0.50,
        }
        return defaults[self.quantize]


__all__ = ["RLDXExportOptions", "RLDXTrainConfig"]
