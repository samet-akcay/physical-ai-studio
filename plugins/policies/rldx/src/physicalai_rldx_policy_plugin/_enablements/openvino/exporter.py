# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Direct OpenVINO IR multi-part exporter for RLWRLD/RLDX-1 and RLDX-1.1.

Exports an RLDX checkpoint into portable OpenVINO IR parts (``.xml`` + ``.bin``):
- ``backbone.xml``: VTC-Qwen3-VL vision encoder + language layers (with layer-4 token compression)
- ``memory.xml`` (optional): ``TransformerMemory`` recurrent temporal aggregation block
- ``state_encoder.xml``: ``vlln`` + embodiment-conditioned ``state_encoder``
- ``action_step.xml``: single MSAT flow-matching velocity step (looped in NumPy at runtime)

Design details aligned with PR #1508 (``physicalai-lerobot-policy-plugin``) and Studio's
RLDX-1 export findings:
- Traces in FP32 with ``RLDX_ATTN_IMPL=sdpa`` so OpenVINO lowers vision/attention cleanly.
- Rescales the MSAT SA residual stream by ``1 / f16_safe_residual_scale`` (and norm ``eps``
  by ``1 / scale**2``) — an exact algebraic invariance that keeps activations within FP16 range
  on Intel iGPU/dGPU devices.
- Applies PyTorch FX normalizations (``empty_permuted``, ``trunc``, 1-D empty ``cat``) and
  OpenVINO ``ConversionExtension``s for anti-aliased 2D upsampling before ``ov.convert_model``.
- Supports optional NNCF weight compression (``fp16``, ``int8``, ``int4`` with
  ``GroupSizeFallbackMode.ADJUST``) and enforces end-to-end numerical parity against eager PyTorch.
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    import torch
    from torch import Tensor, nn
    from torch.export import ExportedProgram

DEFAULT_F16_SAFE_RESIDUAL_SCALE = 16.0


@dataclass(frozen=True)
class ExportArtifacts:
    """Summary returned after exporting and verifying an RLDX model."""

    output_dir: Path
    parts: tuple[str, ...]
    max_abs_diff: float
    mean_abs_diff: float
    tolerance: float
    quantize: str | None
    device: str


def export_rldx_checkpoint_to_openvino(
    model_path: str | Path,
    output_dir: str | Path,
    *,
    embodiment_tag: str = "GENERAL_EMBODIMENT",
    task: str = "perform the manipulation task",
    max_prompt_tokens: int = 64,
    image_size: tuple[int, int] | None = None,
    quantize: str | None = None,
    ov_device: str = "CPU",
    num_inference_timesteps: int | None = None,
    tolerance: float = 0.075,
    f16_safe_residual_scale: float = DEFAULT_F16_SAFE_RESIDUAL_SCALE,
    seed: int = 1000,
    trust_remote_code: bool = False,
) -> ExportArtifacts:
    """Load an upstream ``RLWRLD/RLDX-1`` checkpoint and compile it to OpenVINO IR.

    Runs inside the isolated Python 3.10 ``envs/export/`` worker environment.

    Args:
        model_path: Local RLDX checkpoint directory.
        output_dir: Directory where ``*.xml``, ``*.bin``, metadata, and tokenizer files are written.
        embodiment_tag: Embodiment tag whose modality config and projector slot are exported.
        task: Reference instruction used for static prompt layout and parity verification.
        max_prompt_tokens: Fixed instruction token budget (left-padded at runtime).
        image_size: Optional ``(height, width)`` override for synthetic calibration frames.
        quantize: Optional compression mode (``None``, ``"fp16"``, ``"int8"``, ``"int4"``).
        ov_device: OpenVINO device used for parity validation (e.g. ``"CPU"``, ``"GPU"``).
        num_inference_timesteps: Optional override for flow-matching Euler denoising steps.
        tolerance: Maximum allowed normalized action diff between eager PyTorch and OpenVINO IR.
        f16_safe_residual_scale: Divisor for MSAT residual-stream f16 safety (``1.0`` disables).
        seed: Random seed for parity noise and synthetic calibration observation.
        trust_remote_code: Passed to Hugging Face config/processor loading when needed.

    Returns:
        :class:`ExportArtifacts` describing the compiled parts and parity metrics.
    """
    os.environ["RLDX_ATTN_IMPL"] = "sdpa"

    import numpy as np
    import torch
    from rldx.configs.model.inference import InferenceConfig
    from rldx.configs.model.rldx import RLDXConfig
    from rldx.data.embodiment_tags import EmbodimentTag
    from rldx.model.core.collator import PromptEncoder, RLDXDataCollator
    from rldx.model.core.processor import RLDXProcessor
    from rldx.model.core.rldx import RLDX
    from rldx.model.lora import fold_lora
    from rldx.planner import BatchPlanner
    from rldx.planner.input.qwen3vl import Qwen3VLInputPlanner

    ckpt_dir = Path(model_path).expanduser().resolve(strict=True)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_cfg = RLDXConfig.from_dict(json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8")))
    inference_cfg = InferenceConfig()
    model_cfg = inference_cfg.model_config(saved_cfg)

    tag_enum = _resolve_embodiment_enum(EmbodimentTag, embodiment_tag)
    tag_value = tag_enum.value

    proc_cfg = RLDXProcessor.load_config(ckpt_dir)
    modality_configs = inference_cfg.modality_configs(proc_cfg.modality_configs[tag_value], model_cfg)
    processor = RLDXProcessor.from_pretrained(
        ckpt_dir,
        rldx_config=inference_cfg.processor_config(model_cfg, modality_configs),
        modality_configs={tag_value: modality_configs},
    )
    processor.eval()

    model = RLDX.from_pretrained(
        ckpt_dir,
        config=model_cfg,
        inference=inference_cfg,
        device_map="cpu",
        torch_dtype=torch.float32,
        transformers_loading_kwargs={"trust_remote_code": trust_remote_code},
    )
    fold_lora(model)
    model.float()
    model.eval()
    model.requires_grad_(requires_grad=False)

    # Ensure SDPA attention throughout the backbone on CPU and install planned varlen SDPA text layers
    # so left-padded prompts (with text_bucket=max_prompt_tokens) use text_attention.cu_seqlens
    # without constructing a 4D causal mask that LayerWrapper rejects.
    model.backbone.qwen_model.config._attn_implementation = "sdpa"
    model.backbone.qwen_model.config.text_config._attn_implementation = "sdpa"
    model.backbone.qwen_model.config.vision_config._attn_implementation = "sdpa"
    model.backbone.qwen_model.config.use_cache = False
    model.backbone.qwen_model.config.text_config.use_cache = False
    model.backbone.qwen_model.model.language_model.config.use_cache = False
    from rldx.model.modules.backbone.qwen3vl_execution import (
        build_qwen3vl_execution_kernels,
        install_qwen3vl_execution_kernels,
    )

    model.backbone.fuse_text_projections()
    install_qwen3vl_execution_kernels(
        model.backbone.qwen_model,
        build_qwen3vl_execution_kernels("eager", planned_text_layers=True, attention="sdpa"),
    )

    encoder = PromptEncoder(
        processor.collator.encoder.processor,
        image_max_area=model_cfg.image.max_area,
        image_first=model_cfg.conversation_image_first,
        instruction_limit=max_prompt_tokens,
        text_bucket=max_prompt_tokens,
    )
    planner = BatchPlanner(
        collator=RLDXDataCollator(encoder),
        input_planner=Qwen3VLInputPlanner(
            dtype=torch.float32,
            spec=model.backbone.input_spec,
            text_attention=True,
            memo_size=16,
        ),
    )

    sample_obs = _build_synthetic_observation(
        processor=processor,
        modality_configs=modality_configs,
        embodiment_tag=tag_enum,
        task=task,
        image_size=image_size,
        seed=seed,
    )
    from rldx.data.types import MessageType

    processed = processor([{"type": MessageType.EPISODE_STEP.value, "content": sample_obs}])
    collated = planner([processed])
    inputs = dict(collated["inputs"])
    raw_images = inputs.pop("raw_images")
    raw_image_order = inputs.pop("raw_image_order")
    spec = processor.eval_image_spec
    inputs["pixel_values"] = spec.pixel_values(spec.lookup("cpu"), raw_images, raw_image_order, torch.float32)

    embodiment_id = inputs["embodiment_id"].to(torch.int64)
    state_tensor = inputs["state"].to(torch.float32)
    action_dim_mask = (
        inputs["action_dim_mask"].to(torch.float32)
        if model.action_model.mask_padded_action_dims
        else torch.ones((1, model.action_model.action_horizon, model.action_model.action_dim), dtype=torch.float32)
    )

    num_steps = (
        int(num_inference_timesteps)
        if num_inference_timesteps is not None
        else int(model.action_model.num_inference_timesteps)
    )

    # Save tokenizer + processor configs alongside OpenVINO IRs for Tier 3 torch-free loading.
    _copy_auxiliary_metadata(
        ckpt_dir,
        out_dir,
        encoder.processor.tokenizer,
        backbone_model_name=getattr(model_cfg, "model_name", None),
        trust_remote_code=trust_remote_code,
    )

    prompt_template = _extract_prompt_template(
        encoder,
        image_grid_thw=inputs["image_grid_thw"],
        total_len=int(inputs["input_ids"].shape[1]),
        image_first=bool(model_cfg.conversation_image_first),
    )

    vision_layout = inputs["vision_layout"]
    compression = inputs["compression"]
    text_attention = inputs["text_attention"]
    deepstack_plan = inputs["deepstack_plan"]

    vision_shapes: tuple[tuple[int, int, int], ...] = tuple(
        (int(s[0]), int(s[1]), int(s[2])) for s in vision_layout["shapes"]
    )
    backbone_wrapper = _build_backbone_wrapper(
        backbone=model.backbone,
        image_grid_thw=inputs["image_grid_thw"].to(torch.int64),
        vision_shapes=vision_shapes,
        vision_split_sizes=tuple(int(s) for s in vision_layout["split_sizes"]),
        vision_max_seqlen=int(vision_layout["max_seqlen"]),
        extended_len=int(compression["plan"]["extended_len"]),
        num_frames=inputs.get("host_layout", {}).get("num_frames"),
        num_views=inputs.get("host_layout", {}).get("num_views"),
    )
    backbone_inputs = (
        inputs["pixel_values"].to(torch.float32),
        inputs["input_ids"].to(torch.int64),
        inputs["attention_mask"].to(torch.int64),
        inputs["position_ids"].to(torch.int64),
        vision_layout["rotary_position_ids"].to(torch.int64),
        vision_layout["merge_index"].to(torch.int64),
        vision_layout["cu_seqlens"].to(torch.int32),
        compression["plan"]["gather_index"].to(torch.int64),
        compression["plan"]["pad_mask"].to(torch.bool),
        compression["plan"]["motion_slot"].to(torch.bool),
        compression["plan"]["begin"].to(torch.int64),
        compression["plan"]["end"].to(torch.int64),
        compression["plan"]["compress"].to(torch.bool),
        compression["attention_mask"].to(torch.int64),
        deepstack_plan["visual_rows"].to(torch.int64),
        text_attention["before_compression"]["cu_seqlens"].to(torch.int32),
        text_attention["after_compression"]["cu_seqlens"].to(torch.int32),
    )

    state_wrapper = _build_state_encoder_wrapper(model.action_model)
    action_wrapper = _build_action_step_wrapper(model.action_model)

    memory_wrapper: nn.Module | None = None
    if model.use_memory and model.memory is not None:
        memory_wrapper = _build_memory_wrapper(model)

    rng = np.random.default_rng(seed)
    noise = torch.from_numpy(
        rng.standard_normal((1, model.action_model.action_horizon, model.action_model.action_dim)).astype(np.float32),
    )

    with (
        _skip_unused_causal_mask(model.backbone.qwen_model.model.language_model),
        msat_safe_position_ids(model.action_model.model),
        f16_safe_residual_stream(model.action_model.model, scale=f16_safe_residual_scale),
    ):
        return export_modular_rldx_to_openvino(
            backbone_module=backbone_wrapper,
            backbone_inputs=backbone_inputs,
            state_encoder_module=state_wrapper,
            state_tensor=state_tensor,
            embodiment_id=embodiment_id,
            action_step_module=action_wrapper,
            action_dim_mask=action_dim_mask,
            noise=noise,
            output_dir=out_dir,
            num_inference_timesteps=num_steps,
            memory_module=memory_wrapper,
            memory_shape=model.inference_memory_shape if memory_wrapper is not None else None,
            quantize=quantize,
            ov_device=ov_device,
            tolerance=tolerance,
            extra_metadata={
                "embodiment_tag": tag_value,
                "embodiment_id": int(embodiment_id.item()),
                "action_horizon": int(model.action_model.action_horizon),
                "max_action_dim": int(model.action_model.action_dim),
                "max_state_dim": int(model_cfg.max_state_dim),
                "n_cog_tokens": int(model.backbone.n_cog_tokens),
                "num_inference_timesteps": num_steps,
                "use_memory": bool(model.use_memory),
                "memory_shape": list(model.inference_memory_shape) if model.use_memory else None,
                "formalize_language": bool(getattr(model_cfg, "formalize_language", True)),
                "apply_sincos_state_encoding": bool(getattr(model_cfg, "apply_sincos_state_encoding", False)),
                "use_relative_action": bool(getattr(model_cfg, "use_relative_action", False)),
                "mask_padded_action_dims": bool(model.action_model.mask_padded_action_dims),
                "normalization_type": str(getattr(model_cfg, "normalization_type", "min_max")),
                "use_percentiles": bool(getattr(model_cfg, "use_percentiles", False)),
                "clip_outliers": bool(getattr(model_cfg, "clip_outliers", True)),
                "state_sin_cos_keys": list(modality_configs["state"].sin_cos_embedding_keys or ()),
                "state_mean_std_keys": list(modality_configs["state"].mean_std_embedding_keys or ()),
                "action_mean_std_keys": list(modality_configs["action"].mean_std_embedding_keys or ()),
                "action_configs": [
                    None
                    if cfg is None
                    else {
                        "rep": cfg.rep.name,
                        "type": cfg.type.name,
                        "format": cfg.format.name,
                        "state_key": cfg.state_key,
                    }
                    for cfg in (
                        modality_configs["action"].action_configs
                        or [None] * len(modality_configs["action"].modality_keys)
                    )
                ],
                "image": {
                    "max_area": int(model_cfg.image.max_area),
                    "resize_m": int(model_cfg.image.resize_m),
                    "crop_fraction": model_cfg.image.crop_fraction,
                    "patch_size": int(spec.patch_size),
                    "temporal_patch_size": int(spec.temporal_patch_size),
                    "merge_size": int(spec.merge_size),
                    "rescale_factor": float(spec.rescale_factor),
                    "image_mean": list(spec.image_mean),
                    "image_std": list(spec.image_std),
                    "video_length": len(modality_configs["video"].delta_indices),
                    "num_views": len(modality_configs["video"].modality_keys),
                },
                "prompt_template": prompt_template,
                "backbone_input_spec": {
                    "spatial_merge_size": int(model.backbone.input_spec.spatial_merge_size),
                    "vision_max_seqlen": int(model.backbone.input_spec.vision_max_seqlen),
                    "image_token_id": int(model.backbone.input_spec.image_token_id),
                    "vision_start_token_id": int(model.backbone.input_spec.vision_start_token_id),
                },
                "f16_safe_residual_scale": float(f16_safe_residual_scale),
            },
        )


def export_modular_rldx_to_openvino(
    *,
    backbone_module: nn.Module,
    backbone_inputs: Sequence[Tensor],
    state_encoder_module: nn.Module,
    state_tensor: Tensor,
    embodiment_id: Tensor,
    action_step_module: nn.Module,
    action_dim_mask: Tensor,
    noise: Tensor,
    output_dir: Path,
    num_inference_timesteps: int = 4,
    memory_module: nn.Module | None = None,
    memory_shape: tuple[int, int] | None = None,
    quantize: str | None = None,
    ov_device: str = "CPU",
    tolerance: float = 0.075,
    extra_metadata: Mapping[str, Any] | None = None,
) -> ExportArtifacts:
    """Export modular RLDX PyTorch sub-modules to OpenVINO IR and verify end-to-end parity.

    This core routine is decoupled from Hugging Face / RLDX checkpoint I/O so both full
    ``RLWRLD/RLDX-1`` checkpoints and lightweight synthetic models can exercise the exact
    same ``torch.export`` -> FX normalize -> ``ov.convert_model`` -> NNCF -> parity pipeline.

    Returns:
        :class:`ExportArtifacts` with compiled part names and verified parity errors.

    Raises:
        ValueError: If *memory_module* is provided without *memory_shape*.
        RuntimeError: If the compiled OpenVINO IR exceeds *tolerance* against eager PyTorch.
    """
    import numpy as np
    import openvino as ov
    import torch

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone_module.eval()
    state_encoder_module.eval()
    action_step_module.eval()
    if memory_module is not None:
        memory_module.eval()

    with torch.no_grad():
        backbone_features = backbone_module(*backbone_inputs)
        if memory_module is not None:
            if memory_shape is None:
                msg = "memory_shape is required when memory_module is provided."
                raise ValueError(msg)
            init_memory = torch.zeros((backbone_features.shape[0], *memory_shape), dtype=torch.float32)
            reset_flag = torch.ones((backbone_features.shape[0],), dtype=torch.bool)
            cond_features, _next_memory = memory_module(backbone_features, init_memory, reset_flag)
        else:
            cond_features = backbone_features

        vl_embeds, state_features = state_encoder_module(cond_features, state_tensor, embodiment_id)

        # Reference eager Euler rollout with identical initial noise.
        actions_ref = noise * action_dim_mask
        dt = 1.0 / float(num_inference_timesteps)
        for step_idx in range(num_inference_timesteps):
            t_val = step_idx / float(num_inference_timesteps)
            t_scalar = torch.full((actions_ref.shape[0],), t_val, dtype=torch.float32)
            t_tok = t_scalar[:, None].expand(-1, actions_ref.shape[1]).contiguous()
            velocity = action_step_module(
                actions_ref,
                t_scalar,
                t_tok,
                vl_embeds,
                state_features,
                embodiment_id,
                action_dim_mask,
            )
            actions_ref = (actions_ref + dt * velocity) * action_dim_mask

    parts: list[str] = []
    _compile_module_to_ir(backbone_module, tuple(backbone_inputs), out_dir / "backbone.xml", quantize=quantize)
    parts.append("backbone")

    if memory_module is not None and memory_shape is not None:
        init_memory = torch.zeros((backbone_features.shape[0], *memory_shape), dtype=torch.float32)
        reset_flag = torch.ones((backbone_features.shape[0],), dtype=torch.bool)
        _compile_module_to_ir(
            memory_module,
            (backbone_features, init_memory, reset_flag),
            out_dir / "memory.xml",
            quantize=quantize,
        )
        parts.append("memory")

    _compile_module_to_ir(
        state_encoder_module,
        (cond_features, state_tensor, embodiment_id),
        out_dir / "state_encoder.xml",
        quantize=quantize,
    )
    parts.append("state_encoder")

    sample_t_scalar = torch.zeros((noise.shape[0],), dtype=torch.float32)
    sample_t_tok = torch.zeros((noise.shape[0], noise.shape[1]), dtype=torch.float32)
    _compile_module_to_ir(
        action_step_module,
        (
            noise * action_dim_mask,
            sample_t_scalar,
            sample_t_tok,
            vl_embeds,
            state_features,
            embodiment_id,
            action_dim_mask,
        ),
        out_dir / "action_step.xml",
        quantize=quantize,
    )
    parts.append("action_step")

    # End-to-end numerical parity verification with compiled OpenVINO IR.
    core = ov.Core()
    ov_backbone = core.compile_model(str(out_dir / "backbone.xml"), ov_device)
    ov_state = core.compile_model(str(out_dir / "state_encoder.xml"), ov_device)
    ov_step = core.compile_model(str(out_dir / "action_step.xml"), ov_device)
    ov_memory = core.compile_model(str(out_dir / "memory.xml"), ov_device) if memory_module is not None else None

    ov_backbone_out = _run_ov(ov_backbone, [_tensor_to_numpy(t) for t in backbone_inputs])[0]
    if ov_memory is not None and memory_shape is not None:
        init_mem_np = np.zeros((ov_backbone_out.shape[0], *memory_shape), dtype=np.float32)
        reset_np = np.ones((ov_backbone_out.shape[0],), dtype=np.bool_)
        ov_cond_out, _ = _run_ov(ov_memory, [ov_backbone_out, init_mem_np, reset_np])
    else:
        ov_cond_out = ov_backbone_out

    ov_vl, ov_state_feat = _run_ov(
        ov_state,
        [ov_cond_out, _tensor_to_numpy(state_tensor), _tensor_to_numpy(embodiment_id)],
    )

    mask_np = _tensor_to_numpy(action_dim_mask)
    emb_np = _tensor_to_numpy(embodiment_id)
    actions_ov = _tensor_to_numpy(noise) * mask_np
    dt = 1.0 / float(num_inference_timesteps)
    for step_idx in range(num_inference_timesteps):
        t_val = step_idx / float(num_inference_timesteps)
        t_scalar_np = np.full((actions_ov.shape[0],), t_val, dtype=np.float32)
        t_tok_np = np.broadcast_to(t_scalar_np[:, None], (actions_ov.shape[0], actions_ov.shape[1])).copy()
        velocity_ov = _run_ov(
            ov_step,
            [actions_ov, t_scalar_np, t_tok_np, ov_vl, ov_state_feat, emb_np, mask_np],
        )[0]
        actions_ov = (actions_ov + dt * velocity_ov) * mask_np

    ref_np = _tensor_to_numpy(actions_ref)
    diff = np.abs(actions_ov - ref_np)
    max_abs_diff = float(diff.max()) if diff.size else 0.0
    mean_abs_diff = float(diff.mean()) if diff.size else 0.0

    metadata: dict[str, Any] = {
        "format_version": 1,
        "parts": parts,
        "quantize": quantize,
        "ov_device": ov_device,
        "num_inference_timesteps": int(num_inference_timesteps),
        "verification": {
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "tolerance": float(tolerance),
            "passed": max_abs_diff <= tolerance,
        },
        "part_inputs": {
            "backbone": [_port_spec(port) for port in ov_backbone.inputs],
            "state_encoder": [_port_spec(port) for port in ov_state.inputs],
            "action_step": [_port_spec(port) for port in ov_step.inputs],
        },
        **(dict(extra_metadata) if extra_metadata else {}),
    }
    (out_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if max_abs_diff > tolerance:
        msg = (
            f"RLDX OpenVINO parity check failed: max_abs_diff={max_abs_diff:.6f} "
            f"exceeds tolerance={tolerance:.6f} (mean_abs_diff={mean_abs_diff:.6f})."
        )
        raise RuntimeError(msg)

    return ExportArtifacts(
        output_dir=out_dir,
        parts=tuple(parts),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        tolerance=float(tolerance),
        quantize=quantize,
        device=ov_device,
    )


def _compile_module_to_ir(
    module: nn.Module,
    example_inputs: tuple[Tensor, ...],
    xml_path: Path,
    *,
    quantize: str | None = None,
) -> Path:
    """Trace *module* with ``torch.export``, normalize FX, convert to OpenVINO IR, and compress.

    Returns:
        Path to the saved OpenVINO ``.xml`` file.
    """
    import openvino as ov
    import torch

    with torch.no_grad():
        program = torch.export.export(module, example_inputs)
    program = program.run_decompositions()
    _normalize_for_openvino(program)
    ov_model = ov.convert_model(program, extension=_openvino_extensions())

    if quantize in {"int8", "int4"}:
        import nncf

        if quantize == "int8":
            ov_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
        else:
            ov_model = nncf.compress_weights(
                ov_model,
                mode=nncf.CompressWeightsMode.INT4_ASYM,
                group_size=128,
                advanced_parameters=nncf.AdvancedCompressionParameters(
                    group_size_fallback_mode=nncf.GroupSizeFallbackMode.ADJUST,
                ),
            )

    compress_to_fp16 = quantize == "fp16"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=compress_to_fp16)
    return xml_path


def _openvino_extensions() -> list[object]:
    """Return OpenVINO PyTorch frontend ConversionExtensions for anti-aliased 2D upsampling."""
    import numpy as np
    import openvino as ov
    import openvino.opset11 as ops
    from openvino.frontend.pytorch import ConversionExtension

    def _make_aa_upsample(op_name: str, mode: str) -> ConversionExtension:
        def _convert(context: object) -> object:
            x = context.get_input(0)  # type: ignore[attr-defined]
            sizes = ops.convert(context.get_input(1), ov.Type.i64)  # type: ignore[attr-defined]
            axes = ops.constant(np.array([2, 3], dtype=np.int64))
            return ops.interpolate(
                x,
                sizes,
                axes=axes,
                mode=mode,
                shape_calculation_mode="sizes",
                coordinate_transformation_mode="half_pixel",
                antialias=False,
            ).outputs()

        return ConversionExtension(op_name, _convert)

    return [
        _make_aa_upsample("aten._upsample_bilinear2d_aa.default", "bilinear_pillow"),
        _make_aa_upsample("aten._upsample_bicubic2d_aa.default", "bicubic_pillow"),
    ]


def _normalize_for_openvino(program: ExportedProgram) -> None:
    """Normalize PyTorch FX idioms not directly accepted by OpenVINO's PyTorch frontend.

    Mirrors the battle-tested normalizations from PR #1508:
    - ``aten.empty_permuted.default`` -> ``aten.empty.memory_format``
    - ``aten.trunc.default(x)`` -> ``where(x >= 0, floor(x), ceil(x))``
    - Drop 1-D empty ``(0,)`` tensors from ``aten.cat.default``
    """
    import torch

    graph = program.graph
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is torch.ops.aten.empty_permuted.default:
            size = node.args[0]
            with graph.inserting_before(node):
                replacement = graph.call_function(
                    torch.ops.aten.empty.memory_format,
                    args=(size,),
                    kwargs=dict(node.kwargs),
                )
                replacement.meta = dict(node.meta)
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)
            changed = True
        elif node.target is torch.ops.aten.trunc.default:
            x = node.args[0]
            with graph.inserting_before(node):
                ge_zero = graph.call_function(torch.ops.aten.ge.Scalar, args=(x, 0))
                floored = graph.call_function(torch.ops.aten.floor.default, args=(x,))
                ceiled = graph.call_function(torch.ops.aten.ceil.default, args=(x,))
                replacement = graph.call_function(torch.ops.aten.where.self, args=(ge_zero, floored, ceiled))
                replacement.meta = dict(node.meta)
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)
            changed = True
        elif node.target is torch.ops.aten.cat.default and node.args and isinstance(node.args[0], (list, tuple)):
            tensors = list(node.args[0])
            kept = [t for t in tensors if not _is_1d_empty_tensor(t)]
            if len(kept) != len(tensors) and kept:
                if len(kept) == 1:
                    node.replace_all_uses_with(kept[0])
                    graph.erase_node(node)
                else:
                    node.args = (kept, *node.args[1:])
                changed = True
    if changed:
        graph.eliminate_dead_code()
        program.graph_module.recompile()


def _is_1d_empty_tensor(node: object) -> bool:
    meta = getattr(node, "meta", None)
    if not isinstance(meta, dict):
        return False
    val = meta.get("val")
    shape = getattr(val, "shape", None)
    return shape is not None and len(shape) == 1 and shape[0] == 0


@contextmanager
def _skip_unused_causal_mask(language_model: nn.Module) -> Generator[None, None, None]:
    """Return ``None`` from ``modeling_qwen3_vl.create_causal_mask`` during planned-varlen export.

    Our export path installs ``forward_varlen`` + ``_sdpa_attend``, which performs exact
    causal + left-pad masking directly from ``text_attention.cu_seqlens`` and ignores
    the 4D ``attention_mask`` returned by Transformers' ``create_causal_mask`` (whose
    internal ``vmap`` fails AOTAutograd ``shape_prop`` under ``torch.export``).
    """
    del language_model
    from rldx.model.modules.backbone import modeling_qwen3_vl as qwen_mod

    original = qwen_mod.create_causal_mask

    def _no_mask(*_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
        return None

    qwen_mod.create_causal_mask = _no_mask  # type: ignore[assignment]
    try:
        yield
    finally:
        qwen_mod.create_causal_mask = original


@contextmanager
def msat_safe_position_ids(msat: nn.Module) -> Generator[None, None, None]:
    """Guard ``MSAT._position_ids`` against zero-length physics slice assignments.

    Upstream ``RLWRLD/RLDX-1`` writes ``ids[:, body + n_body :, 0] = 1`` even when
    ``n_p == 0``. That emits an empty ``slice_scatter`` which triggers a SIGFPE in
    OpenVINO 2026.4's preprocessing pass during ``ov.convert_model``. Skipping the
    zero-length slice produces an identical tensor and avoids the crash cleanly.
    """
    import torch

    original = getattr(msat, "_position_ids", None)
    if not callable(original):
        yield
        return

    def _safe_position_ids(
        batch: int,
        n_vl: int,
        n_time: int,
        n_body: int,
        first: int,
        n_p: int,
        device: torch.device,
    ) -> torch.Tensor:
        ids = torch.zeros(batch, n_vl + n_time + n_body + n_p, 2, dtype=torch.long, device=device)
        if getattr(msat, "positional_embeddings", None) == "rope_vl_sa" and n_vl > 0:
            ids[:, :n_vl, 0] = torch.arange(n_vl, device=device)
        body = n_vl + n_time
        if n_time > 0:
            ids[:, n_vl:body, 1] = torch.arange(n_time, device=device)
        if n_body > 0:
            ids[:, body : body + n_body, 1] = torch.arange(first, first + n_body, device=device)
        if n_p > 0:
            ids[:, body + n_body :, 0] = 1
            ids[:, body + n_body :, 1] = torch.arange(n_p, device=device)
        return ids

    setattr(msat, "_position_ids", _safe_position_ids)  # noqa: B010
    try:
        yield
    finally:
        setattr(msat, "_position_ids", original)  # noqa: B010


@contextmanager
def f16_safe_residual_stream(  # noqa: C901, PLR0912
    msat: nn.Module,
    scale: float = DEFAULT_F16_SAFE_RESIDUAL_SCALE,
) -> Generator[None, None, None]:
    """Temporarily shrink MSAT's SA residual stream by *scale* to prevent FP16 overflow on GPU.

    Trained RLDX MSAT action heads carry residual activations near ``1e5`` (> f16 max 65504),
    causing OpenVINO GPU FP16 inference to produce NaNs. Because every reader of the stream is
    a LayerNorm/RMSNorm, dividing every stream writer by ``scale`` and every norm's ``eps`` by
    ``scale**2`` preserves the mathematical output identically.
    """
    import torch
    from torch import nn

    if scale == 1.0 or getattr(msat, "use_physics", False):
        yield
        return

    double = list(getattr(msat, "double_blocks", ()))
    single = list(getattr(msat, "single_blocks", ()))
    if not double and not single:
        yield
        return

    post_norms = [m for b in double for m in (b.sa_norm2_attn, b.sa_norm3_mlp)] + [b.post_norm for b in single]
    if not all(isinstance(m, nn.Identity) for m in post_norms):
        yield
        return

    norms = [m for b in double for m in (b.sa_norm1, b.sa_norm2_mlp)] + [b.pre_norm for b in single]
    norm_out = getattr(msat, "norm_out", None)
    if norm_out is not None:
        norms.append(norm_out)
    if not all(hasattr(n, "eps") for n in norms):
        yield
        return

    linears = [m for b in double for m in (b.sa_proj, b.sa_mlp.w3)] + [b.linear2 for b in single]
    hooked_writers: list[nn.Module] = []
    time_proj = getattr(msat, "time_token_proj", None)
    if isinstance(time_proj, nn.Module):
        hooked_writers.append(time_proj)
    vl_proj = getattr(msat, "vl_proj_to_sa", None)
    if isinstance(vl_proj, nn.Linear):
        linears.append(vl_proj)
    elif isinstance(vl_proj, nn.Module):
        hooked_writers.append(vl_proj)

    inv = 1.0 / float(scale)
    original_eps = [float(n.eps) for n in norms]
    handles: list[Any] = []
    scaled_tensors: list[torch.Tensor] = []

    def shrink_sa_inputs(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if "hidden_states" in kwargs:
            return args, {**kwargs, "hidden_states": kwargs["hidden_states"] * inv}
        return (args[0] * inv, *args[1:]), kwargs

    def shrink_writer(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return output * inv

    try:
        handles.append(msat.register_forward_pre_hook(shrink_sa_inputs, with_kwargs=True))
        handles.extend(writer.register_forward_hook(shrink_writer) for writer in hooked_writers)
        with torch.no_grad():
            for linear in linears:
                for tensor in (linear.weight, linear.bias):
                    if tensor is not None:
                        tensor.mul_(inv)
                        scaled_tensors.append(tensor)
        for norm, eps in zip(norms, original_eps, strict=True):
            norm.eps = eps * inv * inv
        yield
    finally:
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            for tensor in scaled_tensors:
                tensor.mul_(float(scale))
        for norm, eps in zip(norms, original_eps, strict=True):
            norm.eps = eps


def _port_spec(port: Any) -> dict[str, Any]:  # noqa: ANN401
    pshape = port.get_partial_shape()
    dims = [int(dim.get_length()) if dim.is_static else -1 for dim in pshape]
    return {
        "name": port.any_name,
        "shape": dims,
        "dtype": str(port.get_element_type().to_dtype()),
    }


def _run_ov(compiled_model: Any, inputs: Sequence[Any]) -> tuple[Any, ...]:  # noqa: ANN401
    import numpy as np

    prepared = []
    for value, port in zip(inputs, compiled_model.inputs, strict=True):
        arr = np.ascontiguousarray(value)
        expected = port.get_element_type().to_dtype()
        if arr.dtype != expected:
            arr = arr.astype(expected, copy=False)
        prepared.append(arr)
    results = compiled_model(prepared)
    return tuple(np.array(results[output], copy=True) for output in compiled_model.outputs)


def _tensor_to_numpy(tensor: Tensor) -> Any:  # noqa: ANN401
    import numpy as np
    import torch

    host = tensor.detach().cpu()
    if host.dtype == torch.bfloat16:
        host = host.to(torch.float32)
    return np.ascontiguousarray(host.numpy())


def _build_backbone_wrapper(
    *,
    backbone: nn.Module,
    image_grid_thw: torch.Tensor,
    vision_shapes: tuple[tuple[int, int, int], ...],
    vision_split_sizes: tuple[int, ...],
    vision_max_seqlen: int,
    extended_len: int,
    num_frames: int | None,
    num_views: int | None,
) -> nn.Module:
    from rldx.planner.input.deepstack import DeepStackPlan
    from rldx.planner.input.text_attention import TextAttentionLayout, TextAttentionPlan
    from rldx.planner.input.token_compression import PreparedCompression, TokenCompressionPlan
    from rldx.planner.input.vision_layout import VisionLayoutPlan
    from torch import nn

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone: Any = backbone
            self.register_buffer("image_grid_thw", image_grid_thw, persistent=False)

        def forward(
            self,
            pixel_values: torch.Tensor,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor,
            rotary_position_ids: torch.Tensor,
            merge_index: torch.Tensor,
            vision_cu_seqlens: torch.Tensor,
            gather_index: torch.Tensor,
            pad_mask: torch.Tensor,
            motion_slot: torch.Tensor,
            begin: torch.Tensor,
            end: torch.Tensor,
            compress: torch.Tensor,
            compressed_attention_mask: torch.Tensor,
            visual_rows: torch.Tensor,
            cu_seqlens_before: torch.Tensor,
            cu_seqlens_after: torch.Tensor,
        ) -> torch.Tensor:
            del attention_mask  # Planned varlen SDPA masks via text_attention.cu_seqlens.
            vision_layout = VisionLayoutPlan(
                shapes=vision_shapes,
                rotary_position_ids=rotary_position_ids,
                merge_index=merge_index,
                cu_seqlens=vision_cu_seqlens,
                max_seqlen=vision_max_seqlen,
                split_sizes=vision_split_sizes,
            )
            compression = PreparedCompression(
                TokenCompressionPlan(
                    gather_index=gather_index,
                    pad_mask=pad_mask,
                    motion_slot=motion_slot,
                    begin=begin,
                    end=end,
                    compress=compress,
                    extended_len=extended_len,
                ),
                compressed_attention_mask,
            )
            text_attention = TextAttentionPlan(
                before_compression=TextAttentionLayout(cu_seqlens=cu_seqlens_before),
                after_compression=TextAttentionLayout(cu_seqlens=cu_seqlens_after),
            )
            host_layout: dict[str, Any] = {}
            if num_frames is not None:
                host_layout["num_frames"] = num_frames
            if num_views is not None:
                host_layout["num_views"] = num_views
            vl_input: dict[str, Any] = {
                "pixel_values": pixel_values,
                "image_grid_thw": self.image_grid_thw,
                "input_ids": input_ids,
                # Causal + left-pad masking is handled by planned varlen SDPA via text_attention.
                "attention_mask": None,
                "position_ids": position_ids,
                "vision_layout": vision_layout,
                "compression": compression,
                "deepstack_plan": DeepStackPlan(visual_rows=visual_rows),
                "text_attention": text_attention,
                "host_layout": host_layout,
            }
            last_hs, _attn_mask = self.backbone._forward_qwen_with_cog_tokens(vl_input)
            features = last_hs[:, -self.backbone.n_cog_tokens :, :] if self.backbone.cog_mode == "cog_only" else last_hs
            return self.backbone.qwen_linear(features)

    return _Wrapper()


def _build_memory_wrapper(model: nn.Module) -> nn.Module:
    import torch
    from torch import nn

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model: Any = model

        def forward(
            self,
            backbone_features: torch.Tensor,
            memory: torch.Tensor,
            reset_memory: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = backbone_features.shape[0]
            n_q = self.model._n_cog_tokens
            n_mq_mem = self.model._memory_n_cog_tokens
            n_mq_pass = n_q - n_mq_mem

            mq_all = backbone_features[:, -n_q:, :]
            mq_current = mq_all[:, n_mq_pass:, :]

            next_memory = torch.where(
                reset_memory.view(bsz, 1, 1),
                mq_current.repeat(1, self.model._memory_length, 1),
                torch.cat([memory[:, n_mq_mem:, :], mq_current], dim=1),
            )
            mq_memory_out = self.model.memory(inputs_embeds=next_memory).last_hidden_state
            mq_augmented = mq_memory_out[:, -n_mq_mem:, :]

            if self.model._concat_memory:
                out_features = torch.cat([mq_all, mq_augmented], dim=1)
            elif n_mq_pass > 0:
                out_features = torch.cat([mq_all[:, :n_mq_pass, :], mq_augmented], dim=1)
            else:
                out_features = mq_augmented
            return out_features, next_memory

    return _Wrapper()


def _build_state_encoder_wrapper(action_model: nn.Module) -> nn.Module:
    from torch import nn

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlln: Any = action_model.vlln
            self.state_encoder: Any = action_model.state_encoder

        def forward(
            self,
            backbone_features: torch.Tensor,
            state: torch.Tensor,
            embodiment_id: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            vl_embeds = self.vlln(backbone_features)
            state_features = self.state_encoder(state, embodiment_id)
            return vl_embeds, state_features

    return _Wrapper()


def _build_action_step_wrapper(action_model: nn.Module) -> nn.Module:
    from rldx.model.core.rldx import DenoiseContext
    from torch import nn

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_model: Any = action_model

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
            ctx = DenoiseContext(
                vl_embeds=vl_embeds,
                encoder_attention_mask=None,
                state_features=state_features,
                embodiment_id=embodiment_id,
                action_dim_mask=action_dim_mask,
            )
            velocity, _ = self.action_model._velocity(actions, t_scalar, t_tok, ctx, None)
            return velocity

    return _Wrapper()


def _resolve_embodiment_enum(enum_cls: Any, name: str) -> Any:  # noqa: ANN401
    if name in enum_cls.__members__:
        return enum_cls[name]
    for member in enum_cls:
        if member.value == name or member.name.lower() == name.lower():
            return member
    valid = ", ".join(m.name for m in enum_cls)
    msg = f"Unknown RLDX embodiment tag {name!r}; available: {valid}."
    raise ValueError(msg)


def _build_synthetic_observation(
    *,
    processor: Any,  # noqa: ANN401
    modality_configs: Mapping[str, Any],
    embodiment_tag: Any,  # noqa: ANN401
    task: str,
    image_size: tuple[int, int] | None,
    seed: int,
) -> Any:  # noqa: ANN401
    import math

    import numpy as np
    from rldx.data.types import VLAStepData

    rng = np.random.default_rng(seed)
    if image_size is not None:
        height, width = image_size
    else:
        side = math.isqrt(int(processor.rldx_config.image.max_area))
        height, width = side, side

    sap = processor.state_action_processor
    tag = embodiment_tag.value
    n_video = len(modality_configs["video"].delta_indices)
    n_state = len(modality_configs["state"].delta_indices)
    images = {
        key: rng.integers(0, 256, size=(n_video, height, width, 3), dtype=np.uint8)
        for key in modality_configs["video"].modality_keys
    }
    states = {
        key: rng.standard_normal((n_state, dim)).astype(np.float32) * 0.1
        for key, dim in sap.layout(tag, "state").items()
    }
    return VLAStepData(images=images, states=states, actions={}, text=task, embodiment=embodiment_tag)


def _copy_auxiliary_metadata(
    ckpt_dir: Path,
    out_dir: Path,
    tokenizer: Any,  # noqa: ANN401
    *,
    backbone_model_name: str | None = None,
    trust_remote_code: bool = False,
) -> None:
    proc_dir = ckpt_dir / "processor" if (ckpt_dir / "processor" / "processor_config.json").is_file() else ckpt_dir
    for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
        src = proc_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
    cfg_src = ckpt_dir / "config.json"
    if cfg_src.is_file():
        shutil.copy2(cfg_src, out_dir / "config.json")
    save_pretrained = getattr(tokenizer, "save_pretrained", None)
    if callable(save_pretrained):
        save_pretrained(str(out_dir))
    if not (out_dir / "tokenizer.json").is_file() and backbone_model_name:
        from transformers import AutoTokenizer

        fast_tok = AutoTokenizer.from_pretrained(
            backbone_model_name,
            use_fast=True,
            trust_remote_code=trust_remote_code,
        )
        fast_tok.save_pretrained(str(out_dir))


def _extract_prompt_template(
    encoder: Any,  # noqa: ANN401
    *,
    image_grid_thw: Tensor,
    total_len: int,
    image_first: bool,
) -> dict[str, Any]:
    rows = tuple(tuple(int(v) for v in row) for row in image_grid_thw.tolist())
    frame = encoder.prompt_frame(rows, image_first)
    tokenizer = encoder.processor.tokenizer
    return {
        "left_ids": [int(v) for v in frame.left],
        "before_text": frame.before,
        "after_text": frame.after,
        "right_ids": [int(v) for v in frame.right],
        "pad_token_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0),
        "total_len": int(total_len),
        "vision_start_token_id": int(tokenizer.convert_tokens_to_ids("<|vision_start|>")),
        "image_token_id": int(tokenizer.convert_tokens_to_ids("<|image_pad|>")),
    }


__all__ = [
    "DEFAULT_F16_SAFE_RESIDUAL_SCALE",
    "ExportArtifacts",
    "export_modular_rldx_to_openvino",
    "export_rldx_checkpoint_to_openvino",
    "f16_safe_residual_stream",
    "msat_safe_position_ids",
]
