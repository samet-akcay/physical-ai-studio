# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write, validate, and read Physical AI Runtime packages for RLDX checkpoints.

Package layout::

    <package>/
      manifest.json               Runtime manifest (backend ``rldx``)
      rldx.rldx/
        package.json              format (``native`` | ``openvino``), embodiment, I/O mapping, provenance
        model/                    native checkpoint files (when ``format == "native"``)
        openvino/                 multi-part OpenVINO IR + metadata + tokenizer (when ``format == "openvino"``)

Packages contain model data, metadata, and provenance only. Executable code stays in the
installed plugin and its pinned worker environments.
"""

from __future__ import annotations

import fnmatch
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .environments import DISTRIBUTION, FORMAT_NATIVE, FORMAT_OPENVINO, FRAMEWORK, POLICY

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

BACKEND = FRAMEWORK
ARTIFACT_SUFFIX = ".rldx"
ARTIFACT_NAME = f"{POLICY}{ARTIFACT_SUFFIX}"
DESCRIPTOR_NAME = "package.json"
RUN_INFO_NAME = "physicalai_run.json"
FORMAT_VERSION = 1
_RESET_CALLBACK = "physicalai_rldx_policy_plugin.runtime.RLDXResetCallback"

_NATIVE_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors",
    "processor_config.json",
    "statistics.json",
    "embodiment_id.json",
    "processor/*.json",
    "tokenizer*.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "experiment_cfg/*.json",
    "experiment_cfg/*.yaml",
    RUN_INFO_NAME,
)

_OPENVINO_FILES = (
    "export_metadata.json",
    "backbone.xml",
    "backbone.bin",
    "memory.xml",
    "memory.bin",
    "state_encoder.xml",
    "state_encoder.bin",
    "action_step.xml",
    "action_step.bin",
    "statistics.json",
    "processor_config.json",
    "embodiment_id.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)

_REQUIRED_OPENVINO_FILES = (
    "export_metadata.json",
    "backbone.xml",
    "backbone.bin",
    "state_encoder.xml",
    "state_encoder.bin",
    "action_step.xml",
    "action_step.bin",
)


@dataclass(frozen=True)
class IoSpec:
    """Map Physical AI Runtime observations/actions to RLDX modality keys.

    Attributes:
        cameras: RLDX video modality key -> Runtime camera name (without ``observation.images.``).
        state: RLDX state modality key -> ``(start, end)`` slice inside the flat Runtime state vector.
        action: RLDX action modality key -> ``(start, end)`` slice inside the flat Runtime action vector.
        language_key: RLDX language modality key (e.g. ``"annotation.human.task_description"``).
        physics: Optional mapping of physics group name -> ``{sub_key: (start, end)}``.
    """

    cameras: dict[str, str]
    state: dict[str, tuple[int, int]]
    action: dict[str, tuple[int, int]]
    language_key: str = "annotation.human.task_description"
    physics: dict[str, dict[str, tuple[int, int]]] | None = None

    @property
    def state_dim(self) -> int:
        """Total flat Runtime state dimension."""
        return max((end for _, end in self.state.values()), default=0)

    @property
    def action_dim(self) -> int:
        """Total flat Runtime action dimension."""
        return max((end for _, end in self.action.values()), default=0)

    @classmethod
    def from_modality(cls, path: Path) -> IoSpec:
        """Derive an :class:`IoSpec` from a LeRobot v2.1 ``meta/modality.json``.

        Args:
            path: Path to ``meta/modality.json``.

        Returns:
            Parsed :class:`IoSpec`.

        Raises:
            ValueError: If the ``video``, ``state``, or ``action`` entries are missing or invalid.
        """
        modality = _read_json_object(path)
        video_raw = modality.get("video")
        if not isinstance(video_raw, Mapping) or not video_raw:
            msg = f"RLDX modality.json at {path} must define a non-empty 'video' mapping."
            raise ValueError(msg)
        cameras = {
            str(key): str(
                spec.get("original_key", f"observation.images.{key}")
                if isinstance(spec, Mapping)
                else f"observation.images.{key}",
            ).removeprefix("observation.images.")
            for key, spec in video_raw.items()
        }
        state = _parse_slices(modality.get("state"), label="state")
        action = _parse_slices(modality.get("action"), label="action")

        language_key = "annotation.human.task_description"
        annotation = modality.get("annotation")
        if isinstance(annotation, Mapping) and annotation:
            language_key = f"annotation.{next(iter(annotation.keys()))}"

        physics: dict[str, dict[str, tuple[int, int]]] = {}
        for group_name, group_val in modality.items():
            if group_name in {"video", "state", "action", "annotation"}:
                continue
            if isinstance(group_val, Mapping) and group_val:
                try:
                    physics[str(group_name)] = _parse_slices(group_val, label=str(group_name))
                except ValueError:
                    continue

        return cls(
            cameras=cameras,
            state=state,
            action=action,
            language_key=language_key,
            physics=physics or None,
        )

    @classmethod
    def from_checkpoint_metadata(cls, checkpoint_dir: Path, embodiment_tag: str) -> IoSpec:
        """Derive an :class:`IoSpec` directly from a checkpoint's ``processor_config.json`` and ``statistics.json``.

        Args:
            checkpoint_dir: Local RLDX checkpoint directory.
            embodiment_tag: Embodiment tag key (either enum name like ``GENERAL_EMBODIMENT`` or value
                like ``general_embodiment``).

        Returns:
            Derived :class:`IoSpec` with contiguous state/action slices ordered by modality keys.

        Raises:
            TypeError: If ``modality_configs`` or the embodiment entry is not a JSON object.
        """
        sub_cfg = checkpoint_dir / "processor" / "processor_config.json"
        proc_dir = checkpoint_dir / "processor" if sub_cfg.is_file() else checkpoint_dir
        raw_proc_cfg = _read_json_object(proc_dir / "processor_config.json")
        proc_kwargs = raw_proc_cfg.get("processor_kwargs")
        cfg_section = proc_kwargs if isinstance(proc_kwargs, Mapping) else raw_proc_cfg
        modality_all = cfg_section.get("modality_configs")
        if not isinstance(modality_all, Mapping):
            msg = f"Checkpoint {checkpoint_dir} processor_config.json is missing 'modality_configs'."
            raise TypeError(msg)

        tag_key = _resolve_embodiment_key(modality_all, embodiment_tag)
        mod = modality_all[tag_key]
        if not isinstance(mod, Mapping):
            msg = f"Invalid modality config for embodiment {tag_key!r}."
            raise TypeError(msg)

        raw_tag_stats = _read_json_object(proc_dir / "statistics.json").get(tag_key, {})
        tag_stats: Mapping[str, Any] = raw_tag_stats if isinstance(raw_tag_stats, Mapping) else {}

        lang_keys = _modality_keys(mod, "language")
        physics = {
            str(group): _contiguous_slices_from_stats(g_keys, tag_stats.get(str(group)))
            for group in mod
            if group not in {"video", "state", "action", "language"} and (g_keys := _modality_keys(mod, str(group)))
        }
        return cls(
            cameras={key: key.removeprefix("video.") for key in _modality_keys(mod, "video")},
            state=_contiguous_slices_from_stats(_modality_keys(mod, "state"), tag_stats.get("state")),
            action=_contiguous_slices_from_stats(_modality_keys(mod, "action"), tag_stats.get("action")),
            language_key=lang_keys[0] if lang_keys else "annotation.human.task_description",
            physics=physics or None,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary.

        Returns:
            Dictionary representation of this :class:`IoSpec`.
        """
        result: dict[str, Any] = {
            "cameras": dict(self.cameras),
            "state": {key: list(bounds) for key, bounds in self.state.items()},
            "action": {key: list(bounds) for key, bounds in self.action.items()},
            "language_key": self.language_key,
        }
        if self.physics:
            result["physics"] = {
                group: {key: list(bounds) for key, bounds in slices.items()} for group, slices in self.physics.items()
            }
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> IoSpec:
        """Deserialize an :class:`IoSpec` written by :meth:`to_dict`.

        Returns:
            Reconstructed :class:`IoSpec`.

        Raises:
            ValueError: If required mappings are missing or empty.
        """
        cameras_raw = value.get("cameras")
        if not isinstance(cameras_raw, Mapping) or not cameras_raw:
            msg = "IoSpec 'cameras' must be a non-empty mapping."
            raise ValueError(msg)
        physics_raw = value.get("physics")
        physics = (
            {
                str(group): _parse_slices(group_slices, label=f"physics.{group}")
                for group, group_slices in physics_raw.items()
            }
            if isinstance(physics_raw, Mapping) and physics_raw
            else None
        )
        return cls(
            cameras={str(key): str(camera) for key, camera in cameras_raw.items()},
            state=_parse_slices(value.get("state"), label="state"),
            action=_parse_slices(value.get("action"), label="action"),
            language_key=str(value.get("language_key", "annotation.human.task_description")),
            physics=physics,
        )


def read_run_info(checkpoint: Path) -> dict[str, Any]:
    """Read the plugin's training record next to a native checkpoint, if present.

    Returns:
        Parsed training metadata, or an empty dictionary when absent.
    """
    path = checkpoint / RUN_INFO_NAME
    if not path.is_file() or path.is_symlink():
        return {}
    return _read_json_object(path)


def validate_checkpoint_dir(checkpoint: Path, *, allowed_symlink_root: Path | None = None) -> Path:
    """Validate that a local RLDX checkpoint directory is safe and structurally complete.

    Args:
        checkpoint: Local directory containing ``config.json`` and processor metadata.
        allowed_symlink_root: Optional cache root (e.g. HF Hub cache) within which symlinks are permitted.

    Returns:
        Resolved checkpoint directory path.

    Raises:
        FileNotFoundError: If required config or processor files are missing.
        ValueError: If symlinks escape *allowed_symlink_root* or paths are invalid.
    """
    resolved = checkpoint.expanduser().resolve(strict=True)
    if not resolved.is_dir():
        msg = f"RLDX checkpoint is not a directory: {resolved}"
        raise ValueError(msg)
    if not (resolved / "config.json").is_file():
        msg = f"RLDX checkpoint is missing config.json: {resolved}"
        raise FileNotFoundError(msg)

    proc_subdir = resolved / "processor"
    proc_root = proc_subdir if (proc_subdir / "processor_config.json").is_file() else resolved
    for required in ("processor_config.json", "statistics.json", "embodiment_id.json"):
        if not (proc_root / required).is_file():
            msg = f"RLDX checkpoint is missing required processor file {required!r} under {proc_root}."
            raise FileNotFoundError(msg)

    allowed_root = allowed_symlink_root.resolve(strict=True) if allowed_symlink_root is not None else None
    for item in resolved.rglob("*"):
        if item.is_symlink():
            target = item.resolve(strict=True)
            if allowed_root is None or not target.is_relative_to(allowed_root):
                msg = f"RLDX checkpoint contains disallowed symbolic link: {item}"
                raise ValueError(msg)
    return resolved


def write_native_package(
    checkpoint: Path,
    output: Path,
    *,
    io: IoSpec,
    embodiment_tag: str,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    allowed_symlink_root: Path | None = None,
    n_action_steps: int | None = None,
) -> Path:
    """Package a native RLDX checkpoint into a Physical AI Runtime package.

    Args:
        checkpoint: Validated local RLDX checkpoint directory.
        output: New package output directory (must not exist).
        io: Runtime <-> RLDX I/O mapping.
        embodiment_tag: Target embodiment tag.
        run_info: Optional training metadata.
        environment: Environment provenance for Tier 2 isolated native inference.
        allowed_symlink_root: Optional HF cache root where blob symlinks are allowed.
        n_action_steps: Optional action chunk trimming limit for Runtime inference.

    Returns:
        Completed Runtime package directory.
    """
    validated_ckpt = validate_checkpoint_dir(checkpoint, allowed_symlink_root=allowed_symlink_root)

    def populate(artifact: Path) -> dict[str, Any]:
        _copy_allowlisted(
            validated_ckpt,
            artifact / "model",
            _NATIVE_FILES,
            allowed_symlink_root=allowed_symlink_root,
        )
        return {
            "format": FORMAT_NATIVE,
            "model_dir": "model",
            "environment": dict(environment),
        }

    return _write_package(
        output,
        io=io,
        embodiment_tag=embodiment_tag,
        run_info=run_info,
        populate=populate,
        n_action_steps=n_action_steps,
    )


def write_openvino_package(
    openvino_dir: Path,
    output: Path,
    *,
    io: IoSpec,
    embodiment_tag: str,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    export_metadata: Mapping[str, Any],
    n_action_steps: int | None = None,
) -> Path:
    """Package compiled multi-part OpenVINO IR artifacts into a Tier 3 Runtime package.

    Args:
        openvino_dir: Staged directory produced by the OpenVINO export worker.
        output: New package output directory (must not exist).
        io: Runtime <-> RLDX I/O mapping.
        embodiment_tag: Exported embodiment tag.
        run_info: Optional training metadata.
        environment: Provenance of the export worker environment.
        export_metadata: Parity metrics, quantization mode, and input shapes.
        n_action_steps: Optional action chunk trimming limit for Runtime inference.

    Returns:
        Completed Runtime package directory.

    Raises:
        FileNotFoundError: If a required OpenVINO IR artifact is missing from *openvino_dir*.
    """
    resolved_ov = openvino_dir.expanduser().resolve(strict=True)
    for required in _REQUIRED_OPENVINO_FILES:
        candidate = resolved_ov / required
        if candidate.is_symlink() or not candidate.is_file():
            msg = f"OpenVINO export directory is missing required artifact {required!r}: {resolved_ov}"
            raise FileNotFoundError(msg)

    def populate(artifact: Path) -> dict[str, Any]:
        _copy_allowlisted(resolved_ov, artifact / "openvino", _OPENVINO_FILES)
        return {
            "format": FORMAT_OPENVINO,
            "model_dir": "openvino",
            "environment": dict(environment),
            "export": dict(export_metadata),
        }

    return _write_package(
        output,
        io=io,
        embodiment_tag=embodiment_tag,
        run_info=run_info,
        populate=populate,
        n_action_steps=n_action_steps,
    )


def load_descriptor(artifact: Path) -> dict[str, Any]:
    """Read and validate ``package.json`` inside a ``.rldx`` Runtime artifact folder.

    Args:
        artifact: Resolved ``.rldx`` directory inside a Runtime package.

    Returns:
        Validated descriptor mapping.

    Raises:
        FileNotFoundError: If ``package.json`` or its ``model_dir`` is missing.
        ValueError: If the descriptor is invalid or escapes the artifact directory.
    """
    resolved_artifact = artifact.expanduser().resolve(strict=True)
    if not resolved_artifact.is_dir():
        msg = f"RLDX artifact is not a directory: {resolved_artifact}"
        raise ValueError(msg)
    descriptor_path = resolved_artifact / DESCRIPTOR_NAME
    if descriptor_path.is_symlink() or not descriptor_path.is_file():
        msg = f"RLDX package descriptor not found: {descriptor_path}"
        raise FileNotFoundError(msg)

    descriptor = _read_json_object(descriptor_path)
    if descriptor.get("format_version") != FORMAT_VERSION:
        msg = f"Unsupported RLDX package format_version: {descriptor.get('format_version')!r}."
        raise ValueError(msg)
    fmt = descriptor.get("format")
    if fmt not in {FORMAT_NATIVE, FORMAT_OPENVINO}:
        msg = f"Unsupported RLDX package format: {fmt!r}."
        raise ValueError(msg)
    model_dir_raw = descriptor.get("model_dir")
    if not isinstance(model_dir_raw, str) or not model_dir_raw or ".." in Path(model_dir_raw).parts:
        msg = f"Invalid RLDX package model_dir: {model_dir_raw!r}."
        raise ValueError(msg)
    model_dir = (resolved_artifact / model_dir_raw).resolve(strict=True)
    if not model_dir.is_relative_to(resolved_artifact) or not model_dir.is_dir():
        msg = f"RLDX package model_dir escapes artifact directory or is missing: {model_dir_raw!r}."
        raise ValueError(msg)
    for item in resolved_artifact.rglob("*"):
        if item.is_symlink():
            msg = f"RLDX Runtime package cannot contain symbolic links: {item}"
            raise ValueError(msg)
    return descriptor


def _write_package(
    output: Path,
    *,
    io: IoSpec,
    embodiment_tag: str,
    run_info: Mapping[str, Any],
    populate: Callable[[Path], dict[str, Any]],
    n_action_steps: int | None = None,
) -> Path:
    output_candidate = Path(output).expanduser()
    if output_candidate.exists() or output_candidate.is_symlink():
        msg = f"Export directory already exists: {output_candidate}"
        raise FileExistsError(msg)
    package_root = output_candidate.resolve()
    package_root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".{package_root.name}.", dir=package_root.parent) as temporary:
        staged = Path(temporary) / "package"
        staged.mkdir()
        artifact = staged / ARTIFACT_NAME
        artifact.mkdir()
        extra = populate(artifact)
        descriptor: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "policy": POLICY,
            "embodiment_tag": embodiment_tag,
            "io": io.to_dict(),
            "run_info": dict(run_info),
            **extra,
        }
        if n_action_steps is not None:
            descriptor["n_action_steps"] = int(n_action_steps)
        (artifact / DESCRIPTOR_NAME).write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
        _write_manifest(staged, ARTIFACT_NAME)
        staged.rename(package_root)

    return package_root


def _write_manifest(package_root: Path, artifact_name: str) -> None:
    from physicalai.inference.manifest import (  # noqa: PLC0415
        ComponentSpec,
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    manifest = Manifest(
        policy=PolicySpec(name=POLICY, source=PolicySource()),
        model=ModelSpec(
            artifacts={BACKEND: artifact_name},
            callbacks=[ComponentSpec(class_path=_RESET_CALLBACK, init_args={})],
        ),
        metadata=MetadataSpec(created_by=DISTRIBUTION),
    )
    manifest.save(package_root / "manifest.json")


def _copy_allowlisted(
    source: Path,
    destination: Path,
    patterns: Iterable[str],
    *,
    allowed_symlink_root: Path | None = None,
) -> None:
    pattern_tuple = tuple(patterns)
    allowed_root = allowed_symlink_root.resolve(strict=True) if allowed_symlink_root is not None else None
    destination.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        rel_posix = relative.as_posix()
        if not any(fnmatch.fnmatch(rel_posix, pat) for pat in pattern_tuple):
            continue
        if item.is_symlink():
            target = item.resolve(strict=True)
            if allowed_root is None or not target.is_relative_to(allowed_root):
                msg = f"Disallowed symbolic link in source directory: {item}"
                raise ValueError(msg)
            src_file = target
        else:
            src_file = item
        if not src_file.is_file():
            continue
        dst_file = destination / relative
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)


def _read_json_object(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise TypeError(msg)
    return data


_PAIR_LEN = 2


def _parse_slice_bounds(start: object, end: object) -> tuple[int, int] | None:
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if isinstance(start, int) and isinstance(end, int) and start >= 0 and end > start:
        return (start, end)
    return None


def _parse_slices(raw: object, *, label: str) -> dict[str, tuple[int, int]]:
    if not isinstance(raw, Mapping) or not raw:
        msg = f"IoSpec {label!r} must be a non-empty mapping."
        raise ValueError(msg)
    result: dict[str, tuple[int, int]] = {}
    for key, spec in raw.items():
        if isinstance(spec, Mapping):
            start, end = spec.get("start"), spec.get("end")
        elif isinstance(spec, (list, tuple)) and len(spec) == _PAIR_LEN:
            start, end = spec[0], spec[1]
        else:
            msg = f"Invalid slice specification for {label}.{key!r}: {spec!r}."
            raise ValueError(msg)
        bounds = _parse_slice_bounds(start, end)
        if bounds is None:
            msg = f"Invalid slice bounds [{start!r}, {end!r}) for {label}.{key!r}."
            raise ValueError(msg)
        result[str(key)] = bounds
    return result


def _resolve_embodiment_key(mapping: Mapping[str, Any], embodiment_tag: str) -> str:
    candidates = (embodiment_tag, embodiment_tag.lower())
    for candidate in candidates:
        if candidate in mapping:
            return candidate
    available = ", ".join(sorted(mapping.keys()))
    msg = f"Embodiment tag {embodiment_tag!r} not found in checkpoint metadata (available: {available})."
    raise ValueError(msg)


def _modality_keys(modality_cfg: Mapping[str, Any], group: str) -> list[str]:
    entry = modality_cfg.get(group)
    if not isinstance(entry, Mapping):
        return []
    keys = entry.get("modality_keys")
    if not isinstance(keys, list):
        return []
    return [str(k) for k in keys]


def _contiguous_slices_from_stats(keys: list[str], group_stats: object) -> dict[str, tuple[int, int]]:
    if not keys:
        msg = "Modality group has no keys."
        raise ValueError(msg)
    stats_map = group_stats if isinstance(group_stats, Mapping) else {}
    slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for key in keys:
        stat_entry = stats_map.get(key) or stats_map.get(key.split(".", 1)[-1])
        width = 1
        if isinstance(stat_entry, Mapping):
            for field in ("mean", "min", "max", "q01", "q99"):
                values = stat_entry.get(field)
                if isinstance(values, list) and values:
                    width = len(values)
                    break
        slices[key] = (cursor, cursor + width)
        cursor += width
    return slices


__all__ = [
    "ARTIFACT_NAME",
    "ARTIFACT_SUFFIX",
    "BACKEND",
    "DESCRIPTOR_NAME",
    "FORMAT_NATIVE",
    "FORMAT_OPENVINO",
    "FORMAT_VERSION",
    "POLICY",
    "RUN_INFO_NAME",
    "IoSpec",
    "load_descriptor",
    "read_run_info",
    "validate_checkpoint_dir",
    "write_native_package",
    "write_openvino_package",
]
