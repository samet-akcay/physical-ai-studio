# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RLWRLD RLDX-1 / RLDX-1.1 repository engine for Physical AI."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess  # noqa: S404  # Native CLI passthrough; shell=False.  # nosec B404
import tempfile
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import Enablement, Run, TrainHooks, TrainingEngine, WorkerEnv, run_worker

from . import environments
from .config import RLDXExportOptions, RLDXTrainConfig
from .environments import (
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    FRAMEWORK,
    POLICY,
    export_worker_env,
    native_worker_env,
    openvino_enablement,
    openvino_enablement_resource,
)
from .package import (
    IoSpec,
    read_run_info,
    validate_checkpoint_dir,
    write_native_package,
    write_openvino_package,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_NATIVE_CLI_VARIABLE = "PHYSICALAI_RLDX_NATIVE_CLI"
_ENABLEMENT_OV_DIR_ENV = "PHYSICALAI_RLDX_ENABLEMENT_OV_DIR"
_EXPORT_RECORD = "physicalai_export.json"
_EXPORT_BACKENDS = frozenset({FORMAT_NATIVE, FORMAT_OPENVINO})

_NATIVE_ENV = native_worker_env()
_EXPORT_ENV = export_worker_env()
_OPENVINO_ENABLEMENT = openvino_enablement()


class RLDXEngine(TrainingEngine):
    """Train, package, and OpenVINO-export RLWRLD RLDX-1 / RLDX-1.1 policies.

    - **Training** runs upstream ``rldx/experiment/launch_train.py`` inside the pinned Python 3.10
      ``default`` environment (``RLWRLD/RLDX-1@v1.1.0``).
    - **Native export** (``backend="native"``) packages the checkpoint for Tier 2 isolated
      inference through :class:`~physicalai_rldx_policy_plugin.runtime.RLDXRuntimeAdapter`.
    - **OpenVINO export** (``backend="openvino"``) runs the ``openvino`` enablement inside the
      CPU-only Python 3.10 ``export`` environment (``RLDX_ATTN_IMPL=sdpa``, no ``flash-attn``)
      to compile portable multi-part OpenVINO IR + optional NNCF compression for Tier 3
      torch-free inference on Intel CPU / iGPU / dGPU / NPU.
    """

    framework: ClassVar[str] = FRAMEWORK
    env: ClassVar[WorkerEnv | None] = _NATIVE_ENV
    training_accelerators: ClassVar[tuple[str, ...]] = ("cuda",)
    stock_export_formats: ClassVar[tuple[str, ...]] = (FORMAT_NATIVE,)
    enablements: ClassVar[tuple[Enablement, ...]] = (_OPENVINO_ENABLEMENT,)

    def __init__(
        self,
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        """Create an RLDX engine instance.

        Args:
            interpreter: Optional user-managed Python 3.10 executable for the ``default`` env.
            project: Optional local ``RLWRLD/RLDX-1`` checkout paired with *interpreter*.
            device: ``"auto"``, ``"cuda"``, or ``"cuda:N"`` for training.
        """
        self._interpreter = Path(interpreter).expanduser() if interpreter is not None else None
        self._project = Path(project).expanduser() if project is not None else None
        self._device_env = _cuda_device_env(device)

    def train(self, config: RLDXTrainConfig | Sequence[str], hooks: TrainHooks | None = None) -> Run:
        """Fine-tune RLDX using upstream ``launch_train.py`` in the isolated ``default`` env.

        Args:
            config: Typed :class:`RLDXTrainConfig` or raw ``launch_train.py`` CLI arguments.
            hooks: Optional progress and cancellation hooks.

        Returns:
            Native :class:`Run` with output directory and final checkpoint path.
        """
        argv = config.to_argv() if isinstance(config, RLDXTrainConfig) else [str(token) for token in config]
        extra_env = dict(self._device_env)
        if self._project is not None:
            extra_env[environments.PROJECT_ENV] = str(self._project)
        return run_worker(
            _NATIVE_ENV,
            argv,
            device="cuda",
            hooks=hooks,
            accelerator="cuda",
            interpreter=self._interpreter,
            worker=environments.train_worker_resource(),
            extra_env=extra_env,
        )

    @classmethod
    def cli(cls, argv: Sequence[str], *, interpreter: str | Path | None = None) -> int:
        """Run upstream ``rldx/experiment/launch_train.py`` with inherited streams and exit code.

        Returns:
            Exit code of the native RLDX training command.
        """
        python, project, _ = environments.resolve(_NATIVE_ENV, accelerator="cuda", interpreter=interpreter)
        child_env = {**os.environ, _NATIVE_CLI_VARIABLE: "1"}
        if project is not None:
            child_env[environments.PROJECT_ENV] = str(project)
        with resources.as_file(environments.train_worker_resource()) as worker:
            return subprocess.call(  # noqa: S603  # nosec B603
                [str(python), str(worker), *argv],
                env=child_env,
                shell=False,
            )

    @classmethod
    def run(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
        device: str,
        hooks: TrainHooks | None = None,
        interpreter: str | Path | None = None,
    ) -> Run:
        """Run headless fine-tuning with Studio-owned dataset, output directory, and device.

        Returns:
            Native :class:`Run` with output directory and final checkpoint path.
        """
        config = RLDXTrainConfig.from_settings(dict(settings), dataset=dataset, output_dir=output_dir)
        return cls(interpreter=interpreter, device=device).train(config, hooks=hooks)

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = FORMAT_NATIVE,
        *,
        options: RLDXExportOptions | None = None,
        interpreter: str | Path | None = None,
        **export_options: Any,  # noqa: ANN401  # Forwarded to RLDXExportOptions(**export_options).
    ) -> Path:
        """Export or package an RLDX checkpoint for Physical AI Runtime inference.

        Both ``Engine.create("rldx").export(..., backend="openvino", quantize="int8")`` (kwargs)
        and typed ``RLDXEngine.export(..., options=RLDXExportOptions(...))`` are supported.

        Args:
            source: Trained :class:`Run`, local checkpoint directory, or Hugging Face Hub ``repo_id``.
            output_path: Destination Runtime package directory (must not already exist).
            backend: ``"native"`` (default) or ``"openvino"``.
            options: Optional typed :class:`RLDXExportOptions`.
            interpreter: Optional user-managed Python 3.10 interpreter for OpenVINO export.
            **export_options: Keyword arguments forwarded to :class:`RLDXExportOptions`.

        Returns:
            Completed Runtime package directory.

        Raises:
            ValueError: If *backend* is unsupported or both *options* and keyword options are passed.
        """
        selected = FORMAT_NATIVE if backend is None else backend
        if selected not in _EXPORT_BACKENDS:
            supported = ", ".join(sorted(_EXPORT_BACKENDS))
            msg = f"{cls.framework} supports export backends ({supported}), got {backend!r}."
            raise ValueError(msg)
        if options is not None and export_options:
            msg = "Pass either `options=RLDXExportOptions(...)` or keyword export options, not both."
            raise ValueError(msg)

        resolved_options = options if options is not None else RLDXExportOptions(**export_options)
        if selected == FORMAT_NATIVE:
            return cls.export_native(source, output_path, options=resolved_options)
        return cls.export_openvino(source, output_path, options=resolved_options, interpreter=interpreter)

    @classmethod
    def export_native(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        *,
        options: RLDXExportOptions | None = None,
    ) -> Path:
        """Package a native RLDX checkpoint into a Tier 2 Runtime package.

        Returns:
            Completed Runtime package directory.
        """
        opts = options or RLDXExportOptions()
        ckpt_dir, symlink_root = _resolve_checkpoint_source(source, revision=opts.revision)
        io = _resolve_io_spec(ckpt_dir, opts)
        return write_native_package(
            ckpt_dir,
            Path(output_path),
            io=io,
            embodiment_tag=opts.embodiment_tag,
            run_info=read_run_info(ckpt_dir),
            environment=environments.provenance(_NATIVE_ENV),
            allowed_symlink_root=symlink_root,
            n_action_steps=opts.n_action_steps,
        )

    @classmethod
    def export_openvino(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        *,
        options: RLDXExportOptions | None = None,
        interpreter: str | Path | None = None,
    ) -> Path:
        """Compile an RLDX checkpoint to multi-part OpenVINO IR inside the isolated export env.

        Returns:
            Completed Tier 3 OpenVINO Runtime package directory.

        Raises:
            FileExistsError: If *output_path* already exists.
        """
        opts = options or RLDXExportOptions()
        ckpt_dir, _symlink_root = _resolve_checkpoint_source(source, revision=opts.revision)
        io = _resolve_io_spec(ckpt_dir, opts)

        output_candidate = Path(output_path).expanduser()
        if output_candidate.exists() or output_candidate.is_symlink():
            msg = f"Export directory already exists: {output_candidate}"
            raise FileExistsError(msg)
        package_root = output_candidate.resolve()
        package_root.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix=f".{package_root.name}-ov-export-", dir=package_root.parent) as staging:
            ov_stage = Path(staging) / "openvino"
            request = {
                "model_path": str(ckpt_dir),
                "output_dir": str(ov_stage),
                "embodiment_tag": opts.embodiment_tag,
                "task": opts.task,
                "max_prompt_tokens": opts.max_prompt_tokens,
                "image_size": list(opts.image_size) if opts.image_size is not None else None,
                "quantize": opts.quantize,
                "device": opts.device,
                "num_inference_timesteps": opts.num_inference_timesteps,
                "tolerance": opts.effective_tolerance(),
                "f16_safe_residual_scale": opts.f16_safe_residual_scale,
                "seed": opts.seed,
                "trust_remote_code": opts.trust_remote_code,
            }
            with resources.as_file(openvino_enablement_resource()) as ov_dir:
                run_worker(
                    _EXPORT_ENV,
                    [json.dumps(request, separators=(",", ":"))],
                    device="cpu",
                    accelerator="cpu",
                    interpreter=interpreter,
                    worker=environments.export_worker_resource(),
                    extra_env={_ENABLEMENT_OV_DIR_ENV: str(ov_dir)},
                )

            record_path = ov_stage / _EXPORT_RECORD
            export_record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
            return write_openvino_package(
                ov_stage,
                package_root,
                io=io,
                embodiment_tag=opts.embodiment_tag,
                run_info=read_run_info(ckpt_dir),
                environment=environments.provenance(_EXPORT_ENV),
                export_metadata=export_record,
                n_action_steps=opts.n_action_steps,
            )

    @classmethod
    def policies(cls) -> list[str]:
        """Return policy identifiers exposed by the RLDX repository plugin."""
        return [POLICY]

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Return the JSON schema for :class:`RLDXTrainConfig`.

        Raises:
            ValueError: If *policy* is not ``"rldx"``.
        """
        if policy != POLICY:
            msg = f"Unknown RLDX policy {policy!r}; expected {POLICY!r}."
            raise ValueError(msg)
        from pydantic import TypeAdapter  # noqa: PLC0415

        return TypeAdapter(RLDXTrainConfig).json_schema()


def _resolve_checkpoint_source(source: Run | str | Path, *, revision: str | None = None) -> tuple[Path, Path | None]:
    if isinstance(source, str) and not Path(source).expanduser().exists() and _HUB_REPO_RE.fullmatch(source):
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        if revision is None:
            logger.warning(
                "Downloading RLDX checkpoint %s without a pinned revision; "
                "pass revision=<commit_sha> for reproducibility.",
                source,
            )
        snapshot_dir = Path(snapshot_download(repo_id=source, revision=revision)).resolve(strict=True)  # nosec B615
        cache_root = snapshot_dir.parent.parent.parent if snapshot_dir.parent.name == "snapshots" else None
        return validate_checkpoint_dir(snapshot_dir, allowed_symlink_root=cache_root), cache_root

    if isinstance(source, (str, Path)):
        raw_path = Path(source).expanduser()
    else:
        if getattr(source, "framework", None) != FRAMEWORK:
            msg = f"Source Run must belong to framework {FRAMEWORK!r}, got {getattr(source, 'framework', None)!r}."
            raise ValueError(msg)
        checkpoint = getattr(source, "checkpoint", None)
        if not isinstance(checkpoint, (str, Path)):
            msg = "The RLDX Run has no checkpoint path to export."
            raise TypeError(msg)
        raw_path = Path(checkpoint).expanduser()

    resolved = raw_path.resolve(strict=True)
    if resolved.is_file() and resolved.name == "config.json":
        resolved = resolved.parent
    return validate_checkpoint_dir(resolved), None


def _resolve_io_spec(checkpoint_dir: Path, options: RLDXExportOptions) -> IoSpec:
    if options.dataset_path is not None:
        modality_path = Path(options.dataset_path).expanduser().resolve(strict=True) / "meta" / "modality.json"
        if not modality_path.is_file():
            msg = f"Dataset modality.json not found at {modality_path}."
            raise FileNotFoundError(msg)
        return IoSpec.from_modality(modality_path)
    return IoSpec.from_checkpoint_metadata(checkpoint_dir, options.embodiment_tag)


def _cuda_device_env(device: str) -> dict[str, str]:
    normalized = device.strip().lower()
    if normalized in {"", "auto", "cuda"}:
        return {}
    if normalized.startswith("cuda:"):
        index = normalized.split(":", 1)[1]
        if not index.isdigit():
            msg = f"Invalid CUDA device {device!r}; expected 'cuda' or 'cuda:<index>'."
            raise ValueError(msg)
        return {"CUDA_VISIBLE_DEVICES": index}
    msg = f"RLDX training requires CUDA (got device={device!r}); choose 'auto', 'cuda', or 'cuda:<index>'."
    raise ValueError(msg)


__all__ = ["RLDXEngine", "RLDXExportOptions", "RLDXTrainConfig"]
