# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run RLDX OpenVINO multi-part export inside the isolated CPU Python 3.10 worker."""

from __future__ import annotations

import importlib.metadata
import json
import os
import select
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

_PROTOCOL_VERSION = 1
_PROTOCOL_PREFIX = bytes([30]) + b"physicalai-worker "
_ACK_TIMEOUT_SECONDS = 60.0
_ENABLEMENT_OV_DIR_ENV = "PHYSICALAI_RLDX_ENABLEMENT_OV_DIR"
_ENABLEMENT_OV_PACKAGE = "physicalai_rldx_policy_plugin._enablements.openvino"
EXPORT_RECORD_NAME = "physicalai_export.json"


def _send(message: dict[str, object]) -> None:
    payload = _PROTOCOL_PREFIX + json.dumps(message, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    file_descriptor = int(os.environ["PHYSICALAI_WORKER_PROTOCOL_FD"])
    while payload:
        payload = payload[os.write(file_descriptor, payload) :]


def _wait_for_host_acknowledgement() -> str:
    deadline = time.monotonic() + _ACK_TIMEOUT_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            readable, _, _ = select.select([sys.stdin], [], [], min(remaining, 0.5))
        except (OSError, ValueError):
            return "closed"
        if not readable:
            continue
        line = sys.stdin.buffer.readline()
        if not line:
            return "closed"
        try:
            control = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(control, dict) and control.get("type") in {"ack", "cancel"}:
            return str(control["type"])
    return "closed"


def _stage_openvino_enablement(staging_root: Path) -> str | None:
    source_raw = os.environ.get(_ENABLEMENT_OV_DIR_ENV)
    if not source_raw:
        return None
    source = Path(source_raw).expanduser().resolve()
    if not source.is_dir():
        msg = f"RLDX OpenVINO enablement directory not found: {source}"
        raise FileNotFoundError(msg)
    for item in source.rglob("*"):
        if item.is_symlink():
            msg = f"RLDX OpenVINO enablement contains symbolic link: {item}"
            raise ValueError(msg)
    package_parts = _ENABLEMENT_OV_PACKAGE.split(".")
    parent = staging_root
    for part in package_parts[:-1]:
        parent /= part
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "__init__.py").write_text("", encoding="utf-8")
    destination = parent / package_parts[-1]
    shutil.copytree(source, destination)
    return str(staging_root)


def _run_export(request_json: str) -> Path:
    request = json.loads(request_json)
    os.environ["RLDX_ATTN_IMPL"] = "sdpa"

    added_sys_path: str | None = None
    with tempfile.TemporaryDirectory(prefix="physicalai-rldx-ov-enablement-") as staging:
        staged_parent = _stage_openvino_enablement(Path(staging))
        if staged_parent is not None:
            sys.path.insert(0, staged_parent)
            added_sys_path = staged_parent
        try:
            from physicalai_rldx_policy_plugin._enablements.openvino.exporter import (
                export_rldx_checkpoint_to_openvino,
            )

            raw_image_size = request.get("image_size")
            image_size = (int(raw_image_size[0]), int(raw_image_size[1])) if raw_image_size else None
            artifacts = export_rldx_checkpoint_to_openvino(
                model_path=request["model_path"],
                output_dir=request["output_dir"],
                embodiment_tag=request.get("embodiment_tag", "GENERAL_EMBODIMENT"),
                task=request.get("task", "perform the manipulation task"),
                max_prompt_tokens=int(request.get("max_prompt_tokens", 64)),
                image_size=image_size,
                quantize=request.get("quantize"),
                ov_device=request.get("device", "CPU"),
                num_inference_timesteps=request.get("num_inference_timesteps"),
                tolerance=float(request.get("tolerance", 0.075)),
                f16_safe_residual_scale=float(request.get("f16_safe_residual_scale", 16.0)),
                seed=int(request.get("seed", 1000)),
                trust_remote_code=bool(request.get("trust_remote_code", False)),
            )
            record = {
                "parts": list(artifacts.parts),
                "quantize": artifacts.quantize,
                "device": artifacts.device,
                "verification": {
                    "max_abs_diff": artifacts.max_abs_diff,
                    "mean_abs_diff": artifacts.mean_abs_diff,
                    "tolerance": artifacts.tolerance,
                },
            }
            (artifacts.output_dir / EXPORT_RECORD_NAME).write_text(
                json.dumps(record, indent=2) + "\n",
                encoding="utf-8",
            )
            return artifacts.output_dir
        finally:
            if added_sys_path is not None and added_sys_path in sys.path:
                sys.path.remove(added_sys_path)


def _run(arguments: list[str]) -> int:
    framework = os.environ["PHYSICALAI_WORKER_FRAMEWORK"]
    package = os.environ["PHYSICALAI_WORKER_PACKAGE"]
    _send(
        {
            "type": "hello",
            "protocol": _PROTOCOL_VERSION,
            "framework": framework,
            "package": package,
            "version": importlib.metadata.version(package),
        },
    )
    answer = _wait_for_host_acknowledgement()
    if answer == "cancel":
        _send({"type": "cancelled", "step": None})
        return 130
    if answer != "ack":
        _send({"type": "error", "error": "WorkerHandshakeError", "message": "The host did not accept the handshake."})
        return 1

    if not arguments:
        _send({"type": "error", "error": "ValueError", "message": "Missing JSON export request argument."})
        return 2

    try:
        output_dir = _run_export(arguments[0])
    except Exception as exc:  # noqa: BLE001
        _send({"type": "error", "error": type(exc).__name__, "message": str(exc)})
        traceback.print_exc(file=sys.stderr)
        return 1
    else:
        _send({"type": "result", "output_dir": str(output_dir), "checkpoint": str(output_dir)})
        return 0


def main() -> int:
    """Execute the isolated RLDX OpenVINO export worker.

    Returns:
        Process exit code.
    """
    return _run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
