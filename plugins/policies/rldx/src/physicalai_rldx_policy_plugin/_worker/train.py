# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run upstream ``RLWRLD/RLDX-1`` training inside an isolated Python 3.10 worker environment."""

from __future__ import annotations

import importlib.metadata
import json
import os
import runpy
import select
import sys
import threading
import time
import traceback
from pathlib import Path

_PROTOCOL_VERSION = 1
_PROTOCOL_PREFIX = bytes([30]) + b"physicalai-worker "
_NATIVE_CLI_VARIABLE = "PHYSICALAI_RLDX_NATIVE_CLI"
_ACK_TIMEOUT_SECONDS = 60.0
_CANCEL_EVENT = threading.Event()
_CANCEL_LISTENER_STOP = threading.Event()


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


def _listen_for_cancellation() -> None:
    while not _CANCEL_LISTENER_STOP.is_set():
        try:
            readable, _, _ = select.select([sys.stdin], [], [], 0.1)
        except (OSError, ValueError):
            return
        if not readable:
            continue
        line = sys.stdin.buffer.readline()
        if not line:
            return
        try:
            control = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(control, dict) and control.get("type") == "cancel":
            _CANCEL_EVENT.set()
            return


def _extract_output_dir(arguments: list[str]) -> Path | None:
    for idx, arg in enumerate(arguments):
        if arg.startswith("--output-dir="):
            return Path(arg.split("=", 1)[1]).expanduser()
        if arg == "--output-dir" and idx + 1 < len(arguments):
            return Path(arguments[idx + 1]).expanduser()
    return None


def _find_latest_checkpoint(output_dir: Path | None) -> Path | None:
    if output_dir is None or not output_dir.is_dir():
        return None
    if (output_dir / "config.json").is_file():
        return output_dir
    candidates: list[Path] = []
    for pattern in ("checkpoint-*", "*/checkpoint-*"):
        candidates.extend(p for p in output_dir.glob(pattern) if p.is_dir() and (p / "config.json").is_file())
    if not candidates:
        return None
    candidates.sort(
        key=lambda p: (
            int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
            p.stat().st_mtime,
        ),
    )
    return candidates[-1]


def _free_tcp_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _extract_num_gpus(arguments: list[str]) -> int:
    for idx, arg in enumerate(arguments):
        if arg.startswith("--num-gpus="):
            val = arg.split("=", 1)[1]
            if val.isdigit():
                return max(1, int(val))
        if arg == "--num-gpus" and idx + 1 < len(arguments) and arguments[idx + 1].isdigit():
            return max(1, int(arguments[idx + 1]))
    return 1


def _run_launch_train(arguments: list[str]) -> dict[str, str | None]:
    import importlib.util
    import subprocess  # noqa: S404  # Launches torchrun for multi-GPU training; shell=False.  # nosec B404

    if importlib.util.find_spec("flash_attn") is None:
        os.environ.setdefault("RLDX_ATTN_IMPL", "sdpa")

    project_raw = os.environ.get("PHYSICALAI_WORKER_PROJECT")
    if project_raw:
        project_root = Path(project_raw).expanduser().resolve()
        script = project_root / "rldx" / "experiment" / "launch_train.py"
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        existing_py_path = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = (
            f"{project_root}{os.pathsep}{existing_py_path}" if existing_py_path else str(project_root)
        )
    else:
        import rldx.experiment.launch_train as launch_mod

        script = Path(launch_mod.__file__).resolve()

    num_gpus = _extract_num_gpus(arguments)
    if num_gpus > 1 and "WORLD_SIZE" not in os.environ:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={num_gpus}",
            str(script),
            *arguments,
        ]
        subprocess.run(cmd, check=True, shell=False)  # noqa: S603  # nosec B603
    else:
        # DeepSpeed requires torch.distributed env vars even for 1 GPU to avoid importing mpi4py.
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_free_tcp_port()))

        original_argv = sys.argv
        sys.argv = [str(script), *arguments]
        try:
            runpy.run_path(str(script), run_name="__main__")
        finally:
            sys.argv = original_argv

    output_dir = _extract_output_dir(arguments)
    checkpoint = _find_latest_checkpoint(output_dir)
    return {
        "output_dir": str(output_dir.resolve()) if output_dir is not None and output_dir.exists() else None,
        "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
    }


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

    _CANCEL_EVENT.clear()
    _CANCEL_LISTENER_STOP.clear()
    listener = threading.Thread(target=_listen_for_cancellation, name="rldx-worker-control", daemon=True)
    listener.start()
    try:
        result = _run_launch_train(arguments)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code == 0:
            _send({"type": "result", "output_dir": None, "checkpoint": None})
            return 0
        _send({"type": "error", "error": "SystemExit", "message": str(exc.code)})
        return code
    except Exception as exc:  # noqa: BLE001
        _send({"type": "error", "error": type(exc).__name__, "message": str(exc)})
        traceback.print_exc(file=sys.stderr)
        return 1
    else:
        _send({"type": "result", **result})
        return 0
    finally:
        _CANCEL_LISTENER_STOP.set()
        listener.join(timeout=1.0)


def main() -> int:
    """Execute upstream ``rldx/experiment/launch_train.py`` with optional worker protocol.

    Returns:
        Process exit code.
    """
    if os.environ.get(_NATIVE_CLI_VARIABLE) == "1":
        _run_launch_train(sys.argv[1:])
        return 0
    return _run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
