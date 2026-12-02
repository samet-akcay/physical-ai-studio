# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker side of the engine protocol, importable from every worker script as ``physicalai_worker``.

:func:`physicalai.engine.run_worker` and :func:`physicalai.engine.run_cli` pass this module to
``physicalai.isolate`` as a helper, so worker environments need nothing installed for it. Standard
library only, Python 3.10+, as worker environments may pin an older Python than the host::

    import physicalai_worker


    def train() -> dict:
        physicalai_worker.run(["python", "-m", "framework.train", *args], total=steps)
        return {"output_dir": output_dir, "checkpoint": checkpoint}


    raise SystemExit(physicalai_worker.serve(train))

In-process trainers report with :func:`progress`, poll :data:`cancelled`, and raise :class:`CancelledError`.
Launched by :func:`~physicalai.engine.run_cli` instead, the same script runs with inherited streams and
no host protocol: :func:`hosted` is false, :func:`progress` does nothing, and :func:`serve` returns the
native exit status.

Run as a script, ``physicalai_worker.py COMMAND...`` runs one native command through :func:`run`;
:func:`~physicalai.engine.run_cli` uses it for native command lines.

A script that starts itself again, for example once per GPU under ``torchrun``, imports this
module only in the process isolate started: processes started with a fresh interpreter do not
see helper modules. Pass ``PYTHONPATH=os.path.dirname(physicalai_worker.__file__)`` to them if
they need it, and note that they inherit ``PHYSICALAI_WORKER_PROTOCOL_FD``, so :func:`hosted`
is true in them too; report progress from one process only.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Runs the caller's argv list, shell disabled.  # nosec B404
import sys
import threading
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

PROTOCOL_VERSION = 1
_PREFIX = bytes([30]) + b"physicalai-worker "
_FD_VARIABLE = "PHYSICALAI_WORKER_PROTOCOL_FD"
cancelled = threading.Event()
"""Set once the host asks the worker to stop."""
_processes: list[subprocess.Popen[str]] = []


class CancelledError(Exception):
    """Raised by the work function to report that it stopped at *step* on the host's request."""

    def __init__(self, step: int | None = None) -> None:
        """Record the last completed step."""
        super().__init__(f"Cancelled at step {step}.")
        self.step = step


def hosted() -> bool:
    """Return whether a host listens over the engine protocol, as opposed to a command-line run."""
    return _FD_VARIABLE in os.environ


def send(message: Mapping[str, Any]) -> None:
    """Send one protocol event to the host; does nothing without one."""
    if not hosted():
        return
    payload = _PREFIX + json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    descriptor = int(os.environ[_FD_VARIABLE])
    while payload:
        payload = payload[os.write(descriptor, payload) :]


def progress(step: int, total: int | None = None, metrics: Mapping[str, Any] | None = None) -> None:
    """Report a completed step; metrics that are not finite numbers are dropped."""
    numbers = {
        name: float(value)
        for name, value in (metrics or {}).items()
        if isinstance(name, str) and type(value) in {int, float} and math.isfinite(value)
    }
    send({"type": "progress", "step": step, "total": total, "metrics": numbers})


def serve(work: Callable[[], Mapping[str, Any] | None]) -> int:
    """Complete the handshake, run *work*, and report its result, cancellation or failure.

    The host checks the reported version first, so a rejected or cancelled worker never starts *work*.
    Without a host, *work* runs directly; a failed :func:`run` command's status becomes the exit status.

    Args:
        work: Does the job and returns the result fields, ``output_dir`` and ``checkpoint``, or nothing.

    Returns:
        The exit status for the worker process.
    """
    if not hosted():
        return _run_locally(work)
    refused = _handshake()
    if refused is not None:
        return refused
    threading.Thread(target=_listen, name="physicalai-worker-cancel", daemon=True).start()
    try:
        result = work()
    except CancelledError as exc:
        send({"type": "cancelled", "step": exc.step})
        return 130
    except SystemExit as exc:
        return _exited(exc)
    except Exception as exc:  # ruff: ignore[blind-except]  # Every failure is reported over the protocol.
        traceback.print_exc()
        send({"type": "error", "error": type(exc).__name__, "message": str(exc)})
        return 1
    send({"type": "result", **(result or {})})
    return 0


def _run_locally(work: Callable[[], Mapping[str, Any] | None]) -> int:
    try:
        work()
    except CancelledError:
        return 130
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    return 0


def _handshake() -> int | None:
    """Report the framework version and wait for the host to accept it.

    Returns:
        ``None`` once accepted, otherwise the worker's exit status.
    """
    package = os.environ["PHYSICALAI_WORKER_PACKAGE"]
    send({
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "framework": os.environ["PHYSICALAI_WORKER_FRAMEWORK"],
        "package": package,
        "version": importlib.metadata.version(package),
    })
    answer = _control(sys.stdin.readline())
    if answer == "cancel":
        send({"type": "cancelled", "step": None})
        return 130
    if answer != "ack":
        send({"type": "error", "error": "WorkerHandshakeError", "message": "The host did not accept the handshake."})
        return 1
    return None


def _exited(exc: SystemExit) -> int:
    # Native command-line entry points exit; a clean exit is a result without paths.
    if exc.code in {0, None}:
        send({"type": "result"})
        return 0
    send({"type": "error", "error": "SystemExit", "message": str(exc.code)})
    return exc.code if isinstance(exc.code, int) else 1


def run(
    command: Sequence[str],
    *,
    total: int | None = None,
    is_progress: Callable[[dict[str, Any]], bool] | None = None,
    **popen: Any,  # ruff: ignore[any-type]  # Forwarded to subprocess.Popen.
) -> None:
    """Run a native command, forward its output, and report its JSON log lines as progress.

    ``python`` as the first argument runs this environment's interpreter, and a bare command name
    is looked up next to it first, among the environment's console scripts. Each stdout line that
    is a JSON object with an integer ``step`` and passes *is_progress* becomes a progress event
    whose metrics are the object's other numeric fields. Cancellation terminates the command.
    Without a host, the command inherits stdout.

    Raises:
        CancelledError: If the host cancelled the command.
        subprocess.CalledProcessError: If the command failed.
    """
    argv = [_executable(command[0]), *command[1:]]
    if not hosted():
        returncode = subprocess.call(argv, **popen)  # ruff: ignore[subprocess-without-shell-equals-true]  # nosec B603
        if returncode:
            raise subprocess.CalledProcessError(returncode, argv)
        return
    # A stray non-UTF-8 byte in a log line must not fail the run.
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, errors="replace", **popen)  # ruff: ignore[subprocess-without-shell-equals-true]  # nosec B603
    _processes.append(process)
    if cancelled.is_set():
        process.terminate()
    step = None
    try:
        for line in process.stdout or ():
            sys.stdout.write(line)  # The host forwards worker stdout to its log.
            sys.stdout.flush()
            record = _json(line)
            if (
                isinstance(record, dict)
                and type(record.get("step")) is int
                and (is_progress is None or is_progress(record))
            ):
                step = record["step"]
                progress(step, total, {name: value for name, value in record.items() if name != "step"})
        returncode = process.wait()
    finally:
        _processes.remove(process)
    if cancelled.is_set():
        raise CancelledError(step)
    if returncode:
        raise subprocess.CalledProcessError(returncode, argv)


def _executable(name: str) -> str:
    if name == "python":
        return sys.executable
    local = Path(sys.executable).parent / name
    return str(local) if os.sep not in name and local.is_file() else name


def _listen() -> None:
    for line in sys.stdin:
        if _control(line) == "cancel":
            cancelled.set()
            for process in _processes:
                process.terminate()


def _control(line: str) -> str | None:
    message = _json(line)
    return message.get("type") if isinstance(message, dict) else None


def _json(line: str) -> Any:  # ruff: ignore[any-type]  # Any JSON value.
    try:
        return json.loads(line)
    except ValueError:
        return None


def _main(command: Sequence[str]) -> int:
    if not command:
        print("usage: physicalai_worker.py COMMAND [ARGUMENT...]", file=sys.stderr)  # ruff: ignore[print]
        return 2
    return serve(lambda: run(command))


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
