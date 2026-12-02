# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine worker protocol edge cases against a stand-in framework.

The stand-in is a plugin distribution (a fake ``dist-info`` declaring a range of ``numpy``, the
"framework" package the worker reports) run by an external interpreter: this test's own Python.
Workers are real processes speaking the real protocol through ``physicalai_worker``.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from physicalai.engine import (
    WORKER_MODULE,
    Run,
    TrainingCancelledError,
    TrainingEngine,
    WorkerEnv,
    run_cli,
    run_worker,
    visible_devices,
)
from physicalai.engine._runner import WorkerProtocolError

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.regression

# The stand-in native trainer: one JSON log line per step, `seconds` apart, then an optional exit status.
TRAINER = """\
import json, sys, time
steps, seconds, status = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
print(json.dumps({"event": "start", "step": 0}), flush=True)
for step in range(1, steps + 1):
    time.sleep(seconds)
    print(json.dumps({"step": step, "loss": 1 / step, "lr": None}), flush=True)
    print("plain log line", flush=True)
raise SystemExit(status)
"""


class _Hooks:
    def __init__(self, stop_after: int | None = None) -> None:
        self.steps: list[tuple[int, int | None, dict[str, float]]] = []
        self.stop_after = stop_after

    def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
        self.steps.append((step, total, dict(metrics)))

    def should_stop(self) -> bool:
        return self.stop_after is not None and len(self.steps) >= self.stop_after


@pytest.fixture
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WorkerEnv:
    """Declare the stand-in plugin; its worker script is written by each test."""
    installed = version("numpy")
    dist_info = tmp_path / "site" / "standin_plugin-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.3\nName: standin-plugin\nVersion: 1.0\nRequires-Dist: numpy=={installed}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(dist_info.parent))
    project = tmp_path / "project"
    project.mkdir()
    return WorkerEnv(
        framework="standin",
        project=project,
        worker=tmp_path / "worker.py",
        distribution="standin-plugin",
        package="numpy",
    )


def _worker(env: WorkerEnv, body: str) -> None:
    lines = "\n".join(f"    {line}" for line in body.splitlines())
    Path(str(env.worker)).write_text(
        f"import sys\nimport physicalai_worker\n\ndef work():\n{lines}\n\nraise SystemExit(physicalai_worker.serve(work))\n",
        encoding="utf-8",
    )


def _trainer(steps: int, seconds: float = 0.0, status: int = 0) -> list[str]:
    return ["python", "-c", TRAINER, str(steps), str(seconds), str(status)]


def test_worker_script_reports_progress_and_its_run(stand_in: WorkerEnv, tmp_path: Path) -> None:
    """A worker script runs the native command for progress and returns the run's paths."""
    _worker(
        stand_in,
        f"physicalai_worker.run({_trainer(2)!r}, total=2, is_progress=lambda record: 'loss' in record)\n"
        "return {'output_dir': sys.argv[1], 'checkpoint': sys.argv[1] + '/last'}",
    )
    hooks = _Hooks()

    run = run_worker(stand_in, [str(tmp_path / "out")], device="cpu", hooks=hooks, interpreter=sys.executable)

    assert run == Run(framework="standin", output_dir=tmp_path / "out", checkpoint=tmp_path / "out" / "last")
    assert hooks.steps == [(1, 2, {"loss": 1.0}), (2, 2, {"loss": 0.5})]


def test_the_worker_module_runs_a_native_command_with_progress(stand_in: WorkerEnv) -> None:
    """``physicalai_worker`` as the worker script runs one native command; a plugin needs no script."""
    hooks = _Hooks()

    run = run_worker(stand_in, _trainer(2), device="cpu", hooks=hooks, worker=WORKER_MODULE, interpreter=sys.executable)

    assert run == Run(framework="standin", output_dir=None, checkpoint=None)
    # Every JSON line with an integer step is progress, with its numeric fields as metrics.
    assert hooks.steps == [(0, None, {}), (1, None, {"loss": 1.0}), (2, None, {"loss": 0.5})]


def test_a_framework_version_outside_the_plugin_range_never_starts_work(stand_in: WorkerEnv, tmp_path: Path) -> None:
    started = tmp_path / "started"
    _worker(stand_in, f"open({str(started)!r}, 'w').close()")
    metadata = next((tmp_path / "site").glob("*.dist-info")) / "METADATA"
    metadata.write_text(metadata.read_text(encoding="utf-8").replace("numpy==", "numpy!="), encoding="utf-8")

    with pytest.raises(WorkerProtocolError, match="outside the supported range"):
        run_worker(stand_in, [], device="cpu", interpreter=sys.executable)
    assert not started.exists()


def test_cancellation_stops_the_native_command_mid_run(stand_in: WorkerEnv) -> None:
    hooks = _Hooks(stop_after=2)
    started = time.monotonic()

    with pytest.raises(TrainingCancelledError) as cancelled:
        run_worker(
            stand_in,
            _trainer(100, seconds=0.2),
            device="cpu",
            hooks=hooks,
            worker=WORKER_MODULE,
            interpreter=sys.executable,
        )

    assert cancelled.value.step is not None
    assert cancelled.value.step >= 1
    assert time.monotonic() - started < 15  # The command would run for 20 s.


def test_a_worker_that_crashes_before_the_handshake_reports_its_output(stand_in: WorkerEnv) -> None:
    Path(str(stand_in.worker)).write_text("import standin_missing_dependency\n", encoding="utf-8")

    with pytest.raises(WorkerProtocolError, match="No module named 'standin_missing_dependency'"):
        run_worker(stand_in, [], device="cpu", interpreter=sys.executable)


def test_a_failed_native_command_is_reported_with_its_status(stand_in: WorkerEnv) -> None:
    hooks = _Hooks()

    with pytest.raises(RuntimeError, match="CalledProcessError.*exit status 3"):
        run_worker(stand_in, _trainer(1, status=3), device="cpu", hooks=hooks, worker=WORKER_MODULE, interpreter=sys.executable)
    assert hooks.steps == [(0, None, {}), (1, None, {"loss": 1.0})]


def test_command_line_runs_inherit_streams_and_return_the_native_status(
    stand_in: WorkerEnv,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """``TrainingEngine.cli`` runs the native command; without a host, a worker script reports nothing."""
    _worker(stand_in, "print('hosted', physicalai_worker.hosted(), flush=True)\nphysicalai_worker.run(['python', '-c', 'raise SystemExit(4)'])")


    class StandIn(TrainingEngine):  # Abstract; its class methods still run.
        framework = "standin"
        env = stand_in
        native_cli = "python"

    assert StandIn.cli(["-c", "print('native'); raise SystemExit(5)"], interpreter=sys.executable) == 5
    assert run_cli(stand_in, [], worker=stand_in.worker, interpreter=sys.executable) == 4
    assert capfd.readouterr().out == "native\nhosted False\n"



def test_visible_devices_expose_only_the_selected_gpu(
    stand_in: WorkerEnv,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cuda:1`` is the caller's second visible GPU, and the worker sees it as ``cuda``."""
    seen = tmp_path / "seen.json"
    _worker(
        stand_in,
        "import json, os\n"
        f"open({str(seen)!r}, 'w').write(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], os.environ['PHYSICALAI_WORKER_DEVICE']]))",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

    run_worker(stand_in, [], device="cuda", interpreter=sys.executable, extra_env=visible_devices("cuda:1"))

    assert json.loads(seen.read_text(encoding="utf-8")) == ["5", "cuda"]
