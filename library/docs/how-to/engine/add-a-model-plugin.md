# Add a Model Plugin

A model plugin lets Studio train a framework's or repository's model with its own trainer, and Runtime run the
result. The shared pieces live in `physicalai.engine` (training, in `physicalai-train`) and in Runtime
(`physicalai.isolate` and `physicalai.inference.isolated`), so a plugin holds
only what is specific to its model. The LeRobot plugin (`plugins/policies/lerobot`) is a complete example: it
trains in process through a worker script and runs inference in the Runtime process. See [Native Framework Engines](../../explanation/policy/engine-and-frameworks.md) for the
concepts.

## Minimal pieces

| Piece             | What the plugin writes                                                                                                            | Shared code it uses                                                                       |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Locked env        | `env/pyproject.toml` and `uv.lock` pinning the framework, or a `GitProject` at a commit; one `WorkerEnv`                          | `physicalai.isolate` prepares and caches it; the engine checks the locked version         |
| Training glue     | A `TrainingEngine` subclass (`policies()`, `config_schema()`, `run()`, `native_cli`) and a worker script                          | `run_worker`, `run_cli`, `visible_devices`, `physicalai_worker`                           |
| Packaging         | `export()`: which checkpoint files to copy and the manifest                                                                       | `Engine.checkpoint_path`, `staged_package`, `copy_files` from `physicalai.engine`         |
| Inference handler | A `RuntimeAdapter`; when the framework cannot share Runtime's interpreter, a worker script with `load`/`predict`/`reset` handlers | `IsolatedWorker` and `physicalai_inference_worker.serve` (pickle-free frames, life cycle) |

### Locked environment

```python
from importlib import resources

from physicalai.engine import WorkerEnv

ENV = WorkerEnv(
    framework="acme",
    project=resources.files(__package__) / "env",  # pyproject.toml + uv.lock
    worker=resources.files(__package__) / "_worker.py",
    distribution="physicalai-acme-policy-plugin",
    package="acme",  # the framework distribution whose locked version the worker must report
    accelerators=("cuda",),
)
```

Ship `env/` in the wheel with `force-include`, as `plugins/policies/lerobot/pyproject.toml` does.

### Training glue

The worker script runs inside the locked environment and imports `physicalai_worker`, which the engine makes
importable there; it handles the handshake, progress, cancellation and the result. `physicalai_worker.run()`
runs a native command (`python` and console script names resolve inside the environment), reports its JSON
log lines with an integer `step` as progress, and terminates it on cancellation:

```python
# acme_plugin/_worker.py
import json
import sys

import physicalai_worker

settings = json.loads(sys.argv[1])


def train() -> dict:
    physicalai_worker.run(["acme-train", *settings["flags"]], total=settings["steps"])
    return {"output_dir": settings["output_dir"], "checkpoint": settings["output_dir"] + "/last"}


raise SystemExit(physicalai_worker.serve(train))
```

```python
from physicalai.engine import TrainingEngine, run_worker, visible_devices


class AcmeEngine(TrainingEngine):
    framework = "acme"
    env = ENV
    native_cli = "acme-train"  # `pai train acme ...` runs it with native flags, streams and exit status

    @classmethod
    def run(cls, settings, *, dataset, output_dir, device, hooks=None, interpreter=None):
        request = {"flags": [f"--data={dataset}", f"--output={output_dir}", *to_flags(settings)],
                   "steps": settings["steps"], "output_dir": str(output_dir)}
        # The framework trains on every visible GPU, so expose only the selected one.
        return run_worker(ENV, [json.dumps(request)], device="cuda", hooks=hooks, interpreter=interpreter,
                          extra_env=visible_devices(device))
```

`visible_devices("cuda:N")` returns the `CUDA_VISIBLE_DEVICES` setting for the caller's N-th visible GPU,
relative to the caller's own mask. The same worker serves `pai train` when `cli()` runs it through
`run_cli(ENV, argv, worker=ENV.worker)`: there `physicalai_worker.hosted()` is false, `progress()` does nothing,
`serve()` returns the native exit status, and the command gets the terminal, so it can prompt.

A worker that starts itself again, for example once per GPU under `torchrun`, imports `physicalai_worker`
only in the process the engine started: processes started with a fresh interpreter do not see it. Pass
`PYTHONPATH=os.path.dirname(physicalai_worker.__file__)` to them if they need it. They also inherit
`PHYSICALAI_WORKER_PROTOCOL_FD`, so `hosted()` is true in them; report progress from one process only.

### Packaging

```python
from physicalai.engine import copy_files, staged_package
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec


class AcmeEngine(TrainingEngine):
    ...

    @classmethod
    def export(cls, source, output_path, backend=None) -> Path:
        checkpoint = cls.checkpoint_path(source)  # a Run of this engine, or a path
        with staged_package(output_path, sources=(checkpoint,)) as package:
            copy_files(checkpoint, package / "policy.acme", ("config.json", "*.safetensors"))
            Manifest(
                policy=PolicySpec(name="acme_policy", source=PolicySource()),
                model=ModelSpec(artifacts={"acme": "policy.acme"}),
                metadata=MetadataSpec(created_by="physicalai-acme-policy-plugin"),
            ).save(package / "manifest.json")
        return Path(output_path)
```

Writing a package is export, which Studio owns, so these helpers come from `physicalai.engine`. Keep what the
Runtime adapter reads from a package (a descriptor loader, I/O mappings, constants) in a module that does not
import `physicalai.engine`; both the adapter and the exporter import it.

### Inference handler

Register a `RuntimeAdapter` under the `physicalai.inference.adapters` entry point. Run the model in process when
the framework's dependencies fit Runtime's, as LeRobot does. Otherwise follow Runtime's
[isolated worker guide](https://github.com/openvinotoolkit/physicalai/blob/main/docs/how-to/inference/run-a-policy-in-an-isolated-worker.md):
the worker script only defines `load`, `predict` and `reset`, and the adapter only maps observations and actions.
Inference must work on a host without `physicalai-train`, so keep environment declarations for inference in a
module that does not import `physicalai.engine`.

## Customization hooks

| Need                                                   | Hook                                                                                                                                                     |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Check or translate the native command line             | Override `cli()`; call `super().cli()` for the plain passthrough                                                                                         |
| Map Studio settings to the model's own config          | `run()` and `config_schema()`                                                                                                                            |
| Train in process (patch the trainer, read its tracker) | A worker script importing `physicalai_worker`: `serve(work)`, `progress()`, `cancelled`, `CancelledError`, `run(command)`; pass it as `WorkerEnv.worker` |
| Same worker for `pai train` and Studio                 | `physicalai_worker.hosted()` is false under `run_cli`, where `progress()` does nothing and `serve()` returns the native status                           |
| Different dependencies per policy family               | `policy_envs`                                                                                                                                            |
| Patched framework or extra export formats              | `Enablement(env=WorkerEnv(project=GitProject(..., patches=...)), provides={...})`                                                                        |
| Export or other jobs in another script                 | `run_worker(env, args, worker=EXPORT_WORKER)`                                                                                                            |
| Environment variables or a user-managed interpreter    | `extra_env=`, `interpreter=` on `run_worker` and `run_cli`                                                                                               |
