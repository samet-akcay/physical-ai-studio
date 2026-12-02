# Add a Model Plugin

A model plugin lets Studio train a framework's or repository's model with its own trainer, and Runtime run the
result. The shared pieces live in `physicalai.engine` (training, in `physicalai-train`) and in Runtime
(`physicalai.isolate`, `physicalai.inference.packaging` and `physicalai.inference.isolated`), so a plugin holds
only what is specific to its model. The LeRobot plugin (`plugins/policies/lerobot`) is a complete example: it
trains in process through a worker script and runs inference in the Runtime process. See [Native Framework Engines](../../explanation/policy/engine-and-frameworks.md) for the
concepts.

## Minimal pieces

| Piece             | What the plugin writes                                                                                                               | Shared code it uses                                                                       |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| Locked env        | `env/pyproject.toml` and `uv.lock` pinning the framework, or a `GitProject` at a commit; one `WorkerEnv`                             | `physicalai.isolate` prepares and caches it; the engine checks the locked version         |
| Training glue     | A `TrainingEngine` subclass: `policies()`, `config_schema()`, `run()` mapping Studio's settings to native commands, and `native_cli` | `run_command`, `run_cli`, device masking, progress and cancellation from JSON log lines   |
| Packaging         | `export()`: which checkpoint files to copy and the manifest                                                                          | `Engine.checkpoint_path`, `staged_package`, `copy_files`                                  |
| Inference handler | A `RuntimeAdapter`; when the framework cannot share Runtime's interpreter, a worker script with `load`/`predict`/`reset` handlers    | `IsolatedWorker` and `physicalai_inference_worker.serve` (pickle-free frames, life cycle) |

### Locked environment

```python
from importlib import resources

from physicalai.engine import WORKER_MODULE, WorkerEnv

ENV = WorkerEnv(
    framework="acme",
    project=resources.files(__package__) / "env",  # pyproject.toml + uv.lock
    worker=WORKER_MODULE,  # the engine's command worker; or the plugin's own worker script
    distribution="physicalai-acme-policy-plugin",
    package="acme",  # the framework distribution whose locked version the worker must report
    accelerators=("cuda",),
)
```

Ship `env/` in the wheel with `force-include`, as `plugins/policies/lerobot/pyproject.toml` does.

### Training glue

A framework with a command-line trainer needs no worker script. `run_command` runs one native command in the
environment over the engine protocol: every stdout line that is a JSON object with an integer `step` (and the
`progress_key`, when given) becomes progress, and cancellation terminates the command and its subprocesses.
`python` and console script names resolve inside the environment.

```python
from physicalai.engine import Run, TrainingEngine, run_command


class AcmeEngine(TrainingEngine):
    framework = "acme"
    env = ENV
    native_cli = "acme-train"  # `pai train acme ...` runs it with native flags, streams and exit status

    @classmethod
    def run(cls, settings, *, dataset, output_dir, device, hooks=None, interpreter=None) -> Run:
        command = ["acme-train", f"--data={dataset}", f"--output={output_dir}", *to_flags(settings)]
        run_command(ENV, command, device=device, hooks=hooks, total=settings["steps"], progress_key="loss",
                    interpreter=interpreter, mask_device=True)
        return Run(framework="acme", output_dir=output_dir, checkpoint=latest_checkpoint(output_dir))
```

`mask_device=True` turns `cuda:N` into `CUDA_VISIBLE_DEVICES` (relative to the caller's own mask), so a
framework that trains on every visible GPU uses only the selected one. Logic between commands, such as reading
an index before training, runs on the host between two `run_command` calls; `cuda_device_count()` tells it how
many GPUs a `torchrun` launch would use.

### Packaging

```python
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec
from physicalai.inference.packaging import copy_files, staged_package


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
| Environment variables or a user-managed interpreter    | `extra_env=`, `interpreter=` on `run_worker`, `run_command` and `run_cli`                                                                                |
