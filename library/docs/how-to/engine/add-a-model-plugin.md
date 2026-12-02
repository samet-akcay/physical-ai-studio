# Add a Model Plugin

A model plugin lets an `Engine` orchestrate an external framework or model repository inside its own locked
`physicalai.isolate` environment (training, export, CLI, or Day-1 native evaluation) and produce self-contained
Runtime deployment packages (OpenVINO IR, ONNX, etc.) that run directly in `InferenceModel` with zero workers
and zero framework dependencies.

```text
physicalai.isolate   (Pure infrastructure — stdlib only: Environment, uv cache, run(), Worker)
        │ used ONLY by orchestrators (Engines)
        ▼
Engine               (Orchestrator: train / cli / run / export / optional native eval)
        │ exports self-contained Runtime package (OpenVINO IR / ONNX + manifest.json)
        ▼
physicalai.inference (Pure atomic runtime: InferenceModel & RemoteInferenceModel — zero isolate)
```

The LeRobot plugin (`plugins/policies/lerobot`) is a complete example. See
[Native Framework Engines](../../explanation/policy/engine-and-frameworks.md) for the concepts.

## Minimal pieces

| Piece           | What the plugin writes                                                                                | Shared code it uses                                                                 |
| --------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Locked env      | `env/pyproject.toml` + `uv.lock` (or a `GitProject` at a commit) declared as an `isolate.Environment` | `physicalai.isolate.Environment` (one canonical `Environment.key()` & cache labels) |
| Worker handlers | Plain Python functions/classes (`train(ctx, ...)`, `export(...)`, ...) — zero `physicalai` imports    | `physicalai.isolate.Worker` (`PAI1` framing, private `O_CLOEXEC` stdio, checks)     |
| Engine glue     | A `TrainingEngine` subclass (`policies()`, `config_schema()`, `run()`, `native_cli`)                  | `run_worker`, `run_job`, `run_cli`, `visible_devices` from `physicalai.engine`      |
| Packaging       | `export()`: writes a self-contained Runtime package (OpenVINO IR / ONNX / native) + `manifest.json`   | `Engine.checkpoint_path`, `staged_package`, `copy_files` from `physicalai.engine`   |

### Locked environment

Declare each environment with `physicalai.isolate.Environment` (stdlib-only, no `physicalai-train` import):

```python
from importlib import resources

from physicalai.isolate import BundledProject, Environment, SyncProfile

ENV = Environment(
    source=BundledProject(resources.files(__package__) / "env"),  # pyproject.toml + uv.lock
    profiles={"cuda": SyncProfile(python="3.12")},
    name="default",
    owner="acme",
    package="acme",  # distribution whose locked version Worker verifies before importing handler code
    distribution="physicalai-acme-policy-plugin",
)
```

Ship `env/` in the wheel with `force-include`, as `plugins/policies/lerobot/pyproject.toml` does.

### Worker handlers (plain Python)

Worker code runs inside the locked environment through `physicalai.isolate.Worker`. Handlers are plain Python
functions or classes — no protocol imports, no `sys.argv` JSON parsing, no `if __name__ == "__main__":` boilerplate.
Handlers that declare a `ctx` parameter automatically receive the worker context (`ctx.progress(...)`,
`ctx.raise_if_cancelled(...)`, `ctx.run_subprocess(...)`, `ctx.hosted`, `ctx.project`):

```python
# acme_plugin/_worker.py (zero physicalai imports; directly unit-testable)
def train(ctx, flags: list[str], steps: int, output_dir: str) -> dict[str, str]:
    ctx.run_subprocess(["acme-train", *flags], total=steps)
    return {"output_dir": output_dir, "checkpoint": f"{output_dir}/last"}


def export_openvino(model_path: str, output_dir: str, precision: str = "fp16") -> dict[str, float]:
    # Export jobs return structured metrics directly (no sidecar JSON files).
    ...
    return {"cosine": 0.9999}
```

Multi-file workers simply pass a folder as `entrypoint` (e.g. `resources.files(__package__) / "_worker"`) and name
the module in `handler=` (e.g. `handler="train"`); `isolate.Worker` stages only that folder onto `sys.path`.

### Training & export glue

```python
from importlib import resources
from pathlib import Path

from physicalai.engine import TrainingEngine, copy_files, run_job, run_worker, staged_package, visible_devices
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from .environments import ENV

_WORKER = resources.files(__package__) / "_worker.py"


class AcmeEngine(TrainingEngine):
    framework = "acme"
    env = ENV
    native_cli = "acme-train"  # `pai train acme ...` runs it with inherited terminal streams

    @classmethod
    def run(cls, settings, *, dataset, output_dir, device, hooks=None, interpreter=None):
        flags = [f"--data={dataset}", f"--output={output_dir}", *to_flags(settings)]
        return run_worker(
            ENV,
            _WORKER,
            kwargs={"flags": flags, "steps": settings["steps"], "output_dir": str(output_dir)},
            device="cuda",
            hooks=hooks,
            interpreter=interpreter,
            extra_env=visible_devices(device),
        )

    @classmethod
    def export(cls, source, output_path, backend="openvino", **options) -> Path:
        checkpoint = cls.checkpoint_path(source)
        with staged_package(output_path, sources=(checkpoint,)) as package:
            if backend == "openvino":
                metrics = run_job(
                    ENV,
                    _WORKER,
                    "export_openvino",
                    kwargs={"model_path": str(checkpoint), "output_dir": str(package / "model")},
                )
            else:
                copy_files(checkpoint, package / "policy.acme", ("config.json", "*.safetensors"))
            Manifest(
                policy=PolicySpec(name="acme_policy", source=PolicySource()),
                model=ModelSpec(artifacts={"openvino": "model/policy.xml"}),
                metadata=MetadataSpec(created_by="physicalai-acme-policy-plugin"),
            ).save(package / "manifest.json")
        return Path(output_path)
```

`visible_devices("cuda:N")` returns `CUDA_VISIBLE_DEVICES` for the caller's N-th visible GPU, relative to the
caller's existing mask. The same `train` handler serves `pai train` when `cli()` calls
`run_cli(ENV, argv, entrypoint=_WORKER)`: there `ctx.hosted` is false, `ctx.progress()` is a no-op, and
`isolate.run()` hands the terminal foreground to the child so interactive prompts and Ctrl+C work cleanly.

### Deployment inference

Exported OpenVINO / ONNX packages load directly into Runtime's atomic `InferenceModel(export_dir)` in-process
(zero `isolate`, zero workers) — or over the network via `InferenceServer` + `RemoteInferenceModel`. When a
framework also supports compatible in-process native inference (like LeRobot), register a plain `RuntimeAdapter`
under `physicalai.inference.adapters`. When a framework needs Day-1 native evaluation or rollout inside its own
incompatible venv before an OpenVINO/ONNX export exists, keep that orchestration on the `Engine` using
`isolate.Worker` rather than coupling `InferenceModel` or `RuntimeAdapter` to subprocesses.

### Regression case

In-repo plugins add one entry to `CASES` in `library/tests/regression/test_plugin.py`: native settings,
the native reference policy, the Runtime input mapping, and the weights file. Record its golden with
`--update-golden`; see `library/tests/regression/README.md`.

## Customization hooks

| Need                                                   | Hook                                                                                                                          |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| Check or translate the native command line             | Override `cli()`; call `super().cli()` for the plain passthrough                                                              |
| Map Studio settings to the model's own config          | `run()` and `config_schema()`                                                                                                 |
| Train in process (patch the trainer, read its tracker) | Plain Python `train(ctx, ...)` calling `ctx.progress(...)` and `ctx.raise_if_cancelled(...)`                                  |
| Same worker for `pai train` and Studio                 | `run_cli(env, argv, entrypoint=_WORKER)`: `ctx.hosted` is false and the worker gets the terminal foreground                   |
| Structured export / schema / rollout jobs in a worker  | `run_job(env, entrypoint, "export_openvino", kwargs={...})` returns any JSON/NumPy dict directly                              |
| Different dependencies per policy family               | `policy_envs` mapping policy names to `Environment`s                                                                          |
| Patched framework or extra export formats              | `Enablement(env=Environment(source=GitProject(..., patches=...), profiles={...}), provides={"*": {"export": ("openvino",)}})` |
| Environment variables or a user-managed interpreter    | `extra_env=`, `interpreter=` on `run_worker`, `run_job`, and `run_cli`                                                        |
