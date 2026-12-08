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

## Plugin Directory Layout

Every policy plugin organizes code around four pillars (plus an optional `enablements/` folder for temporary
upstream patches or compiler backends). Entry points stay identical whether a plugin starts minimal or grows
into a full framework integration:

```toml
[project.entry-points."physicalai.engines"]
acme = "physicalai_acme_policy_plugin.engine:AcmeEngine"

[project.entry-points."physicalai.inference.adapters"]
acme = "physicalai_acme_policy_plugin.runtime:register"
```

### Minimal plugin (single environment, single adapter)

Start flat with four items under `src/<pkg>/`:

```text
plugins/policies/acme/
├── README.md
├── pyproject.toml
├── src/physicalai_acme_policy_plugin/
│   ├── __init__.py          # Docstring only (zero imports)
│   ├── envs/
│   │   ├── __init__.py      # DEFAULT_ENV (physicalai.isolate only)
│   │   └── default/
│   │       ├── pyproject.toml
│   │       └── uv.lock
│   ├── engine.py            # AcmeEngine(TrainingEngine) — Studio side (physicalai-train)
│   ├── runtime.py           # register() + RuntimeAdapter — Robot side (NO physicalai-train)
│   └── worker.py            # Plain Python handlers: train(), export() (ZERO physicalai imports)
└── tests/
    ├── test_engine.py
    ├── test_runtime.py
    └── test_worker.py
```

### Rich plugin (multiple environments, multiple adapters, temporary enablements)

When a plugin grows (for example `plugins/policies/lerobot`), upgrade `engine.py` → `engine/` and
`runtime.py` → `runtime/` while keeping the exact same entry points and dependency boundaries:

```text
plugins/policies/lerobot/
├── README.md
├── pyproject.toml
├── src/physicalai_lerobot_policy_plugin/
│   ├── __init__.py          # Docstring only (zero imports)
│   ├── envs/                # Locked worker envs (data + physicalai.isolate declarations)
│   │   ├── __init__.py      # TRAIN_ENV, EXPORT_ENV, WORKER_FILE
│   │   ├── train/{pyproject.toml, uv.lock}
│   │   └── export/{pyproject.toml, uv.lock}
│   ├── engine/              # Studio side (requires physicalai-train)
│   │   ├── __init__.py      # LeRobotEngine, LeRobotExportOptions
│   │   ├── cli.py           # CLI flag parsing, settings flattening, device routing, schema
│   │   └── packaging.py     # Runtime package creation & manifests
│   ├── runtime/             # Robot/Runtime side (NO physicalai-train)
│   │   ├── __init__.py      # register(registry) — zero-cost lazy adapter registration
│   │   ├── native.py        # Native PyTorch adapter (.lerobot)
│   │   ├── bundle.py        # Exported bundle adapter & Tier 2 isolated executor
│   │   └── openvino.py      # Tier 3 torch-free OpenVINO bundle executor
│   ├── validation.py        # Shared stdlib-only structural/security checks
│   ├── worker.py            # Isolated subprocess handlers (ZERO physicalai imports)
│   └── enablements/         # Temporary upstream plugins/patches (delete once upstreamed)
│       └── openvino/{__init__.py, backend.py, runtime.py}
└── tests/
    ├── test_envs.py
    ├── test_engine.py
    ├── test_packaging.py
    ├── test_worker.py
    ├── test_runtime_native.py
    └── test_runtime_bundle.py
```

Dependency rules enforced by this layout:

- Keep the plugin's base `dependencies` in `pyproject.toml` lightweight for edge deployment (e.g. `physicalai`, `numpy`, `openvino`, `safetensors`), and put heavy host frameworks behind optional extras (`[native]` for in-process PyTorch checkpoints, `[train]` for Studio/`physicalai-train`).
- `envs/` imports only `physicalai.isolate` (stdlib-only) so both Studio and Runtime can share it. Use a single `envs/default/` (selecting roles via `SyncProfile(extras=...)`) when training and export share one framework version; use role-named folders (`envs/train/`, `envs/export/`) when an export enablement temporarily pins a different fork or version.
- `engine/` (or `engine.py`) owns everything requiring `physicalai-train`.
- `runtime/` (or `runtime.py`) owns Runtime inference and must never import `physicalai-train` or eagerly load `torch`/`openvino` during `register()`.
- `worker.py` and `enablements/` have zero `physicalai` imports and run strictly inside isolated worker environments.
- Every plugin owns its unit tests under `plugins/policies/<name>/tests/`.

## Minimal pieces

| Piece           | What the plugin writes                                                                                     | Shared code it uses                                                                 |
| --------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Locked env      | `envs/__init__.py` + `envs/default/{pyproject.toml, uv.lock}` (or a `GitProject`) as an `Environment`      | `physicalai.isolate.Environment` (one canonical `Environment.key()` & cache labels) |
| Worker handlers | `worker.py`: plain Python functions/classes (`train(ctx, ...)`, `export(...)`) — zero `physicalai` imports | `physicalai.isolate.Worker` (`PAI1` framing, private `O_CLOEXEC` stdio, checks)     |
| Engine glue     | `engine.py` (or `engine/`): `TrainingEngine` subclass (`policies()`, `config_schema()`, `run()`, `cli`)    | `run_worker`, `run_job`, `run_cli`, `visible_devices` from `physicalai.engine`      |
| Runtime adapter | `runtime.py` (or `runtime/`): lazy `register()` + `RuntimeAdapter` (no `physicalai-train` dependency)      | `physicalai.inference.adapters` (`RuntimeAdapter`, `adapter_registry`)              |
| Packaging       | `export()`: writes a self-contained Runtime package (OpenVINO IR / ONNX / native) + `manifest.json`        | `Engine.checkpoint_path`, `staged_package`, `copy_files` from `physicalai.engine`   |

### Locked environment

Declare each environment in `envs/__init__.py` with `physicalai.isolate.Environment` (stdlib-only, no `physicalai-train` import):

```python
# src/physicalai_acme_policy_plugin/envs/__init__.py
from importlib import resources

from physicalai.isolate import BundledProject, Environment, SyncProfile

ENVS_ROOT = resources.files(__package__)
WORKER_FILE = resources.files("physicalai_acme_policy_plugin") / "worker.py"

DEFAULT_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "default"),  # pyproject.toml + uv.lock
    profiles={"cuda": SyncProfile(python="3.12")},
    name="default",
    owner="acme",
    package="acme",  # distribution whose locked version Worker verifies before importing handler code
    distribution="physicalai-acme-policy-plugin",
)
```

Ship `envs/*/pyproject.toml` and `envs/*/uv.lock` in both wheel and sdist using Hatchling `artifacts`, as
`plugins/policies/lerobot/pyproject.toml` does.

### Worker handlers (plain Python)

Worker code runs inside the locked environment through `physicalai.isolate.Worker`. Handlers are plain Python
functions or classes — no protocol imports, no `sys.argv` JSON parsing, no `if __name__ == "__main__":` boilerplate.
Handlers that declare a `ctx` parameter automatically receive the worker context (`ctx.progress(...)`,
`ctx.raise_if_cancelled(...)`, `ctx.run_subprocess(...)`, `ctx.hosted`, `ctx.project`):

```python
# src/physicalai_acme_policy_plugin/worker.py (zero physicalai imports; directly unit-testable)
def train(ctx, flags: list[str], steps: int, output_dir: str) -> dict[str, str]:
    ctx.run_subprocess(["acme-train", *flags], total=steps)
    return {"output_dir": output_dir, "checkpoint": f"{output_dir}/last"}


def export_openvino(model_path: str, output_dir: str, precision: str = "fp16") -> dict[str, float]:
    # Export jobs return structured metrics directly (no sidecar JSON files).
    ...
    return {"cosine": 0.9999}
```

Multi-file workers simply pass a folder as `entrypoint` (e.g. `resources.files(__package__) / "worker"`) and name
the module in `handler=` (e.g. `handler="train"`); `isolate.Worker` stages only that folder onto `sys.path`.

### Training & export glue

```python
from pathlib import Path

from physicalai.engine import TrainingEngine, copy_files, run_job, run_worker, staged_package, visible_devices
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from .envs import DEFAULT_ENV, WORKER_FILE


class AcmeEngine(TrainingEngine):
    framework = "acme"
    env = DEFAULT_ENV
    native_cli = "acme-train"  # `pai train acme ...` runs it with inherited terminal streams

    @classmethod
    def run(cls, settings, *, dataset, output_dir, device, hooks=None, interpreter=None):
        flags = [f"--data={dataset}", f"--output={output_dir}", *to_flags(settings)]
        return run_worker(
            DEFAULT_ENV,
            WORKER_FILE,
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
                    DEFAULT_ENV,
                    WORKER_FILE,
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
`run_cli(DEFAULT_ENV, argv, entrypoint=WORKER_FILE)`: there `ctx.hosted` is false, `ctx.progress()` is a no-op, and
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
