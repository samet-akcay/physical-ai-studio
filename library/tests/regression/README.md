# Regression suite

CPU-only, seeded, offline checks that training, export and Runtime loading stay correct on fixed
input data. Run from `library/`:

```bash
# First-party policies, the fixed dataset and the stand-in framework (unit CI job).
uv run pytest tests/regression -m "regression and not integration"
# Plugin policies in their prepared worker environments (integration CI job).
uv run pytest tests/regression -m "regression and integration"
```

## What it checks

- `test_dataset.py`: `tests/assets/make_regression_dataset.py` still writes the committed
  `tests/assets/regression_dataset` (4 episodes × 20 frames, 4-D state, one 32×32 camera stored
  as images in parquet, 2-D action).
- `test_first_party.py`: each first-party policy (Physical AI's own ACT, and the LeRobot wrapper
  family in `physicalai.policies.lerobot`) trains a few seeded steps with `Trainer`, then every
  installed export backend the policy supports must reproduce the native policy's actions in
  Runtime. A case with a known export bug (`export_bug`) still records its goldens, and fails once
  Runtime matches, so the marker is removed with the fix.
- `test_plugin.py`: each `(engine, policy)` case trains through `Engine.run` and
  `physicalai train <engine>` (same weights), exports, and loads with `Engine.load`; Runtime
  actions must equal the native policy's across a reset. A second run is cancelled after two steps
  and must stop in process, at the step it last reported, without the host terminating it.
- `test_standin_framework.py`: worker protocol edge cases (version mismatch, cancellation, a crash
  before the handshake, a failed command, progress, command-line runs) against a stand-in framework.

Parity between native and exported or Runtime actions is strict and never recorded. Goldens in
`golden/<case>.json` catch drift in what both sides compute: per-step losses, native actions on the
fixed frames, and each package's manifest and file list. Numbers are compared with per-case
tolerances (`losses` and `actions` in each `Case`); manifests and file lists must match exactly.

## Updating goldens

Rerun with `--update-golden` when a change is meant to move the numbers or the package layout, for
example a policy, optimizer, preprocessing, export or dependency change:

```bash
uv run pytest tests/regression --update-golden
git diff tests/regression/golden
```

The flag rewrites only the keys the run checked, and only for tests whose parity checks passed;
a backend that is not installed keeps its stored values. Review the diff and explain the drift in
the pull request. Never update goldens to silence a parity failure.

When the dataset script changes, regenerate the committed copy first:

```bash
uv run python tests/assets/make_regression_dataset.py
```

## Adding a plugin case

Add an entry to `CASES` in `test_plugin.py` (native settings, native reference policy, Runtime
input mapping, weights file, settings for a long run), make sure its engine declares the worker environment, and record its
golden with `--update-golden`. The first run prepares the environment; later runs reuse the
isolate cache (`PHYSICALAI_ISOLATE_CACHE`).
