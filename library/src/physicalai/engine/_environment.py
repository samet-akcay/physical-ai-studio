# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine cache management and metadata helpers built on ``physicalai.isolate``."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from physicalai.isolate import Environment, resolve_accelerator

from physicalai import isolate

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class PreparedEnvironment:
    """A cached ``physicalai.isolate`` environment prepared from an :class:`Environment`.

    Attributes:
        framework: Owning engine identifier (``env.owner``).
        name: Environment name within the framework (``env.name``).
        accelerator: Canonical accelerator profile that was synchronized.
        key: Canonical ``physicalai.isolate`` content key.
        distribution: Plugin distribution that declared the environment.
        isolate: The isolate environment used to launch workers.
        size_bytes: On-disk size when measured.
    """

    framework: str
    name: str
    accelerator: str
    key: str
    distribution: str
    isolate: isolate.PreparedEnvironment = field(repr=False, compare=False)
    size_bytes: int = 0

    @property
    def path(self) -> Path:
        """Environment root containing ``project`` and ``venv``."""
        return self.isolate.path

    @property
    def python(self) -> Path:
        """The environment's Python executable."""
        return self.isolate.python

    @property
    def project(self) -> Path:
        """The materialized uv project the environment was built from."""
        return self.isolate.project


def to_isolate_environment(env: Environment, accelerator: str = "auto") -> isolate.Environment:
    """Resolve *env* to a concrete single-profile ``isolate.Environment`` for *accelerator*.

    Returns:
        The concrete single-profile Runtime environment.
    """
    return env.for_accelerator(accelerator)


def locked_version(env: Environment, project: Path | None = None) -> Version:
    """Read the exact primary package version from ``uv.lock``.

    Returns:
        The exact locked package version.
    """
    return Version(env.locked_version(project))


def supported_versions(env: Environment) -> SpecifierSet | None:
    """Read the package version range declared by *env*'s plugin distribution, if any.

    Plugins that depend on a PyPI framework declare their range either in base
    dependencies or consistently across optional extras (for example ``[native]`` and
    ``[train]`` when the base install stays lightweight for OpenVINO inference). Plugins
    for frameworks pinned by Git commit declare none; their environments are verified by
    exact lock.

    Returns:
        The declared specifier, or ``None`` when the plugin declares no requirement.

    Raises:
        LookupError: If the plugin declares conflicting or duplicate requirements on the package.
    """
    if env.package is None or env.distribution is None:
        return None
    package_name = _normalize_distribution_name(env.package)
    base_requirements: list[SpecifierSet] = []
    extra_specifiers: set[str] = set()
    for raw_requirement in metadata.requires(env.distribution) or []:
        requirement = Requirement(raw_requirement)
        if _normalize_distribution_name(requirement.name) != package_name:
            continue
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            base_requirements.append(requirement.specifier)
        elif str(requirement.specifier):
            extra_specifiers.add(str(requirement.specifier))

    if base_requirements:
        if len(base_requirements) != 1:
            msg = (
                f"Expected one unmarked {env.package!r} requirement in distribution "
                f"{env.distribution!r}, found {len(base_requirements)}."
            )
            raise LookupError(msg)
        return SpecifierSet(str(base_requirements[0]))

    if not extra_specifiers:
        return None
    if len(extra_specifiers) != 1:
        msg = (
            f"Expected one consistent {env.package!r} version range across extras in distribution "
            f"{env.distribution!r}, found {sorted(extra_specifiers)}."
        )
        raise LookupError(msg)
    return SpecifierSet(next(iter(extra_specifiers)))


def prepare(env: Environment, accelerator: str = "auto", *, offline: bool = False) -> Path:
    """Create or reuse the cached environment for *env* and return its Python interpreter.

    Returns:
        Path to the prepared worker Python executable.
    """
    return prepare_environment(env, accelerator, offline=offline).python


def prepare_environment(
    env: Environment,
    accelerator: str = "auto",
    *,
    offline: bool = False,
) -> PreparedEnvironment:
    """Create or reuse the immutable isolated environment for *env*.

    ``Environment.prepare()`` records standard ``env.*`` labels directly in the isolate cache,
    so ``physicalai engine list`` and ``prune`` discover engine environments uniformly while
    leaving unlabeled isolate environments untouched.

    Returns:
        The prepared environment with engine metadata.
    """
    selected, _ = env.resolve(accelerator)
    name = env.name or "default"
    framework = env.owner or name
    accel = selected or "default"
    prepared = env.prepare(
        accelerator,
        offline=offline,
        labels={"env.name": name, "env.owner": framework, "env.accelerator": accel},
    )
    return PreparedEnvironment(
        framework=framework,
        name=name,
        accelerator=accel,
        key=prepared.key,
        distribution=env.distribution or "",
        isolate=prepared,
    )


def list_prepared() -> list[PreparedEnvironment]:
    """List labeled plugin environments in the isolate cache and their on-disk size.

    Environments prepared without ``env.owner`` labels are left untouched and not listed.

    Returns:
        Environments sorted by framework, name, accelerator, and path.
    """
    prepared = [
        replace(environment, size_bytes=_directory_size(environment.path)) for environment in _engine_environments()
    ]
    return sorted(prepared, key=lambda item: (item.framework, item.name, item.accelerator, str(item.path)))


def prune_prepared(current: Iterable[Environment]) -> list[Path]:
    """Remove cached plugin environments no current engine or enablement declares.

    Environments prepared without ``env.owner`` labels are left untouched.

    Args:
        current: Every environment declared by installed engines and their enablements.

    Returns:
        Paths of removed worker environments.
    """
    valid_keys: dict[tuple[str, str], set[str]] = {}
    for env in current:
        name = env.name or "default"
        identity = (env.owner or name, name)
        keys = {env.key(accel) for accel in env.accelerators} if env.accelerators else {env.key()}
        valid_keys.setdefault(identity, set()).update(keys)

    removed = []
    for environment in _engine_environments():
        allowed = valid_keys.get((environment.framework, environment.name), set())
        if environment.key not in allowed:
            isolate.remove_prepared(environment.isolate)
            removed.append(environment.path)
    return sorted(removed)


def prune() -> list[Path]:
    """Prune cached environments that installed engines and enablements no longer declare.

    Returns:
        Paths of removed worker environments.
    """
    from . import Engine  # ruff: ignore[import-outside-top-level]  # Avoid import cycle during package init.

    current: list[Environment] = []
    for name in {environment.framework for environment in _engine_environments()}:
        try:
            current.extend(Engine.get(name).environments())
        except ValueError:
            continue
    return prune_prepared(current)


def interpreter_for(
    env: Environment,
    *,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
) -> Path:
    """Choose a supplied interpreter or provision the locked environment.

    Returns:
        The Python executable to run.
    """
    if interpreter is not None:
        return isolate.ExternalInterpreter(interpreter).python
    return prepare(env, accelerator)


def scripts_dir(interpreter: str | Path) -> Path:
    """Return the scripts directory adjacent to a Python interpreter.

    Returns:
        Directory containing scripts installed beside the interpreter.
    """
    return Path(interpreter).expanduser().parent


def _engine_environments() -> list[PreparedEnvironment]:
    listed = (_engine_environment(environment) for environment in isolate.list_prepared())
    return [environment for environment in listed if environment is not None]


def _engine_environment(environment: isolate.PreparedEnvironment) -> PreparedEnvironment | None:
    try:
        framework = environment.labels["env.owner"]
        name = environment.labels["env.name"]
        accelerator = environment.labels["env.accelerator"]
        key = environment.labels["env.key"]
    except KeyError:
        return None
    distribution = environment.labels.get("env.distribution", "")
    return PreparedEnvironment(framework, name, accelerator, key, distribution, isolate=environment)


def _directory_size(root: Path) -> int:
    size = 0
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        size += path.stat().st_size
    return size


def _normalize_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


__all__ = [
    "PreparedEnvironment",
    "interpreter_for",
    "list_prepared",
    "locked_version",
    "prepare",
    "prepare_environment",
    "prune",
    "prune_prepared",
    "resolve_accelerator",
    "scripts_dir",
    "supported_versions",
    "to_isolate_environment",
]
