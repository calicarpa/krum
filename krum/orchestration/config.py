"""Profile configuration for campaign execution and control backends.

Profiles are named site/user presets stored in TOML or JSON (and YAML when
PyYAML is installed). A profile's ``backend`` key decides which control
backend handles campaign commands such as pause, resume, cancel and status.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Profile", "ProfileConfig", "load_config", "resolve_profile"]

_PROFILE_FILENAMES = (
    "krum.toml",
    "profile.toml",
    "profiles.toml",
    "krum.json",
    "profile.json",
    "profiles.json",
    "krum.yaml",
    "krum.yml",
    "profile.yaml",
    "profile.yml",
    "profiles.yaml",
    "profiles.yml",
)


@dataclass(frozen=True, slots=True)
class Profile:
    """One named backend configuration selected by ``--profile``."""

    name: str
    backend: str = "local"
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def campaign_dir(self) -> Path | None:
        """The configured campaign/event-log root, if the profile sets one."""
        value = self.options.get("campaign_dir", self.options.get("root"))
        return Path(str(value)) if value is not None else None

    def option(self, name: str, default: Any = None) -> Any:
        """Read one backend option from the profile."""
        return self.options.get(name, default)


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    """Profiles and defaults loaded from the discovered configuration files."""

    profiles: Mapping[str, Profile]
    default_profile: str | None
    files: tuple[Path, ...] = ()


def _expand(value: Any) -> Any:
    """Expand environment variables recursively inside profile values."""
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, Mapping):
        return {str(key): _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def _read_config(path: Path) -> Mapping[str, Any]:
    """Read one TOML, JSON or YAML configuration file as a mapping."""
    suffix = path.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as error:
            raise ValueError(f"{path}: reading YAML profiles requires PyYAML to be installed") from error
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported profile config extension: {path}")
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: profile config must be a mapping at the top level")
    return data


def _find_in(directory: Path) -> Path | None:
    """Find the first recognised profile config filename in a directory."""
    if not directory.is_dir():
        return None
    for name in _PROFILE_FILENAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _user_config_dir() -> Path:
    """Location of the per-user krum configuration directory."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "krum"


def _config_files(config: Path | str | None, cwd: Path | None) -> list[Path]:
    """Resolve explicit or discovered project/user config files, low to high."""
    if config is not None:
        path = Path(config)
        if not path.is_file():
            raise FileNotFoundError(f"profile config not found: {path}")
        return [path]
    files: list[Path] = []
    project = _find_in(cwd or Path.cwd())
    if project is not None:
        files.append(project)
    user = _find_in(_user_config_dir())
    if user is not None and user not in files:
        files.append(user)
    return files


def load_config(config: Path | str | None = None, *, cwd: Path | None = None) -> ProfileConfig:
    """Load profiles from explicit or discovered project and user config files.

    Project config is read first and user config second, so the user's own
    config overrides fields of the same profile name. With an explicit
    ``config`` path only that file is read.
    """
    files = _config_files(config, cwd)
    merged: dict[str, dict[str, Any]] = {}
    default_profile: str | None = None
    for path in files:
        raw = _read_config(path)
        raw_profiles = raw.get("profiles")
        if raw_profiles is not None:
            if not isinstance(raw_profiles, Mapping):
                raise ValueError(f"{path}: 'profiles' must be a mapping")
            entries = raw_profiles
        else:
            # Accept a flat file whose keys are profile names, for convenience.
            entries = {
                str(key): value
                for key, value in raw.items()
                if key not in {"default_profile", "version"} and isinstance(value, Mapping)
            }
        if isinstance(raw.get("default_profile"), str):
            default_profile = str(raw["default_profile"])
        for name, entry in entries.items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"{path}: profile {name!r} must be a mapping")
            target = merged.setdefault(str(name), {})
            target.update(_expand(dict(entry)))
    profiles: dict[str, Profile] = {}
    for name, options in merged.items():
        raw_options = dict(options)
        backend = str(raw_options.pop("backend", "local"))
        profiles[name] = Profile(name=name, backend=backend, options=raw_options)
    return ProfileConfig(profiles=profiles, default_profile=default_profile, files=tuple(files))


def resolve_profile(
    name: str | None = None,
    *,
    config: Path | str | None = None,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Profile:
    """Select a profile by explicit name, environment, default or local fallback."""
    loaded = load_config(config, cwd=cwd)
    env = os.environ if environ is None else environ
    chosen = name or env.get("KRUM_PROFILE") or loaded.default_profile
    if chosen is None:
        return Profile(name="local", backend="local")
    if chosen in loaded.profiles:
        return loaded.profiles[chosen]
    if chosen == "local" and chosen not in loaded.profiles:
        return Profile(name="local", backend="local")
    available = ", ".join(sorted(loaded.profiles)) or "(none)"
    searched = ", ".join(str(path) for path in loaded.files) or "(no config files found)"
    raise ValueError(f"unknown profile {chosen!r}; available profiles: {available}; config files: {searched}")
