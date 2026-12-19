"""Load a campaign declaration file and call its ``campaign()`` builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from .campaign import Campaign

__all__ = ["load_campaign"]


def load_campaign(path: Path | str) -> Campaign:
    """Load an experiment declaration file and call its ``campaign()`` builder."""
    file = Path(path).resolve()
    if not file.is_file():
        raise FileNotFoundError(f"campaign definition not found: {file}")
    parent = str(file.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    safe = "".join(character if character.isalnum() else "_" for character in file.stem)
    spec = importlib.util.spec_from_file_location(f"_krum_campaign_{safe}", file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load campaign definition: {file}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    builder = getattr(module, "campaign", None)
    if not callable(builder):
        raise ValueError(f"{file} must define a callable campaign() returning a Campaign")
    campaign = builder()
    if not isinstance(campaign, Campaign):
        raise ValueError(f"{file}: campaign() must return a krum Campaign instance")
    return campaign
