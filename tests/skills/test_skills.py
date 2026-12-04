"""Keep the agent skills under ``skills/`` in sync with the library.

Every ``SKILL.md`` must carry valid Agent Skills frontmatter, every ``python``
code block in a skill's Markdown files must run as-is, and every
``from krum... import ...`` line (in ``python`` and ``py`` blocks alike) must
resolve. ``py`` blocks are illustrative fragments that are not executed.
"""

import importlib
import json
import re
import tomllib
from pathlib import Path

import pytest

SKILLS_ROOT = Path(__file__).resolve().parents[2] / "skills"
SKILL_DIRS = sorted(path.parent for path in SKILLS_ROOT.glob("*/SKILL.md"))
MARKDOWN_FILES = sorted(SKILLS_ROOT.glob("*/**/*.md"))

FENCE = re.compile(r"^( *)```(python|py)\n(.*?)^\1```", re.MULTILINE | re.DOTALL)
KRUM_IMPORT = re.compile(r"^\s*from (krum[\w.]*) import ([\w, ]+)$", re.MULTILINE)
NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _blocks(path: Path, language: str | None = None) -> list[str]:
    blocks = []
    for match in FENCE.finditer(path.read_text()):
        if language is None or match.group(2) == language:
            indent = len(match.group(1))
            blocks.append("".join(line[indent:] for line in match.group(3).splitlines(keepends=True)))
    return blocks


def _frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text()
    assert text.startswith("---\n"), f"{path} has no YAML frontmatter"
    header = text[4 : text.index("\n---\n", 4)]
    fields = {}
    for line in header.splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def test_skills_exist() -> None:
    """At least one skill is collected, so the checks below are not vacuous."""
    assert SKILL_DIRS, f"no skills found under {SKILLS_ROOT}"


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda path: path.name)
def test_frontmatter(skill_dir: Path) -> None:
    """The frontmatter follows the Agent Skills spec (agentskills.io)."""
    fields = _frontmatter(skill_dir / "SKILL.md")
    assert fields.get("name") == skill_dir.name, "name must match the skill's directory"
    assert NAME.match(fields["name"]) and len(fields["name"]) <= 64
    assert 0 < len(fields.get("description", "")) <= 1024


@pytest.mark.parametrize("path", MARKDOWN_FILES, ids=lambda path: str(path.relative_to(SKILLS_ROOT)))
def test_krum_imports_resolve(path: Path) -> None:
    """Every documented ``from krum... import ...`` names something that exists."""
    for block in _blocks(path):
        for module_name, names in KRUM_IMPORT.findall(block):
            module = importlib.import_module(module_name)
            for name in (name.strip() for name in names.split(",")):
                assert hasattr(module, name), f"{path.name}: cannot import {name} from {module_name}"


RUNNABLE = [
    pytest.param(block, id=f"{path.relative_to(SKILLS_ROOT)}#{index}")
    for path in MARKDOWN_FILES
    for index, block in enumerate(_blocks(path, "python"))
]


@pytest.mark.parametrize("block", RUNNABLE)
def test_python_blocks_run(block: str) -> None:
    """Every ``python`` block runs as-is in a fresh namespace."""
    exec(compile(block, "<skill snippet>", "exec"), {})


def test_plugin_tracks_the_library() -> None:
    """The Claude Code plugin is versioned with krum, so a release pins both."""
    root = SKILLS_ROOT.parent
    plugin = json.loads((root / ".claude-plugin" / "plugin.json").read_text())
    marketplace = json.loads((root / ".claude-plugin" / "marketplace.json").read_text())
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    assert plugin["version"] == project["version"], "bump .claude-plugin/plugin.json with pyproject.toml"
    assert [entry["name"] for entry in marketplace["plugins"]] == [plugin["name"]]
