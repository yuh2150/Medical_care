"""Static contract for DVC stage entry points and source dependencies."""

from __future__ import annotations

import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_dvc_commands_and_source_dependencies_resolve_to_canonical_modules():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    for name, stage in stages.items():
        command = stage["cmd"]
        prefix = "PYTHONPATH=src python -m "
        assert command.startswith(prefix), (name, command)
        module = shlex.split(command.removeprefix(prefix))[0]
        assert (ROOT / "src" / Path(*module.split("."))).with_suffix(".py").is_file(), name
        for dependency in stage.get("deps", []):
            if dependency.startswith("src/"):
                assert (ROOT / dependency).exists(), (name, dependency)
