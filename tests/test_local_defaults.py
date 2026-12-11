#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The local defaults file ~/.autoemx/defaults.py: values changed locally are kept, the others follow the package."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any, Dict

import pytest

import autoemx._paths as paths
import autoemx.config.defaults as dflt


def _package(tmp_path: Path, source: str) -> tuple[Path, Dict[str, Any]]:
    """A package defaults file with this source, and its values."""
    path = tmp_path / "package_defaults.py"
    path.write_text(source, encoding="utf-8")
    namespace: Dict[str, Any] = {}
    exec(source, namespace)
    return path, {name: namespace[name] for name in paths._assignments(source)}


def _local_file() -> Path:
    return paths.AUTOEMX_HOME / paths.LOCAL_DEFAULTS_FILENAME


def _edit_local(old: str, new: str) -> None:
    text = _local_file().read_text(encoding="utf-8")
    assert old in text
    _local_file().write_text(text.replace(old, new), encoding="utf-8")


V1 = '''"""Defaults."""
from typing import Optional

max_k: int = 6
beam_energy: float = 15.0
license: Optional[str] = None


def _apply():
    pass


_apply()
'''


def test_local_file_is_a_copy_of_the_package_defaults(tmp_path: Path, autoemx_home: Path):
    package_file, package_values = _package(tmp_path, V1)
    assert paths.load_local_defaults(package_file, package_values) == package_values
    text = _local_file().read_text(encoding="utf-8")
    assert "max_k: int = 6" in text and "license: Optional[str] = None" in text
    # The code of the package file is not copied: running it from the local file would apply the local defaults again
    assert "_apply" not in text


def test_unchanged_values_follow_the_package_and_changed_values_are_kept(
    tmp_path: Path, autoemx_home: Path, caplog: pytest.LogCaptureFixture
):
    paths.load_local_defaults(*_package(tmp_path, V1))
    _edit_local("license: Optional[str] = None", 'license: Optional[str] = "CC-BY-4.0"')
    _edit_local("beam_energy: float = 15.0", "beam_energy: float = 20.0")

    # New version of the package: max_k and beam_energy changed, a default added
    v2 = V1.replace("max_k: int = 6", "max_k: int = 8").replace("beam_energy: float = 15.0", "beam_energy: float = 10.0")
    v2 = v2.replace("license: Optional[str] = None\n", "license: Optional[str] = None\nn_spectra: int = 50\n")
    with caplog.at_level(logging.INFO):
        values = paths.load_local_defaults(*_package(tmp_path, v2))
    assert values == {"max_k": 8, "beam_energy": 20.0, "license": "CC-BY-4.0", "n_spectra": 50}
    assert "beam_energy" in caplog.text  # reported as changed locally
    # The local file holds the updated and added values, so it reads the same without the package
    text = _local_file().read_text(encoding="utf-8")
    assert "max_k: int = 8" in text and "n_spectra: int = 50" in text and "beam_energy: float = 20.0" in text

    # A value set back to an earlier package value follows the package again
    _edit_local("beam_energy: float = 20.0", "beam_energy: float = 15.0")
    assert paths.load_local_defaults(*_package(tmp_path, v2))["beam_energy"] == 10.0


def test_unknown_names_are_ignored(tmp_path: Path, autoemx_home: Path, caplog: pytest.LogCaptureFixture):
    package = _package(tmp_path, V1)
    paths.load_local_defaults(*package)
    _edit_local("max_k: int = 6", "max_k: int = 6\nmax_kk = 9")
    with caplog.at_level(logging.WARNING):
        assert "max_kk" not in paths.load_local_defaults(*package)
    assert "max_kk" in caplog.text


def test_broken_local_file_keeps_package_defaults(tmp_path: Path, autoemx_home: Path, caplog: pytest.LogCaptureFixture):
    package = _package(tmp_path, V1)
    paths.load_local_defaults(*package)
    _local_file().write_text("max_k = (\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert paths.load_local_defaults(*package) == {}
    assert "not used" in caplog.text
    assert _local_file().read_text(encoding="utf-8") == "max_k = (\n"  # left for the user to fix


@pytest.fixture
def reload_defaults():
    """Reload the defaults module, then restore it."""
    yield lambda: importlib.reload(dflt)
    importlib.reload(dflt)


def test_defaults_module_applies_local_values(autoemx_home: Path, reload_defaults):
    reload_defaults()  # creates the local file of this test's AutoEMX folder
    _edit_local("dataset_license: Optional[str] = None", 'dataset_license: Optional[str] = "CC-BY-4.0"')
    assert reload_defaults().dataset_license == "CC-BY-4.0"
