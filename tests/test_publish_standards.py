#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publishing the local standards file of an instrument to the package (on a copy of the package folder)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import autoemx._paths as paths
from autoemx.runners.publish_standards import publish_standards

MICROSCOPE_ID = "PhenomXL"
STDS_FILENAME = "EDS_Stds_15keV.json"


@pytest.fixture
def package_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy of the package calibrations in a git checkout, used instead of the package."""
    calibrations = tmp_path / "repo" / "autoemx" / "calibrations"
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (calibrations / MICROSCOPE_ID).mkdir(parents=True)
    shutil.copy2(paths.package_calibration_dir(MICROSCOPE_ID) / STDS_FILENAME, calibrations / MICROSCOPE_ID / STDS_FILENAME)
    paths.user_calibration_dir(MICROSCOPE_ID)  # local folder filled from the real package
    monkeypatch.setattr(paths, "PACKAGE_CALIBRATIONS_DIR", calibrations)
    return calibrations / MICROSCOPE_ID


def test_local_standards_published_with_report(package_copy: Path):
    local_file = paths.user_calibration_dir(MICROSCOPE_ID) / STDS_FILENAME
    local_file.write_text(local_file.read_text() + "\n")  # updated locally

    published = publish_standards(MICROSCOPE_ID, 15)

    assert published == package_copy / STDS_FILENAME
    assert published.read_bytes() == local_file.read_bytes()
    assert (package_copy / "experimental_standards_details_15keV.txt").exists()
    # Published values added to the history of the file, and the local file records the package file as its base
    from autoemx.calibrations.standards_sync import load_published_history, package_base_path, published_history_path
    assert load_published_history(published_history_path(published))
    assert package_base_path(local_file).read_bytes() == published.read_bytes()


def test_identical_standards_not_published_again(package_copy: Path):
    assert publish_standards(MICROSCOPE_ID, 15) is None
    assert not (package_copy / "experimental_standards_details_15keV.txt").exists()


def test_not_published_outside_git_checkout(package_copy: Path):
    shutil.rmtree(package_copy.parents[2] / ".git")
    with pytest.raises(RuntimeError, match="git checkout"):
        publish_standards(MICROSCOPE_ID, 15)


def test_missing_local_standards(package_copy: Path):
    with pytest.raises(FileNotFoundError, match="No local standards file"):
        publish_standards(MICROSCOPE_ID, 20)


def test_dry_run_lists_changes_without_publishing(package_copy: Path, capsys: pytest.CaptureFixture):
    import json
    local_file = paths.user_calibration_dir(MICROSCOPE_ID) / STDS_FILENAME
    package_file = package_copy / STDS_FILENAME
    package_before = package_file.read_bytes()
    payload = json.loads(local_file.read_text())
    line = next(line for lines in payload["standards_by_mode"].values() for line in lines.values()
                if line.get("entries") and line.get("reference_mean"))
    entry = line["entries"][0]
    entry["Corrected_PB"] = entry["Corrected_PB"] * 2
    line["reference_mean"]["Corrected_PB"] = line["reference_mean"]["Corrected_PB"] * 2
    local_file.write_text(json.dumps(payload, indent=2))

    assert publish_standards(MICROSCOPE_ID, 15, dry_run=True) is None

    out = capsys.readouterr().out
    assert "Updated (1)" in out and "Corrected_PB" in out and "No file was changed" in out
    assert "Reference means changed (1)" in out
    assert package_file.read_bytes() == package_before
    assert not (package_copy / "experimental_standards_details_15keV.txt").exists()
    from autoemx.calibrations.standards_sync import published_history_path
    assert not published_history_path(package_file).exists()
