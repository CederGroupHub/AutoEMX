#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ledgers do not save the absolute path of the sample folder: it is the folder of ledger.json when loaded."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

import autoemx.utils.constants as cnst
from autoemx.config.ledger_io import load_sample_ledger
from autoemx.config.ledger_schemas import SampleLedger

from ci_paths import INPUTS_DIR, K412_CLUSTER_MINI_ID

LEDGER_FILE = cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    sample_dir = tmp_path / K412_CLUSTER_MINI_ID
    shutil.copytree(INPUTS_DIR / K412_CLUSTER_MINI_ID, sample_dir)
    return sample_dir / LEDGER_FILE


def test_old_ledger_saved_path_is_ignored_and_dropped(ledger_path: Path):
    payload = json.loads(ledger_path.read_text())
    payload["sample_path"] = "/somewhere/else/entirely"
    ledger_path.write_text(json.dumps(payload))
    ledger = SampleLedger.from_json_file(ledger_path)
    assert ledger.sample_path == str(ledger_path.parent.resolve())
    ledger.to_json_file(ledger_path)
    assert "sample_path" not in json.loads(ledger_path.read_text())


def test_moved_sample_folder_loads_with_its_new_location(ledger_path: Path, tmp_path: Path):
    load_sample_ledger(ledger_path).to_json_file(ledger_path)
    moved = shutil.move(str(ledger_path.parent), str(tmp_path / "moved" / "sample"))
    ledger = load_sample_ledger(Path(moved) / LEDGER_FILE)
    assert ledger.sample_path == str(Path(moved).resolve())
    assert ledger.spectra and all(
        (Path(ledger.sample_path) / s.spectrum_relpath).exists() for s in ledger.spectra if s.spectrum_relpath
    )


def test_paths_outside_the_sample_folder_are_rejected_without_a_folder(ledger_path: Path):
    payload = json.loads(ledger_path.read_text())
    payload.pop("sample_path", None)
    assert SampleLedger.model_validate(payload).sample_path is None
    payload["spectra"][0]["spectrum_relpath"] = "../other_sample/spectra/x.msa"
    with pytest.raises(ValidationError, match="cannot contain"):
        SampleLedger.model_validate(payload)


def test_loading_removes_the_saved_path_from_the_file(ledger_path: Path):
    payload = json.loads(ledger_path.read_text())
    payload["sample_path"] = "/somewhere/else/entirely"
    ledger_path.write_text(json.dumps(payload))
    load_sample_ledger(ledger_path)
    assert "sample_path" not in json.loads(ledger_path.read_text())
    # A file without it is not rewritten by loading
    mtime = ledger_path.stat().st_mtime_ns
    load_sample_ledger(ledger_path)
    assert ledger_path.stat().st_mtime_ns == mtime
