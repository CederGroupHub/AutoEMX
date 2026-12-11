#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ledgers record a permanent dataset id, the AutoEMX citation, and creators/license from the defaults or scripts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

import autoemx.config.defaults as dflt
import autoemx.utils.constants as cnst
from autoemx._version import AUTOEMX_CITATION
from autoemx.config.ledger_io import create_sample_ledger
from autoemx.config.ledger_schemas import Creator, DatasetMetadata, SampleLedger
from autoemx.runners.set_dataset_metadata import set_dataset_metadata

from ci_paths import INPUTS_DIR, K412_CLUSTER_MINI_ID

ORCID = "0000-0002-1825-0097"


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    """Copy of a ledger saved before the dataset id and metadata existed."""
    sample_dir = tmp_path / K412_CLUSTER_MINI_ID
    shutil.copytree(INPUTS_DIR / K412_CLUSTER_MINI_ID, sample_dir)
    return sample_dir / (cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT)


@pytest.fixture
def creator_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults set by a script."""
    monkeypatch.setattr(dflt, "dataset_creators", [{"name": "A. Smith", "orcid": ORCID}])
    monkeypatch.setattr(dflt, "dataset_license", "CC-BY-4.0")


def test_orcid_is_normalized_and_validated():
    assert Creator(name="A. Smith", orcid=f"https://orcid.org/{ORCID}").orcid == ORCID
    assert Creator(name="A. Smith", orcid="0000-0002-1694-233x").orcid == "0000-0002-1694-233X"
    with pytest.raises(ValidationError):
        Creator(name="A. Smith", orcid="1234")
    with pytest.raises(ValidationError):
        Creator(name=" ")


def test_old_ledger_gets_permanent_id_but_no_metadata(ledger_path: Path):
    payload = json.loads(ledger_path.read_text())
    assert "dataset_uuid" not in payload and "metadata" not in payload
    ledger = SampleLedger.from_json_file(ledger_path)
    # Its creators are unknown: the defaults are not applied to it
    assert ledger.metadata == DatasetMetadata()
    assert ledger.software_citation == AUTOEMX_CITATION
    # The id given when loaded is kept from the next save
    ledger.to_json_file(ledger_path)
    assert SampleLedger.from_json_file(ledger_path).dataset_uuid == ledger.dataset_uuid


def test_new_ledger_takes_metadata_from_defaults_set_by_script(ledger_path: Path, creator_defaults):
    configs = SampleLedger.from_json_file(ledger_path).configs
    first = create_sample_ledger(ledger_path.parent, "new", configs)
    second = create_sample_ledger(ledger_path.parent, "new", configs)
    assert [c.name for c in first.metadata.creators] == ["A. Smith"]
    assert first.metadata.creators[0].orcid == ORCID
    assert first.metadata.license == "CC-BY-4.0"
    assert first.dataset_uuid != second.dataset_uuid


def test_new_ledger_metadata_given_explicitly(ledger_path: Path, creator_defaults):
    configs = SampleLedger.from_json_file(ledger_path).configs
    metadata = DatasetMetadata(creators=[{"name": "B. Jones"}], license="CC0-1.0")
    ledger = create_sample_ledger(ledger_path.parent, "new", configs, metadata=metadata)
    assert [c.name for c in ledger.metadata.creators] == ["B. Jones"]
    assert ledger.metadata.license == "CC0-1.0"


def test_set_dataset_metadata_changes_only_given_fields(ledger_path: Path, creator_defaults):
    set_dataset_metadata(use_defaults=True, sample_path=str(ledger_path.parent))
    ledger = set_dataset_metadata(identifiers=["https://doi.org/10.5281/zenodo.1"], sample_path=str(ledger_path.parent))
    assert [c.name for c in ledger.metadata.creators] == ["A. Smith"]
    assert ledger.metadata.license == "CC-BY-4.0"
    assert ledger.metadata.identifiers == ["https://doi.org/10.5281/zenodo.1"]
    assert SampleLedger.from_json_file(ledger_path).metadata == ledger.metadata
