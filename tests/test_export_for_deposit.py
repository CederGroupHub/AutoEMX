#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Samples are packaged for deposit with their ledgers, spectra, README, schema and repository metadata."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

import autoemx.utils.constants as cnst
from autoemx.config.ledger_schemas import SampleLedger
from autoemx.runners.export_for_deposit import export_for_deposit
from autoemx.runners.set_dataset_metadata import set_dataset_metadata

from ci_paths import INPUTS_DIR, K412_CLUSTER_MINI_ID, WULFENITE_MINI_ID

LEDGER_FILE = cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT
METADATA = {"creators": [{"name": "A. Smith", "orcid": "0000-0002-1825-0097"}], "license": "CC-BY-4.0"}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    for sample_id in (K412_CLUSTER_MINI_ID, WULFENITE_MINI_ID):
        shutil.copytree(INPUTS_DIR / sample_id, project / sample_id)
    (project / K412_CLUSTER_MINI_ID / "analysis_quant0_clust0").mkdir()
    (project / K412_CLUSTER_MINI_ID / "analysis_quant0_clust0" / "Clusters.csv").write_text("a,b\n")
    (project / K412_CLUSTER_MINI_ID / ".DS_Store").write_text("")
    return project


def _export(project: Path, tmp_path: Path, **kwargs) -> Path:
    return export_for_deposit(str(tmp_path / "out"), sample_IDs=[K412_CLUSTER_MINI_ID, WULFENITE_MINI_ID],
                              project_path=str(project), **kwargs)


def test_deposit_contents(project: Path, tmp_path: Path):
    deposit = _export(project, tmp_path, deposit_name="dep", metadata=METADATA)
    assert {p.name for p in deposit.iterdir()} == {
        "README.md", "ledger_schema.json", "ro-crate-metadata.json", "zenodo_metadata.json",
        K412_CLUSTER_MINI_ID, WULFENITE_MINI_ID}
    sample = deposit / K412_CLUSTER_MINI_ID
    assert (sample / "analysis_quant0_clust0" / "Clusters.csv").exists()
    assert not (sample / ".DS_Store").exists()
    assert len(list((sample / cnst.SPECTRA_DIR).glob("*.msa"))) == 6

    # Copied ledgers: current format, deposit metadata, same dataset UUID as the source
    payload = json.loads((sample / LEDGER_FILE).read_text())
    assert "sample_path" not in payload and next(iter(payload)) == "$schema"
    assert payload["metadata"]["license"] == "CC-BY-4.0"
    source = json.loads((project / K412_CLUSTER_MINI_ID / LEDGER_FILE).read_text())
    assert payload["dataset_uuid"] == source["dataset_uuid"]
    assert source["metadata"]["license"] is None  # the source keeps its own metadata

    readme = (deposit / "README.md").read_text()
    assert "A. Smith (ORCID 0000-0002-1825-0097)" in readme and source["dataset_uuid"] in readme
    zenodo = json.loads((deposit / "zenodo_metadata.json").read_text())["metadata"]
    assert zenodo["upload_type"] == "dataset" and zenodo["license"] == "cc-by-4.0"
    assert zenodo["creators"] == [{"name": "A. Smith", "orcid": "0000-0002-1825-0097"}]
    crate = {entity["@id"]: entity for entity in json.loads((deposit / "ro-crate-metadata.json").read_text())["@graph"]}
    assert crate["./"]["author"] == [{"@id": "https://orcid.org/0000-0002-1825-0097"}]
    assert crate[f"{K412_CLUSTER_MINI_ID}/"]["identifier"] == f"urn:uuid:{source['dataset_uuid']}"

    with zipfile.ZipFile(deposit.with_suffix(".zip")) as archive:
        assert f"dep/{K412_CLUSTER_MINI_ID}/{LEDGER_FILE}" in archive.namelist()


def test_analysis_folders_left_out(project: Path, tmp_path: Path):
    deposit = _export(project, tmp_path, metadata=METADATA, include_analysis=False, make_zip=False)
    assert not (deposit / K412_CLUSTER_MINI_ID / "analysis_quant0_clust0").exists()
    assert not deposit.with_suffix(".zip").exists()


def test_metadata_required_and_consistent(project: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="no creators and no license"):
        _export(project, tmp_path)
    # From the ledgers, when they agree
    for sample_id in (K412_CLUSTER_MINI_ID, WULFENITE_MINI_ID):
        set_dataset_metadata(**METADATA, sample_path=str(project / sample_id))
    deposit = _export(project, tmp_path, deposit_name="from_ledgers")
    assert SampleLedger.from_json_file(deposit / WULFENITE_MINI_ID / LEDGER_FILE).metadata.license == "CC-BY-4.0"
    # Not when they disagree
    set_dataset_metadata(license="CC0-1.0", sample_path=str(project / WULFENITE_MINI_ID))
    with pytest.raises(ValueError, match="different license"):
        _export(project, tmp_path, deposit_name="disagree")


def test_existing_deposit_is_not_overwritten(project: Path, tmp_path: Path):
    _export(project, tmp_path, deposit_name="dep", metadata=METADATA)
    with pytest.raises(FileExistsError):
        _export(project, tmp_path, deposit_name="dep", metadata=METADATA)
    _export(project, tmp_path, deposit_name="dep", metadata=METADATA, overwrite=True)
