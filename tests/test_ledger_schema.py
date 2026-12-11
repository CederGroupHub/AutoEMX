#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The JSON schema of the ledgers is shipped up to date, and each saved ledger links to it and follows it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import autoemx.utils.constants as cnst
from autoemx.config.ledger_schema_export import PACKAGE_LEDGER_SCHEMA_PATH, ledger_json_schema_text
from autoemx.config.ledger_schemas import SampleLedger
from autoemx.config.schema_models.ledger import LEDGER_SCHEMA_URL

from ci_paths import INPUTS_DIR, K412_CLUSTER_MINI_ID


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    sample_dir = tmp_path / K412_CLUSTER_MINI_ID
    shutil.copytree(INPUTS_DIR / K412_CLUSTER_MINI_ID, sample_dir)
    return sample_dir / (cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT)


def test_package_schema_file_is_up_to_date():
    assert PACKAGE_LEDGER_SCHEMA_PATH.read_text(encoding="utf-8") == ledger_json_schema_text(), (
        "The ledger models changed: regenerate the schema with `python -m autoemx.config.ledger_schema_export`"
    )


def test_saved_ledger_links_to_its_schema_first(ledger_path: Path):
    assert "$schema" not in json.loads(ledger_path.read_text())  # saved before the link existed
    SampleLedger.from_json_file(ledger_path).to_json_file(ledger_path)
    payload = json.loads(ledger_path.read_text())
    assert next(iter(payload)) == "$schema"
    assert payload["$schema"] == LEDGER_SCHEMA_URL
    assert SampleLedger.from_json_file(ledger_path).json_schema == LEDGER_SCHEMA_URL


def test_saved_ledger_follows_the_schema(ledger_path: Path):
    jsonschema = pytest.importorskip("jsonschema")
    SampleLedger.from_json_file(ledger_path).to_json_file(ledger_path)
    schema = json.loads(PACKAGE_LEDGER_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(ledger_path.read_text()), schema)
