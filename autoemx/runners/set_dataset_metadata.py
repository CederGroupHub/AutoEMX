#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Set the descriptive metadata of a sample ledger: creators, license, description and persistent identifiers.

New ledgers take their creators and license from defaults.dataset_creators and defaults.dataset_license (or from the
``dataset_metadata`` argument of the runners). This runner adds or changes the metadata of a ledger that already
exists, e.g. one created before the metadata was recorded, or after depositing the data and getting a DOI.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

import autoemx.config.defaults as dflt
from autoemx.config.ledger_io import load_sample_ledger
from autoemx.config.ledger_schemas import Creator, DatasetMetadata, SampleLedger
from autoemx.runners.reinitialize_ledger import _resolve_sample_dir
from autoemx.runners.set_active_analysis import _ledger_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def set_dataset_metadata(
    creators: Optional[List[Union[Creator, Dict[str, Any]]]] = None,
    license: Optional[str] = None,
    description: Optional[str] = None,
    identifiers: Optional[List[str]] = None,
    use_defaults: bool = False,
    sample_path: Optional[str] = None,
    sample_ID: Optional[str] = None,
    project_path: Optional[str] = None,
) -> SampleLedger:
    """
    Set the metadata of a sample ledger. Only the fields given are changed; the others are kept.

    Parameters
    ----------
    creators : list of dict or Creator, optional
        Creators of the data, each with 'name' and optionally 'orcid' and 'affiliation', e.g.
        ``[{'name': 'A. Smith', 'orcid': '0000-0002-1825-0097', 'affiliation': 'UC Berkeley'}]``.
        Replaces the creators of the ledger.
    license : str, optional
        License of the data, as an SPDX identifier (e.g. 'CC-BY-4.0').
    description : str, optional
        Free-text description of the dataset.
    identifiers : list of str, optional
        Persistent identifiers of the data, e.g. the DOI of a repository deposit. Replaces the identifiers of the
        ledger.
    use_defaults : bool, optional
        If True, creators and license not given are taken from defaults.dataset_creators and
        defaults.dataset_license. Default is False.
    sample_path : str, optional
        Full path to the sample folder containing ledger.json.
    sample_ID : str, optional
        Sample identifier. Used only when sample_path is not provided.
    project_path : str, optional
        Parent directory containing sample folders. Used with sample_ID.

    Returns
    -------
    SampleLedger
        The updated ledger, saved to ledger.json.
    """
    if use_defaults:
        creators = creators if creators is not None else list(dflt.dataset_creators)
        license = license if license is not None else dflt.dataset_license

    sample_dir = _resolve_sample_dir(sample_path, sample_ID, project_path)
    ledger_path = _ledger_path(sample_dir)
    ledger = load_sample_ledger(ledger_path)

    updates = {
        "creators": creators,
        "license": license,
        "description": description,
        "identifiers": identifiers,
    }
    metadata = ledger.metadata.model_dump()
    metadata.update({key: value for key, value in updates.items() if value is not None})
    ledger.metadata = DatasetMetadata.model_validate(metadata)

    ledger.to_json_file(ledger_path)
    logging.info(f"✅ Metadata of sample '{ledger.sample_id}' updated: {ledger.metadata.model_dump()}")
    return ledger
