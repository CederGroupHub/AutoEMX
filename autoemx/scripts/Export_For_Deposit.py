#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Package samples for deposit in a data repository (e.g. Zenodo).

Writes a deposit folder, and a zip file of it, holding a copy of each sample folder (ledger, spectra, images and
analysis outputs), the JSON schema of the ledgers, a README, and the repository metadata (RO-Crate and Zenodo).
The sample folders are not changed.

Creators and license are taken from the ledgers (set with autoemx.runners.set_dataset_metadata, or from the defaults
dataset_creators and dataset_license), unless given below. After depositing, record the DOI in the ledgers with
autoemx.runners.set_dataset_metadata.set_dataset_metadata(identifiers=[<DOI URL>], ...).

This script is a thin wrapper around the runner:
autoemx.runners.export_for_deposit.export_for_deposit

Use one of the following input modes:
1) sample_paths: full paths of the sample folders containing ledger.json
2) sample_IDs + project_path: sample folder names and their parent directory
"""

# =============================================================================
# Samples
# =============================================================================
from pathlib import Path
import autoemx.utils.constants as cnst

# Option A: Full paths of the sample folders (each contains ledger.json)
sample_paths = None

# Option B: Sample identifiers + project path (parent directory of the sample folders)
sample_IDs = ["Wulfenite_example"]
# Defaults to examples/Results in the repository, so execution cwd does not matter.
project_path = str(Path(__file__).resolve().parents[2] / "examples" / cnst.RESULTS_DIR)

# =============================================================================
# Deposit
# =============================================================================
output_dir = str(Path.home() / "AutoEMX_deposits")  # Folder in which the deposit is written
deposit_name = None  # Name of the deposit folder and zip file. None: 'AutoEMX_deposit_<date>'
title = None  # Title of the dataset. None: built from the sample IDs
# Metadata of the deposit; fields left out are taken from the ledgers. E.g.
# metadata = {"creators": [{"name": "A. Smith", "orcid": "0000-0002-1825-0097", "affiliation": "UC Berkeley"}],
#             "license": "CC-BY-4.0", "description": "..."}
metadata = None
include_analysis = True  # Include the analysis output folders (they can be regenerated from the ledgers)

# =============================================================================
# Run
# =============================================================================
from autoemx.runners.export_for_deposit import export_for_deposit

export_for_deposit(
    output_dir,
    sample_paths=sample_paths,
    sample_IDs=sample_IDs,
    project_path=project_path,
    deposit_name=deposit_name,
    title=title,
    metadata=metadata,
    include_analysis=include_analysis,
)
