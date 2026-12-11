"""AutoEMX version.

Single source of the version: read by pyproject.toml (setuptools dynamic version), docs/conf.py, and stored in
the ledgers AutoEMX writes. Unlike the installed package metadata, it stays correct in editable installs.
"""

__version__ = "1.8.0"

# Version recorded for quantification runs computed before AutoEMX recorded its version
LEGACY_VERSION = "<=1.4.0"

# Version recorded for clustering configs saved before AutoEMX recorded their version
CLUSTERING_LEGACY_VERSION = "<=1.8.0"

# Publication to cite for AutoEMX, recorded in each ledger
AUTOEMX_CITATION = "https://doi.org/10.1038/s41467-026-76633-x"
