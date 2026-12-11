#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON schema of the sample ledgers (ledger.json), so that they can be read and validated without AutoEMX.

The schema is generated from the ledger models (SampleLedger) and shipped with the package as
``autoemx/data/schemas/ledger_schema.json``. Each ledger links to the schema of the AutoEMX version that saved it
through its ``"$schema"`` key (SampleLedger.json_schema), at the git tag of that version.

Regenerate the file after changing the ledger models (a test checks that it is up to date)::

    python -m autoemx.config.ledger_schema_export
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from autoemx._version import __version__ as AUTOEMX_VERSION
from autoemx.config.schema_models.ledger import LEDGER_SCHEMA_URL, SampleLedger

PACKAGE_LEDGER_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "data" / "schemas" / "ledger_schema.json"


def ledger_json_schema() -> Dict[str, Any]:
    """JSON schema (draft 2020-12) of the ledger files written by the installed version of AutoEMX."""
    schema = SampleLedger.model_json_schema(mode="serialization")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": LEDGER_SCHEMA_URL,
        "title": f"AutoEMX sample ledger (AutoEMX {AUTOEMX_VERSION})",
        **{key: value for key, value in schema.items() if key != "title"},
    }


def ledger_json_schema_text() -> str:
    """The schema as written to the schema file."""
    return json.dumps(ledger_json_schema(), indent=2, ensure_ascii=False) + "\n"


def write_ledger_schema(path: Path | str = PACKAGE_LEDGER_SCHEMA_PATH) -> Path:
    """Write the ledger JSON schema to ``path`` (by default, the schema file of the package)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ledger_json_schema_text(), encoding="utf-8")
    return path


def _main() -> None:
    """Write the package schema file, from the package defaults: field defaults read from autoemx.config.defaults
    would otherwise include the values of the local defaults file (~/.autoemx/defaults.py) of this computer."""
    import os
    import subprocess
    import sys
    import tempfile

    if os.environ.get(_PACKAGE_DEFAULTS_ENV) == "1":
        print(f"Ledger JSON schema written to {write_ledger_schema()}")
        return
    with tempfile.TemporaryDirectory(prefix="autoemx_home_") as home:
        env = {**os.environ, "AUTOEMX_HOME": home, _PACKAGE_DEFAULTS_ENV: "1"}
        subprocess.run([sys.executable, "-m", "autoemx.config.ledger_schema_export"], env=env, check=True)


# Set when the schema is generated in a separate process with an empty local AutoEMX folder
_PACKAGE_DEFAULTS_ENV = "AUTOEMX_SCHEMA_EXPORT_PACKAGE_DEFAULTS"


if __name__ == "__main__":
    _main()
