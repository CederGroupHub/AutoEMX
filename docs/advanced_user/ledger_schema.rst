.. _advanced_ledger_schema:

Ledger Format and JSON Schema
================================================

Everything `AutoEMX` records about a sample (configurations, spectra, particles, quantification runs, clustering
analyses, particle size statistics, and the dataset metadata) is kept in the sample ledger, ``ledger.json``, in the
sample folder. The spectra themselves are separate ``.msa`` files (EMSA/MAS format) in its ``spectra`` folder,
referenced from the ledger by relative paths.

The structure of the ledger is described by a JSON schema (draft 2020-12), so that it can be read and validated
without `AutoEMX`:

- :download:`ledger_schema.json <../../autoemx/data/schemas/ledger_schema.json>` (shipped with the package as
  ``autoemx/data/schemas/ledger_schema.json``)

Each ledger starts with a ``"$schema"`` key giving the URL of the schema of the `AutoEMX` version that saved it, and
records that version in ``autoemx_version``. The description of each field in the schema gives its unit.

The ledger does not record where the sample folder is: paths inside it are relative to the folder of ``ledger.json``,
so a sample folder can be moved, copied or shared as it is. Ledgers saved by earlier versions with an absolute
``sample_path`` are saved again without it when loaded.

To validate a ledger, e.g. with the ``jsonschema`` package:

.. code-block:: python

   import json
   import jsonschema
   from autoemx.config.ledger_schema_export import ledger_json_schema

   with open("ledger.json") as f:
       jsonschema.validate(json.load(f), ledger_json_schema())

For developers: after changing the ledger models, regenerate the schema file (a test checks that it is up to date)::

   python -m autoemx.config.ledger_schema_export
