.. _advanced_local_defaults:

Changing the Default Values
================================================

The default values of `AutoEMX` (microscope ID, beam energy, number of spectra, clustering settings, ...) are defined
in ``autoemx/config/defaults.py``. To change them, edit your local defaults file:

- ``~/.autoemx/defaults.py`` (on Windows, ``C:\Users\<user>\.autoemx\defaults.py``)

It is created the first time `AutoEMX` is imported, as a copy of the package defaults. Edit the values you want to
change, e.g.:

.. code-block:: python

   microscope_ID: str = 'MyMicroscope'
   dataset_creators: List[Dict[str, Any]] = [{'name': 'A. Smith', 'orcid': '0000-0002-1825-0097'}]
   dataset_license: Optional[str] = 'CC-BY-4.0'

Changes apply the next time `AutoEMX` is imported (restart Python, or the GUI).

As for the local standards files, the values you have not changed follow the package: when a new version of
`AutoEMX` changes a default, the value in your file is updated, and defaults added by new versions are appended to
it. The values you changed are kept. A value counts as unchanged when it equals a value the package has published,
recorded in ``~/.autoemx/defaults_published.json``. To go back to the default of `AutoEMX`, set the value back or
delete its line.

A value whose name is not a default (e.g. misspelled) is reported and ignored. If the file cannot be run, the
package defaults apply, the error is reported, and the file is left for you to fix.

A script can also change a value for its own run, before the value is used:

.. code-block:: python

   import autoemx.config.defaults as dflt
   dflt.dataset_creators = [{'name': 'A. Smith'}]

Dataset metadata
----------------

``dataset_creators`` and ``dataset_license`` are recorded in the metadata of each new sample ledger, with a unique
dataset id (``dataset_uuid``). The runners that create ledgers also take a ``dataset_metadata`` argument for a single
run. To add or change the metadata of existing ledgers (e.g. the DOI of a repository deposit), use
:func:`autoemx.runners.set_dataset_metadata.set_dataset_metadata`.

The environment variable ``AUTOEMX_HOME`` replaces the folder ``~/.autoemx``.
