.. _advanced_data_deposit:

Depositing Data in a Repository
================================================

`AutoEMX` records with each sample what is needed to share its data following the FAIR principles (Findable,
Accessible, Interoperable, Reusable):

- a permanent dataset identifier (``dataset_uuid``), kept if the folder or the sample ID is renamed;
- the creators of the data (with their ORCID iD), its license, a description, and persistent identifiers such as the
  DOI of a deposit (``metadata``, see :ref:`advanced_local_defaults` to set default creators and license);
- the AutoEMX version and date of every quantification run and clustering analysis, and the reference values (with
  the date of their reference mean) each run used;
- the link to the JSON schema of the ledger, which documents every field and its unit
  (see :ref:`advanced_ledger_schema`).

Setting the metadata of existing samples
----------------------------------------

Ledgers created before the metadata was recorded have none. Set it, or change it, with
:func:`autoemx.runners.set_dataset_metadata.set_dataset_metadata`:

.. code-block:: python

   from autoemx.runners.set_dataset_metadata import set_dataset_metadata

   set_dataset_metadata(use_defaults=True, sample_path="...")  # creators and license from the defaults
   set_dataset_metadata(creators=[{"name": "A. Smith", "orcid": "0000-0002-1825-0097"}], license="CC-BY-4.0",
                        sample_path="...")

Packaging samples for deposit
-----------------------------

:func:`autoemx.runners.export_for_deposit.export_for_deposit` (script ``Export_For_Deposit.py``) writes a deposit
folder, and a zip file of it, with:

- a copy of each sample folder: ledger, spectra, images and, unless ``include_analysis=False``, the analysis output
  folders. The copied ledgers are saved in the current format, with the metadata of the deposit;
- ``ledger_schema.json``, the schema of the ledgers;
- ``README.md``, describing the samples (elements, number of spectra, beam energy, microscope, detector, measurement
  dates found in the spectrum files), the contents and how to read them, and how to cite;
- ``ro-crate-metadata.json``, `RO-Crate <https://www.researchobject.org/ro-crate/>`_ metadata of the deposit;
- ``zenodo_metadata.json``, the deposit metadata in the format of the Zenodo API, to copy in the upload form.

.. code-block:: python

   from autoemx.runners.export_for_deposit import export_for_deposit

   export_for_deposit("~/AutoEMX_deposits", sample_IDs=["Sample_1", "Sample_2"], project_path="...",
                      title="SEM-EDS of ...", metadata={"description": "..."})

Creators and license must be set, either in the ledgers (which must then agree) or with the ``metadata`` argument.
The sample folders are not changed, except that a ledger saved before ledgers had a dataset identifier is saved once
with it, so that the sample and its deposited copy share it.

Zenodo lists creators as "Family name, Given names": check the creators in the upload form. After depositing, record
the DOI in the ledgers of the samples:

.. code-block:: python

   set_dataset_metadata(identifiers=["https://doi.org/10.5281/zenodo...."], sample_path="...")
