#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Package samples for deposit in a data repository (e.g. Zenodo).

The deposit folder holds a copy of each sample folder (ledger, spectra, images and, optionally, analysis outputs),
the JSON schema of the ledgers, a README, and metadata built from the ledgers:

- ``ro-crate-metadata.json``: RO-Crate (https://w3id.org/ro/crate/1.1) metadata, which travels with the data;
- ``zenodo_metadata.json``: the deposit metadata in the format of the Zenodo API (``{"metadata": {...}}``), to copy
  in the upload form or send with the API.

The sample folders are only read, except for ledgers saved before ledgers had a dataset UUID: they are saved once
with the UUID they get when loaded, so that each sample and its deposited copy share it. The copied ledgers are saved in the format of the installed AutoEMX (without the
absolute path of the sample folder, with the link to their schema) and with the metadata of the deposit.
After depositing, record the DOI in the ledgers with ``set_dataset_metadata(identifiers=[<DOI URL>], ...)``.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import autoemx.utils.constants as cnst
from autoemx._version import AUTOEMX_CITATION, __version__ as AUTOEMX_VERSION
from autoemx.config.ledger_schema_export import PACKAGE_LEDGER_SCHEMA_PATH
from autoemx.config.ledger_schemas import Creator, DatasetMetadata, SampleLedger
from autoemx.config.schema_models.ledger import LEDGER_SCHEMA_URL
from autoemx.runners.reinitialize_ledger import _resolve_sample_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

AUTOEMX_REPOSITORY_URL = "https://github.com/CederGroupHub/AutoEMX"
LEDGER_FILE = cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT
SCHEMA_FILE = "ledger_schema.json"
README_FILE = "README.md"
RO_CRATE_FILE = "ro-crate-metadata.json"
ZENODO_FILE = "zenodo_metadata.json"
KEYWORDS = ["scanning electron microscopy", "energy-dispersive X-ray spectroscopy", "SEM-EDS", "AutoEMX"]


@dataclass
class _SampleSummary:
    """What the README and metadata say about one sample of the deposit."""

    sample_id: str
    dataset_uuid: str
    elements: List[str]
    sample_type: Optional[str]
    microscope_id: Optional[str]
    n_spectra: int
    n_quantifications: int
    beam_energies_keV: List[str] = field(default_factory=list)
    detectors: List[str] = field(default_factory=list)
    instruments: List[str] = field(default_factory=list)
    owners: List[str] = field(default_factory=list)
    dates: List[date] = field(default_factory=list)
    description: Optional[str] = None


def export_for_deposit(
    output_dir: str,
    sample_paths: Optional[Sequence[str]] = None,
    sample_IDs: Optional[Sequence[str]] = None,
    project_path: Optional[str] = None,
    deposit_name: Optional[str] = None,
    title: Optional[str] = None,
    metadata: Optional[Union[DatasetMetadata, Dict[str, Any]]] = None,
    include_analysis: bool = True,
    make_zip: bool = True,
    overwrite: bool = False,
) -> Path:
    """
    Package samples for deposit in a data repository.

    Parameters
    ----------
    output_dir : str
        Folder in which the deposit folder (and its zip file) is created.
    sample_paths : list of str, optional
        Full paths of the sample folders, each containing ledger.json.
    sample_IDs : list of str, optional
        Sample identifiers. Used with project_path, when sample_paths is not provided.
    project_path : str, optional
        Folder containing the sample folders. Used with sample_IDs.
    deposit_name : str, optional
        Name of the deposit folder and zip file. Default: 'AutoEMX_deposit_<date>'.
    title : str, optional
        Title of the dataset. Default: built from the sample IDs.
    metadata : DatasetMetadata or dict, optional
        Metadata of the deposit (creators, license, description, identifiers). Fields given replace those of the
        ledgers; the others are taken from the ledgers, which must then agree on them. Creators and a license are
        required, from either source.
    include_analysis : bool, optional
        If True (default), the analysis output folders of the samples (e.g. 'analysis_quant0_clust0') are included.
        They can be regenerated from the ledgers.
    make_zip : bool, optional
        If True (default), also write '<deposit_name>.zip' next to the deposit folder.
    overwrite : bool, optional
        If True, replace an existing deposit folder and zip file of the same name. Default is False.

    Returns
    -------
    Path
        The deposit folder.
    """
    sample_dirs = _resolve_sample_dirs(sample_paths, sample_IDs, project_path)
    ledgers = [_load_with_saved_uuid(sample_dir / LEDGER_FILE) for sample_dir in sample_dirs]
    deposit_metadata = _deposit_metadata(sample_dirs, ledgers, metadata)

    deposit_name = deposit_name or f"AutoEMX_deposit_{date.today().isoformat()}"
    deposit_dir = Path(output_dir).expanduser().resolve() / deposit_name
    zip_path = deposit_dir.with_suffix(".zip")
    for path in (deposit_dir, zip_path) if make_zip else (deposit_dir,):
        if path.exists():
            if not overwrite:
                raise FileExistsError(f"{path} exists: choose another deposit_name, or set overwrite=True")
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    deposit_dir.mkdir(parents=True)

    summaries = []
    for sample_dir, ledger in zip(sample_dirs, ledgers):
        target_dir = deposit_dir / sample_dir.name
        _copy_sample_folder(sample_dir, target_dir, include_analysis=include_analysis)
        # Saved in the current format, with the metadata of the deposit (the sample folder is left unchanged)
        copied = SampleLedger.from_json_file(target_dir / LEDGER_FILE)
        copied.metadata = deposit_metadata.model_copy(
            update={"description": ledger.metadata.description or deposit_metadata.description})
        copied.to_json_file(target_dir / LEDGER_FILE)
        summaries.append(_summarize_sample(copied, target_dir))

    title = title or _default_title(summaries)
    shutil.copyfile(PACKAGE_LEDGER_SCHEMA_PATH, deposit_dir / SCHEMA_FILE)
    (deposit_dir / README_FILE).write_text(
        _readme(title, deposit_metadata, summaries, include_analysis), encoding="utf-8")
    _write_json(deposit_dir / RO_CRATE_FILE, _ro_crate(title, deposit_metadata, summaries, deposit_dir))
    _write_json(deposit_dir / ZENODO_FILE, _zenodo_metadata(title, deposit_metadata, summaries))

    if make_zip:
        shutil.make_archive(str(deposit_dir), "zip", root_dir=deposit_dir.parent, base_dir=deposit_dir.name)
    logging.info(
        f"✅ Deposit of {len(summaries)} sample(s) written to {deposit_dir}"
        + (f" and {zip_path.name}" if make_zip else "")
        + ". After depositing, record its DOI with set_dataset_metadata(identifiers=[...])."
    )
    return deposit_dir


# --------------------------------------------------------------------------------------------------------------------
# Samples and metadata
# --------------------------------------------------------------------------------------------------------------------
def _resolve_sample_dirs(
    sample_paths: Optional[Sequence[str]],
    sample_IDs: Optional[Sequence[str]],
    project_path: Optional[str],
) -> List[Path]:
    if isinstance(sample_paths, (str, Path)) or isinstance(sample_IDs, str):
        raise TypeError("sample_paths and sample_IDs are lists, also for a single sample")
    if sample_paths:
        sample_dirs = [_resolve_sample_dir(str(path), None, None) for path in sample_paths]
    elif sample_IDs:
        sample_dirs = [_resolve_sample_dir(None, sample_id, project_path) for sample_id in sample_IDs]
    else:
        raise ValueError("Provide sample_paths, or sample_IDs and project_path")
    names = [sample_dir.name for sample_dir in sample_dirs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Sample folders with the same name cannot be in one deposit: {duplicates}")
    return sample_dirs


def _load_with_saved_uuid(ledger_path: Path) -> SampleLedger:
    """Load a ledger. One saved before ledgers had a dataset UUID is first saved with the UUID it gets when loaded,
    so that the sample folder and its deposited copy have the same UUID."""
    ledger = SampleLedger.from_json_file(ledger_path)
    if "dataset_uuid" not in json.loads(ledger_path.read_text(encoding="utf-8")):
        ledger.to_json_file(ledger_path)
        logging.info(f"Ledger {ledger_path} saved with its dataset UUID {ledger.dataset_uuid}")
    return ledger


def _deposit_metadata(
    sample_dirs: List[Path],
    ledgers: List[SampleLedger],
    metadata: Optional[Union[DatasetMetadata, Dict[str, Any]]],
) -> DatasetMetadata:
    """Metadata of the deposit: the fields given, and the others from the ledgers, which must agree on them."""
    given = {} if metadata is None else (
        metadata.model_dump(exclude_unset=True) if isinstance(metadata, DatasetMetadata) else dict(metadata))
    resolved: Dict[str, Any] = {}
    for name in ("creators", "license", "description", "identifiers"):
        if given.get(name) is not None:
            resolved[name] = given[name]
            continue
        values = {sample_dir.name: getattr(ledger.metadata, name) for sample_dir, ledger in zip(sample_dirs, ledgers)}
        distinct = {json.dumps(_plain(value), sort_keys=True) for value in values.values()}
        if len(distinct) == 1:
            resolved[name] = next(iter(values.values()))
        elif name == "description":  # each sample keeps its own description
            resolved[name] = None
        else:
            raise ValueError(
                f"The samples have different {name}: {_plain(values)}. Make them agree with set_dataset_metadata, "
                f"or give the {name} of the deposit with the metadata argument."
            )
    deposit_metadata = DatasetMetadata.model_validate(_plain(resolved))
    missing = [name for name in ("creators", "license") if not getattr(deposit_metadata, name)]
    if missing:
        raise ValueError(
            f"The deposit has no {' and no '.join(missing)}: set them in the ledgers with set_dataset_metadata, "
            "or give them with the metadata argument (e.g. metadata={'creators': [{'name': ..., 'orcid': ...}], "
            "'license': 'CC-BY-4.0'})."
        )
    return deposit_metadata


def _plain(value: Any) -> Any:
    """JSON-compatible copy of metadata values (models as dicts)."""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _is_analysis_folder(name: str) -> bool:
    """Analysis output folders: 'analysis_quant<i>_clust<j>' and legacy 'Analysis...' folders."""
    return name.lower().startswith(cnst.ANALYSIS_DIR.lower())


def _copy_sample_folder(sample_dir: Path, target_dir: Path, include_analysis: bool) -> None:
    def ignore(folder: str, names: List[str]) -> List[str]:
        ignored = [name for name in names if name.startswith(".") or name == "__pycache__"]
        if not include_analysis and Path(folder) == sample_dir:
            ignored += [name for name in names if (sample_dir / name).is_dir() and _is_analysis_folder(name)]
        return ignored

    shutil.copytree(sample_dir, target_dir, ignore=ignore)


def _summarize_sample(ledger: SampleLedger, sample_dir: Path) -> _SampleSummary:
    configs = ledger.configs
    summary = _SampleSummary(
        sample_id=ledger.sample_id,
        dataset_uuid=ledger.dataset_uuid,
        elements=list(getattr(configs.sample_cfg, "elements", None) or []),
        sample_type=getattr(configs.sample_cfg, "type", None),
        microscope_id=getattr(configs.microscope_cfg, "ID", None),
        n_spectra=len(ledger.spectra),
        n_quantifications=len(ledger.quantifications),
        description=ledger.metadata.description,
    )
    headers = [_msa_header(sample_dir / spectrum.spectrum_relpath)
               for spectrum in ledger.spectra if spectrum.spectrum_relpath]
    beam_energy = getattr(configs.measurement_cfg, "beam_energy_keV", None)
    if beam_energy is not None:
        summary.beam_energies_keV.append(f"{float(beam_energy):g}")
    for key, values in (("EDSDET", summary.detectors),
                        ("#INSTRUMENT", summary.instruments), ("OWNER", summary.owners)):
        values.extend(sorted({header[key] for header in headers if header.get(key)}))
    summary.dates = sorted({d for d in (_msa_date(header.get("DATE")) for header in headers) if d is not None})
    return summary


def _msa_header(path: Path) -> Dict[str, str]:
    """Header keywords of an EMSA file, without '#' and unit suffix (e.g. 'BEAMKV', '#INSTRUMENT')."""
    header: Dict[str, str] = {}
    if not path.exists():
        return header
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].partition(":")
            if not sep:
                continue
            key = key.split("-", maxsplit=1)[0].strip().upper()
            if key == "SPECTRUM":
                break
            header[key] = value.strip()
    return header


def _msa_date(value: Optional[str]) -> Optional[date]:
    """Date of an EMSA #DATE keyword (DD-MMM-YYYY), or None."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip().title(), "%d-%b-%Y").date()
    except ValueError:
        return None


def _default_title(summaries: List[_SampleSummary]) -> str:
    sample_ids = [summary.sample_id for summary in summaries]
    listed = ", ".join(sample_ids[:5]) + (f" and {len(sample_ids) - 5} more" if len(sample_ids) > 5 else "")
    return f"SEM-EDS measurements of {listed} (AutoEMX)"


def _date_range(summaries: List[_SampleSummary]) -> Optional[str]:
    dates = sorted(d for summary in summaries for d in summary.dates)
    if not dates:
        return None
    return dates[0].isoformat() if dates[0] == dates[-1] else f"{dates[0].isoformat()} to {dates[-1].isoformat()}"


def _orcid_url(creator: Creator) -> Optional[str]:
    return f"https://orcid.org/{creator.orcid}" if creator.orcid else None


def _license_url(license_id: str) -> str:
    return f"https://spdx.org/licenses/{license_id}.html"


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------------
# README
# --------------------------------------------------------------------------------------------------------------------
def _joined(values: List[str]) -> str:
    return ", ".join(values) if values else "not recorded"


def _readme(title: str, metadata: DatasetMetadata, summaries: List[_SampleSummary], include_analysis: bool) -> str:
    creators = "; ".join(
        creator.name + (f" (ORCID {creator.orcid})" if creator.orcid else "")
        + (f", {creator.affiliation}" if creator.affiliation else "")
        for creator in metadata.creators
    )
    lines = [
        f"# {title}",
        "",
        f"**Creators:** {creators}",
        f"**License:** {metadata.license} ({_license_url(metadata.license)})",
    ]
    if metadata.identifiers:
        lines.append(f"**Identifiers:** {', '.join(metadata.identifiers)}")
    lines.append(f"**Measurement dates:** {_date_range(summaries) or 'not recorded in the spectrum files'}")
    if metadata.description:
        lines += ["", metadata.description]
    lines += [
        "",
        f"Scanning electron microscopy energy-dispersive X-ray spectroscopy (SEM-EDS) data of {len(summaries)} "
        f"sample(s), acquired and/or analysed with AutoEMX ({AUTOEMX_REPOSITORY_URL}). "
        f"Packaged with AutoEMX {AUTOEMX_VERSION} on {date.today().isoformat()}.",
        "",
        "## Samples",
        "",
        "| Sample | Elements | Type | Spectra | Quantification runs | Beam energy (keV) | Microscope | "
        "Detector | Dataset UUID |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for summary in summaries:
        details = ", ".join([*summary.owners, *(f"serial {serial}" for serial in summary.instruments)])
        microscope = " ".join(v for v in [summary.microscope_id, f"({details})" if details else None] if v)
        lines.append(
            f"| {summary.sample_id} | {_joined(summary.elements)} | {summary.sample_type or ''} | {summary.n_spectra} "
            f"| {summary.n_quantifications} | {_joined(summary.beam_energies_keV)} | {microscope or 'not recorded'} "
            f"| {_joined(summary.detectors)} | {summary.dataset_uuid} |"
        )
    described = [summary for summary in summaries if summary.description and summary.description != metadata.description]
    if described:
        lines += ["", *[f"- **{summary.sample_id}:** {summary.description}" for summary in described]]
    lines += [
        "",
        "## Contents",
        "",
        "Each sample has its own folder:",
        "",
        f"- `{LEDGER_FILE}`: everything known about the sample: measurement settings, the list of spectra with their "
        "stage coordinates, the quantification runs (settings, reference values and results of each spectrum), "
        "clustering analyses and, where measured, particle size statistics. It follows the JSON schema "
        f"`{SCHEMA_FILE}` (also at {LEDGER_SCHEMA_URL}), which describes every field and its unit.",
        f"- `{cnst.SPECTRA_DIR}/`: the X-ray spectra, as EMSA/MAS text files (`.msa`), referenced from the ledger "
        "by `spectrum_relpath`. Their headers give the energy calibration and acquisition settings.",
        "- Images of the sample and of the analysed regions, where acquired.",
    ]
    if include_analysis:
        lines.append("- `analysis_quant<i>_clust<j>/`: outputs of the compositional analyses (compositions, clusters, "
                     "plots, settings summary), which can be regenerated from the ledger.")
    lines += [
        "",
        "## Reading the data",
        "",
        "The ledgers are plain JSON and the spectra plain text, readable without AutoEMX. With AutoEMX "
        f"({AUTOEMX_REPOSITORY_URL}), a sample is loaded with:",
        "",
        "```python",
        "from autoemx.config.ledger_io import load_sample_ledger",
        f"ledger = load_sample_ledger('<sample folder>/{LEDGER_FILE}')",
        "```",
        "",
        "and analysed again with `autoemx.runners.analyze_sample.analyze_sample(sample_path='<sample folder>')`.",
        "",
        "## Citation",
        "",
        f"If you use these data, please cite this dataset and AutoEMX: {AUTOEMX_CITATION}",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# RO-Crate and Zenodo metadata
# --------------------------------------------------------------------------------------------------------------------
def _person_id(creator: Creator) -> str:
    return _orcid_url(creator) or f"#{creator.name.replace(' ', '_')}"


def _ro_crate(title: str, metadata: DatasetMetadata, summaries: List[_SampleSummary], deposit_dir: Path) -> Dict[str, Any]:
    """RO-Crate 1.1 metadata of the deposit."""
    software_id = AUTOEMX_REPOSITORY_URL
    graph: List[Dict[str, Any]] = [
        {
            "@id": RO_CRATE_FILE,
            "@type": "CreativeWork",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
    ]
    sample_parts = []
    for summary in summaries:
        sample_id = f"{summary.sample_id}/"
        ledger_id = f"{summary.sample_id}/{LEDGER_FILE}"
        sample_parts.append({"@id": sample_id})
        sample_entity: Dict[str, Any] = {
            "@id": sample_id,
            "@type": "Dataset",
            "name": summary.sample_id,
            "identifier": f"urn:uuid:{summary.dataset_uuid}",
            "hasPart": [{"@id": ledger_id}],
            "keywords": summary.elements,
        }
        if summary.description:
            sample_entity["description"] = summary.description
        if summary.dates:
            sample_entity["temporalCoverage"] = (
                f"{summary.dates[0].isoformat()}/{summary.dates[-1].isoformat()}"
                if summary.dates[0] != summary.dates[-1] else summary.dates[0].isoformat()
            )
        graph.append(sample_entity)
        graph.append({
            "@id": ledger_id,
            "@type": "File",
            "name": f"Ledger of {summary.sample_id}",
            "encodingFormat": "application/json",
            "conformsTo": {"@id": SCHEMA_FILE},
            "contentSize": (deposit_dir / ledger_id).stat().st_size,
        })
    root: Dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "name": title,
        "description": metadata.description or title,
        "datePublished": date.today().isoformat(),
        "license": {"@id": _license_url(metadata.license)},
        "author": [{"@id": _person_id(creator)} for creator in metadata.creators],
        "keywords": KEYWORDS,
        "hasPart": [{"@id": README_FILE}, {"@id": SCHEMA_FILE}, *sample_parts],
        "mentions": [{"@id": software_id}],
    }
    if metadata.identifiers:
        root["identifier"] = metadata.identifiers
    date_range = _date_range(summaries)
    if date_range:
        root["temporalCoverage"] = date_range.replace(" to ", "/")
    graph.insert(1, root)
    graph += [
        {"@id": README_FILE, "@type": "File", "name": "Description of the dataset", "encodingFormat": "text/markdown"},
        {"@id": SCHEMA_FILE, "@type": ["File", "Profile"], "name": "JSON schema of the AutoEMX ledgers",
         "encodingFormat": "application/schema+json", "sameAs": LEDGER_SCHEMA_URL},
        {"@id": _license_url(metadata.license), "@type": "CreativeWork", "identifier": metadata.license,
         "name": metadata.license},
        {"@id": software_id, "@type": "SoftwareApplication", "name": "AutoEMX", "version": AUTOEMX_VERSION,
         "url": AUTOEMX_REPOSITORY_URL, "citation": {"@id": AUTOEMX_CITATION}},
        {"@id": AUTOEMX_CITATION, "@type": "ScholarlyArticle", "name": "AutoEMX publication"},
    ]
    for creator in metadata.creators:
        person: Dict[str, Any] = {"@id": _person_id(creator), "@type": "Person", "name": creator.name}
        if creator.affiliation:
            person["affiliation"] = creator.affiliation
        graph.append(person)
    return {"@context": "https://w3id.org/ro/crate/1.1/context", "@graph": graph}


def _zenodo_metadata(title: str, metadata: DatasetMetadata, summaries: List[_SampleSummary]) -> Dict[str, Any]:
    """Deposit metadata in the format of the Zenodo REST API."""
    creators = []
    for creator in metadata.creators:
        entry = {"name": creator.name}
        if creator.orcid:
            entry["orcid"] = creator.orcid
        if creator.affiliation:
            entry["affiliation"] = creator.affiliation
        creators.append(entry)
    description = metadata.description or (
        f"SEM-EDS data of {len(summaries)} sample(s) ({', '.join(s.sample_id for s in summaries)}), acquired and/or "
        "analysed with AutoEMX. Each sample folder holds its ledger (JSON, schema included) and its X-ray spectra "
        "(EMSA/MAS). See README.md."
    )
    zenodo: Dict[str, Any] = {
        "upload_type": "dataset",
        "title": title,
        "creators": creators,
        "description": description,
        "license": metadata.license.lower(),
        "keywords": KEYWORDS + sorted({el for s in summaries for el in s.elements}),
        "related_identifiers": [
            {"identifier": AUTOEMX_CITATION, "relation": "isCompiledBy", "resource_type": "publication-article"},
            {"identifier": AUTOEMX_REPOSITORY_URL, "relation": "isCompiledBy", "resource_type": "software"},
        ],
        "notes": f"Packaged with AutoEMX {AUTOEMX_VERSION}. Sample dataset UUIDs: "
                 + ", ".join(f"{s.sample_id}: {s.dataset_uuid}" for s in summaries),
    }
    return {"metadata": zenodo}
