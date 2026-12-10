#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge of the experimental standards published in the package into the local standards files.

AutoEMX reads and updates the standards of a microscope in its local calibration folder
(~/.autoemx/calibrations/<microscope_ID>/). Standards published later in the package (see
autoemx.runners.publish_standards) are merged into the local file with a three-way merge, as in git: a copy of the
package file of the last merge (the base, in the '.package_base' folder) shows whether each entry was changed by
the package, locally, or by both.

An entry is one standard on one line in one measurement mode, e.g. point / Ho_La1 / Ho2O3_powder.

    package vs base    local vs base      result
    new or changed     unchanged          package entry
    unchanged          new or changed     local entry
    changed            changed            conflict: local entry kept, and reported
    removed            unchanged          removed
    removed            changed            conflict: local entry kept, and reported
    changed            removed            conflict: stays removed, and reported

A local entry is also unchanged when it holds a value the package once published: next to each package standards
file, '<name>_published.json' keeps a fingerprint of every entry value ever published (built from the git history
of the file, and extended by publish_standards). This matters for local files made before this merge existed, which
have no base: the base is then taken as empty, and an outdated published value is updated like an unchanged one,
while a measurement of the user's own is kept as a conflict.
The reference means of the lines whose entries changed are recomputed.

Created on Sat Dec 05 2026
@author: Andrea
"""

from __future__ import annotations

import filecmp
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from autoemx.config.schema_models import EDSStandardsFile, StandardEntry, StandardLine  # type: ignore

PACKAGE_BASE_DIRNAME = ".package_base"
PUBLISHED_HISTORY_SUFFIX = "_published"

# (mode, el_line, standard_id)
EntryKey = Tuple[str, str, str]


@dataclass
class StandardsMergeReport:
    """Outcome of the merge of a package standards file into a local one."""

    added: List[EntryKey] = field(default_factory=list)
    updated: List[EntryKey] = field(default_factory=list)
    removed: List[EntryKey] = field(default_factory=list)
    conflicts: List[EntryKey] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """Whether the merge changes the local file."""
        return bool(self.added or self.updated or self.removed)

    def summary(self) -> str:
        """One-line summary, e.g. 'added 4 entries (Ho2O3_powder), updated 2 entries, 1 conflict kept local'."""
        parts = []
        for label, keys in (("added", self.added), ("updated", self.updated), ("removed", self.removed)):
            if keys:
                stds = sorted({key[2] for key in keys})
                parts.append(f"{label} {len(keys)} entr{'y' if len(keys) == 1 else 'ies'} ({', '.join(stds)})")
        if self.conflicts:
            parts.append(f"{len(self.conflicts)} conflict{'s' if len(self.conflicts) > 1 else ''} kept local")
        return ", ".join(parts) or "no changes"

    def details(self) -> str:
        """Every entry of the merge, one per line, grouped by outcome."""
        lines = []
        for label, keys in (("Added from the package", self.added), ("Updated from the package", self.updated),
                            ("Removed (removed from the package)", self.removed),
                            ("Conflicts (changed in both: local entry kept)", self.conflicts)):
            if keys:
                lines.append(f"{label}:")
                lines.extend(f"  {mode} / {el_line} / {std_id}" for mode, el_line, std_id in sorted(keys))
        return "\n".join(lines) or "No changes."


def _entries_by_key(standards: Optional[EDSStandardsFile]) -> Dict[EntryKey, Any]:
    """Comparable payload of each entry: (mode, el_line, standard_id) -> list of entry payloads."""
    entries: Dict[EntryKey, Any] = {}
    if standards is None:
        return entries
    for mode, lines in standards.standards_by_mode.items():
        for el_line, line in lines.items():
            for entry in line.entries:
                key = (mode, el_line, entry.standard_id)
                payload = entry.model_dump(by_alias=True, mode="json")  # values already rounded by the schema
                entries.setdefault(key, []).append(payload)
    # A list per key: a standard measured more than once on a line is merged as one unit
    return {key: sorted(payloads, key=lambda p: json.dumps(p, sort_keys=True)) for key, payloads in entries.items()}


def _fingerprint(value: Any) -> str:
    """Fingerprint of the payload of an entry key (see _entries_by_key)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _history_key(key: EntryKey) -> str:
    return "|".join(key)


def published_fingerprints(standards: EDSStandardsFile) -> Dict[str, Set[str]]:
    """Fingerprints of the entries of a standards file, by 'mode|el_line|standard_id'."""
    return {_history_key(key): {_fingerprint(value)} for key, value in _entries_by_key(standards).items()}


def published_history_path(package_path: Path) -> Path:
    """History of the published entry values of a package standards file ('<name>_published.json')."""
    package_path = Path(package_path)
    return package_path.with_name(f"{package_path.stem}{PUBLISHED_HISTORY_SUFFIX}.json")


def load_published_history(path: Path) -> Dict[str, Set[str]]:
    """Published fingerprints by 'mode|el_line|standard_id' (empty if the file does not exist)."""
    path = Path(path)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {key: set(values) for key, values in payload.get("entries", {}).items()}


def add_to_published_history(path: Path, versions: Iterable[EDSStandardsFile]) -> int:
    """Add the entry values of these standards files to the history file. Returns the number of values added."""
    history = load_published_history(path)
    n_before = sum(len(values) for values in history.values())
    for standards in versions:
        for key, values in published_fingerprints(standards).items():
            history.setdefault(key, set()).update(values)
    n_added = sum(len(values) for values in history.values()) - n_before
    payload = {
        "description": "Fingerprints of every entry value published in the standards file of the same name, used "
                       "to merge it into local standards files (autoemx.calibrations.standards_sync).",
        "schema_version": 1,
        "entries": {key: sorted(values) for key, values in sorted(history.items())},
    }
    Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return n_added


def merge_standards(
    base: Optional[EDSStandardsFile],
    local: EDSStandardsFile,
    package: EDSStandardsFile,
    published: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[EDSStandardsFile, StandardsMergeReport]:
    """
    Three-way merge of the package standards into the local ones (see the module docstring for the rules).

    Parameters
    ----------
    base : EDSStandardsFile or None
        Package standards of the last merge, or None if there is none (taken as empty).
    local : EDSStandardsFile
        Local standards. Not modified.
    package : EDSStandardsFile
        Standards of the package.
    published : dict, optional
        Fingerprints of the entry values ever published (see load_published_history): a local entry holding one
        of them counts as unchanged. Default is None (none).

    Returns
    -------
    merged : EDSStandardsFile
        Merged standards (a copy of local if nothing changes).
    report : StandardsMergeReport
        Entries added, updated, removed, and conflicts.
    """
    base_entries = _entries_by_key(base)
    local_entries = _entries_by_key(local)
    package_entries = _entries_by_key(package)
    report = StandardsMergeReport()

    # Result for each key changed by the package: list of entry payloads, or None to remove
    results: Dict[EntryKey, Optional[List[Dict[str, Any]]]] = {}
    for key in sorted(set(base_entries) | set(local_entries) | set(package_entries)):
        base_value = base_entries.get(key)
        local_value = local_entries.get(key)
        package_value = package_entries.get(key)
        if package_value == base_value or package_value == local_value:
            continue  # package did not change it, or local already has the package value
        local_is_published = local_value is not None and published is not None \
            and _fingerprint(local_value) in published.get(_history_key(key), ())
        if local_value != base_value and not local_is_published:
            report.conflicts.append(key)  # changed (or removed) locally too: local kept
            continue
        results[key] = package_value
        if package_value is None:
            report.removed.append(key)
        elif local_value is None:
            report.added.append(key)
        else:
            report.updated.append(key)

    merged = local.model_copy(deep=True)
    if not results:
        return merged, report

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    changed_lines = set()
    lines_with_changed_mean_entries = set()
    for (mode, el_line, std_id), payloads in results.items():
        lines = merged.standards_by_mode.setdefault(mode, {})
        line = lines.setdefault(el_line, StandardLine())
        replaced = [entry for entry in line.entries if entry.standard_id == std_id]
        line.entries = [entry for entry in line.entries if entry.standard_id != std_id]
        added = [StandardEntry.model_validate(payload) for payload in payloads] if payloads is not None else []
        line.entries.extend(added)
        changed_lines.add((mode, el_line))
        if any(entry.use_for_mean_calc for entry in replaced + added):
            lines_with_changed_mean_entries.add((mode, el_line))

    for mode, el_line in changed_lines:
        line = merged.standards_by_mode[mode][el_line]
        if not line.entries:
            del merged.standards_by_mode[mode][el_line]
            continue
        # The reference mean only changes if an entry that counts toward it was added, changed or removed
        if (mode, el_line) in lines_with_changed_mean_entries:
            line.reference_mean = line.compute_reference_mean(now)
    return merged, report


def load_standards_file(path: Path) -> EDSStandardsFile:
    """Load a standards file, with its measurement type and beam energy, else those of its name (EDS_Stds_15keV)."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    match = re.match(r"^(?P<type>.+?)_.*?_(?P<kv>\d+(?:\.\d+)?)keV$", path.stem)
    meas_type = payload.get("measurement_type") or (match.group("type") if match else None)
    beam_energy = payload.get("beam_energy_keV") or (float(match.group("kv")) if match else None)
    if meas_type is None or beam_energy is None:
        raise ValueError(f"Could not tell the measurement type and beam energy of the standards file '{path}'.")
    return EDSStandardsFile.from_payload(payload, meas_type=str(meas_type), beam_energy_keV=int(beam_energy))


def package_base_path(local_path: Path) -> Path:
    """Copy of the package standards file of the last merge, for a local standards file."""
    return local_path.parent / PACKAGE_BASE_DIRNAME / local_path.name


def save_package_base(local_path: Path, package_path: Path) -> None:
    """Record the package file as the base of the next merge of this local file."""
    base_path = package_base_path(local_path)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package_path, base_path)


def sync_standards_file(
    local_path: Path,
    package_path: Path,
    dry_run: bool = False,
) -> Optional[StandardsMergeReport]:
    """
    Merge the package standards file into the local one, if the package file changed since the last merge.

    Before the local file is changed, it is backed up as '<name>_before_merge_<date>'. A report of the merge is
    written next to it ('<name>_merge_report_<date>.txt'), and the package file is recorded as the new base.

    Parameters
    ----------
    local_path : Path
        Local standards file. Nothing is done if it does not exist.
    package_path : Path
        Standards file of the package. Nothing is done if it does not exist.
    dry_run : bool, optional
        If True, only returns what the merge would do, changing no file. Default is False.

    Returns
    -------
    StandardsMergeReport or None
        None if nothing had to be merged (no file, or package file unchanged since the last merge).
    """
    local_path, package_path = Path(local_path), Path(package_path)
    if not local_path.is_file() or not package_path.is_file():
        return None
    base_path = package_base_path(local_path)
    has_base = base_path.is_file()
    if has_base and filecmp.cmp(base_path, package_path, shallow=False):
        return None  # nothing published since the last merge

    local = load_standards_file(local_path)
    package = load_standards_file(package_path)
    base = load_standards_file(base_path) if has_base else None
    published = load_published_history(published_history_path(package_path))
    merged, report = merge_standards(base, local, package, published=published)
    if dry_run:
        return report

    if report.changed:
        stamp = datetime.now().strftime("%Y%m%d_%Hh%Mm%Ss")
        shutil.copy2(local_path, local_path.with_name(f"{local_path.name}_before_merge_{stamp}"))
        merged.to_json_file(local_path, indent=2)
    if report.changed or report.conflicts:
        stamp = datetime.now().strftime("%Y%m%d_%Hh%Mm%Ss")
        report_path = local_path.with_name(f"{local_path.stem}_merge_report_{stamp}.txt")
        report_path.write_text(
            f"Merge of the package standards '{package_path}'\ninto '{local_path}' "
            f"({'with' if has_base else 'without'} the base of a previous merge)\n"
            f"Summary: {report.summary()}\n\n{report.details()}\n",
            encoding="utf-8",
        )
    save_package_base(local_path, package_path)
    return report
