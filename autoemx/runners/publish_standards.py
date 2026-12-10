#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runner: Publish Experimental Standards to the Package

AutoEMX reads and updates the experimental standards of an instrument in its local calibration folder,
~/.autoemx/calibrations/<microscope_ID>/. The standards file in the package (autoemx/calibrations/<microscope_ID>/)
only holds the initial values copied to new local folders, and AutoEMX never changes it.

This runner copies the local standards file of a beam energy into the package, and regenerates its details report
next to it, so the new values can be committed and distributed as the initial values of the microscope.
It also adds the published values to the history of the file ('<name>_published.json'), with which users merge the
new standards into their local files (see autoemx.calibrations.standards_sync).
It only runs in a git checkout of AutoEMX, where the package files can be committed.

Created on Mon Oct 12 2026
@author: Andrea
"""

import filecmp
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import autoemx._paths as paths


def _git_checkout_root(path: Path) -> Optional[Path]:
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _describe_changes(package_path: Path, local_path: Path) -> str:
    """Entries and reference means of the package standards file that publishing the local one would change."""
    from autoemx.calibrations.standards_sync import _entries_by_key, load_standards_file

    old_file = load_standards_file(package_path) if package_path.is_file() else None
    new_file = load_standards_file(local_path)
    old = _entries_by_key(old_file)
    new = _entries_by_key(new_file)
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    updated = sorted(key for key in old.keys() & new.keys() if old[key] != new[key])

    lines = []
    for label, keys in (("Added", added), ("Removed", removed)):
        if keys:
            lines.append(f"{label} ({len(keys)}):")
            lines.extend(f"  {mode} / {el_line} / {std_id}" for mode, el_line, std_id in keys)
    if updated:
        lines.append(f"Updated ({len(updated)}):")
        for key in updated:
            lines.append(f"  {key[0]} / {key[1]} / {key[2]}")
            if len(old[key]) == 1 and len(new[key]) == 1:
                old_entry, new_entry = old[key][0], new[key][0]
                for name in sorted(old_entry.keys() | new_entry.keys()):
                    if old_entry.get(name) != new_entry.get(name):
                        lines.append(f"      {name}: {old_entry.get(name)} -> {new_entry.get(name)}")
            else:  # standard measured more than once on this line
                lines.append(f"      {len(old[key])} -> {len(new[key])} measurements")

    # Reference mean of each line (mean corrected P/B of the entries used for the mean), used for quantification
    old_means = _reference_means(old_file)
    new_means = _reference_means(new_file)
    changed_means = sorted(key for key in old_means.keys() | new_means.keys()
                           if old_means.get(key) != new_means.get(key))
    if changed_means:
        lines.append(f"Reference means changed ({len(changed_means)}):")
        for key in changed_means:
            old_mean, new_mean = old_means.get(key), new_means.get(key)
            lines.append(f"  {key[0]} / {key[1]}")
            if old_mean is None or new_mean is None:
                lines.append(f"      {_format_mean(old_mean)} -> {_format_mean(new_mean)}")
                continue
            changed = [name for name in sorted(old_mean.keys() | new_mean.keys())
                       if old_mean.get(name) != new_mean.get(name)]
            if all("datetime" in name.lower() for name in changed):
                lines[-1] += "  (values unchanged, only recomputed: datetime "
                lines[-1] += f"{old_mean.get(changed[0])} -> {new_mean.get(changed[0])})"
                continue
            lines.extend(f"      {name}: {old_mean.get(name)} -> {new_mean.get(name)}" for name in changed)
    elif lines:
        lines.append("Reference means: unchanged.")

    if not lines:
        lines.append("No standard entries or reference means change (the files differ only elsewhere, e.g. formatting).")
    return "\n".join(lines)


def _reference_means(standards) -> dict:
    """Payload of the reference mean of each line: (mode, el_line) -> dict, or None where the line has none."""
    means = {}
    if standards is None:
        return means
    for mode, std_lines in standards.standards_by_mode.items():
        for el_line, line in std_lines.items():
            mean = line.reference_mean
            means[(mode, el_line)] = None if mean is None else mean.model_dump(by_alias=True, mode="json")
    return means


def _format_mean(mean: Optional[dict]) -> str:
    if mean is None:
        return "none"
    pb = next((v for k, v in mean.items() if "corrected" in k.lower()), None)
    return f"mean corrected P/B {pb}" if pb is not None else str(mean)


def publish_standards(
    microscope_ID: str, beam_energy: float, meas_type: str = "EDS", dry_run: bool = False,
) -> Optional[Path]:
    """
    Copy the local standards file of a beam energy into the package, and regenerate its details report there.

    Parameters
    ----------
    microscope_ID : str
        Microscope whose standards are published (folder of autoemx/calibrations).
    beam_energy : float
        Beam energy (keV) of the standards file, e.g. 15 for EDS_Stds_15keV.json.
    meas_type : str, optional
        Measurement type of the standards file. Default is "EDS".
    dry_run : bool, optional
        If True, only prints the standard entries that publishing would add, update or remove in the package file,
        and the reference means (mean P/B of each line) that would change, and changes no file. Default is False.

    Returns
    -------
    Path or None
        Path of the standards file in the package, or None if it was already identical to the local one or if
        dry_run is True.

    Raises
    ------
    RuntimeError
        If AutoEMX is not a git checkout (an installed package), where published files could not be committed.
    FileNotFoundError
        If the microscope has no folder in the package, or no local standards file for this beam energy.
    """
    package_dir = paths.package_calibration_dir(microscope_ID)
    if _git_checkout_root(paths.PACKAGE_CALIBRATIONS_DIR) is None:
        raise RuntimeError(
            f"AutoEMX at '{paths.PACKAGE_CALIBRATIONS_DIR.parent}' is not a git checkout: standards can only be "
            "published from a git checkout of AutoEMX, where they can be committed."
        )
    if not package_dir.is_dir():
        raise FileNotFoundError(f"No folder for microscope '{microscope_ID}' in the package: '{package_dir}'.")
    filename = paths.standards_filename(meas_type, beam_energy)
    local_path = paths.AUTOEMX_HOME / "calibrations" / microscope_ID / filename
    if not local_path.is_file():
        raise FileNotFoundError(f"No local standards file to publish: '{local_path}'.")

    package_path = package_dir / filename
    if package_path.is_file() and filecmp.cmp(local_path, package_path, shallow=False):
        print(f"The standards file in the package is already identical to the local one: {package_path}")
        return None
    if dry_run:
        print(f"Dry run: publishing '{local_path}'\n         to '{package_path}' would change:\n"
              f"{_describe_changes(package_path, local_path)}\nNo file was changed.")
        return None
    shutil.copy2(local_path, package_path)
    print(f"Published '{local_path}'\n       to '{package_path}'.")

    from autoemx.calibrations.standards_sync import (
        add_to_published_history, load_standards_file, published_history_path, save_package_base,
    )
    history_path = published_history_path(package_path)
    if not history_path.is_file():
        rebuild_published_history(microscope_ID, beam_energy, meas_type)  # values published before this file
    add_to_published_history(history_path, [load_standards_file(package_path)])
    save_package_base(local_path, package_path)  # the local file holds what was just published

    from autoemx.runners.extract_experimental_standards_details import extract_experimental_standards_details
    extract_experimental_standards_details(
        microscope_ID=microscope_ID,
        voltage=beam_energy,
        standards_json_path=str(package_path),
        print_report=False,
    )
    print(f"Regenerated the standards details report in '{package_dir}', and updated '{history_path.name}'.\n"
          "Commit the three files to distribute them.")
    return package_path


def rebuild_published_history(microscope_ID: str, beam_energy: float, meas_type: str = "EDS") -> Path:
    """
    Add every committed version of a package standards file to its history of published values.

    Reads the versions from the git history of the file. Versions that cannot be read are skipped.

    Parameters
    ----------
    microscope_ID : str
        Microscope of the standards file (folder of autoemx/calibrations).
    beam_energy : float
        Beam energy (keV) of the standards file.
    meas_type : str, optional
        Measurement type of the standards file. Default is "EDS".

    Returns
    -------
    Path
        Path of the history file ('<name>_published.json').
    """
    import json

    from autoemx.calibrations.standards_sync import add_to_published_history, published_history_path
    from autoemx.config.schema_models import EDSStandardsFile

    package_path = paths.package_calibration_dir(microscope_ID) / paths.standards_filename(meas_type, beam_energy)
    repo_root = _git_checkout_root(package_path.parent)
    if repo_root is None:
        raise RuntimeError(f"'{package_path}' is not in a git checkout: its history cannot be read.")
    rel_path = package_path.relative_to(repo_root).as_posix()
    try:
        revisions = subprocess.run(
            ["git", "log", "--format=%H", "--follow", "--", rel_path],
            cwd=repo_root, capture_output=True, text=True, check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError) as e:
        logging.warning(f"Could not read the git history of '{rel_path}' (only its current version is added): {e}")
        revisions = []

    versions: List[EDSStandardsFile] = []
    for revision in revisions:
        try:
            content = subprocess.run(["git", "show", f"{revision}:{rel_path}"], cwd=repo_root,
                                     capture_output=True, text=True, check=True).stdout
            versions.append(EDSStandardsFile.from_payload(json.loads(content), meas_type=meas_type,
                                                          beam_energy_keV=int(beam_energy)))
        except Exception as e:  # e.g. renamed path or an old format
            logging.info(f"Skipped version {revision[:7]} of '{rel_path}': {e}")
    if package_path.is_file():
        versions.append(EDSStandardsFile.from_payload(json.loads(package_path.read_text(encoding="utf-8")),
                                                      meas_type=meas_type, beam_energy_keV=int(beam_energy)))
    history_path = published_history_path(package_path)
    n_added = add_to_published_history(history_path, versions)
    print(f"Added {n_added} published values from {len(versions)} versions of '{rel_path}' to '{history_path.name}'.")
    return history_path
