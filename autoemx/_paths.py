#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Folders where AutoEMX keeps its local files.

AutoEMX writes only to ``~/.autoemx`` (AUTOEMX_HOME), never into the installed package.

The package folder of each microscope model, ``autoemx/calibrations/<microscope_ID>/``, holds its detector model
(detector_model.json) and detector efficiency, read from there, and the initial values of the calibrations of each
instrument.

The calibrations of each instrument (detector channel parameters, SDD calibration sessions, experimental standards
files) are read from and written to ``~/.autoemx/calibrations/<microscope_ID>/``. The first time the local folder is
needed, it is created and filled with a copy of the initial values of the package. After that, a package file is only
copied when the local folder does not have it (e.g. the standards file of a new beam energy). Detector channel
parameters are never copied again, since the most recent file is used: a newer one from the package would replace the
calibration of the local instrument.
Standards published later in the package are merged into the local standards files the first time they are read
(see autoemx.calibrations.standards_sync), keeping the local values of the entries changed locally.

Quantities computed from the calibrations (convolution matrices of the detector response) are cached in
``~/.autoemx/cache/<microscope_ID>/``.

The default values of AutoEMX (autoemx/config/defaults.py) can be changed in ``~/.autoemx/defaults.py``, created the
first time AutoEMX is imported as a copy of the package file. As for the standards files, the values not changed
locally follow the package: they are updated when a new version of AutoEMX changes them (see load_local_defaults).

The environment variable AUTOEMX_HOME replaces ``~/.autoemx`` (e.g. to keep the local files of the tests apart).
"""

import ast
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import autoemx.utils.constants as cnst

from autoemx._logging import get_logger
logger = get_logger(__name__)

AUTOEMX_HOME = Path(os.environ.get("AUTOEMX_HOME") or Path.home() / ".autoemx").expanduser()

LOCAL_DEFAULTS_FILENAME = "defaults.py"
# Every value published by the package for each default, to tell the local values changed by the user
LOCAL_DEFAULTS_PUBLISHED_FILENAME = "defaults_published.json"

PACKAGE_CALIBRATIONS_DIR = Path(__file__).resolve().parent / cnst.CALIBS_DIR


def package_calibration_dir(microscope_ID: str) -> Path:
    """Calibration folder of the microscope in the package (read only)."""
    return PACKAGE_CALIBRATIONS_DIR / microscope_ID


def standards_filename(meas_type: str, beam_energy: float) -> str:
    """Name of the experimental standards file, e.g. EDS_Stds_15keV.json."""
    return f"{meas_type}_{cnst.STD_FILENAME}_{int(beam_energy):d}keV.json"


def _initial_calibration_files(package_dir: Path) -> List[Path]:
    """Package files copied into a new local calibration folder (paths relative to package_dir)."""
    files = [path for path in package_dir.glob(f"*_{cnst.STD_FILENAME}_*keV.json") if path.is_file()]
    detector_params_dir = package_dir / cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_DIR
    if detector_params_dir.is_dir():
        files.extend(
            path for path in detector_params_dir.rglob("*")
            if path.is_file() and path.name != ".DS_Store"
        )
    return sorted(path.relative_to(package_dir) for path in files)


def _describe_copied_files(files: List[Path]) -> str:
    """One line per standards file, and per kind of detector calibration file."""
    sessions_dir = Path(cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_DIR, cnst.SDD_CALIBS_MEAS_DIR)
    standards = [path.name for path in files if len(path.parts) == 1]
    params = [path.name for path in files if path.parent == Path(cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_DIR)]
    sessions = sorted({path.relative_to(sessions_dir).parts[0] for path in files if sessions_dir in path.parents})
    lines = [f"  - Standards file: {name}" for name in standards]
    if params:
        lines.append(f"  - Detector channel parameters: {len(params)} files (latest: {params[-1]})")
    if sessions:
        lines.append(f"  - SDD calibration sessions: {', '.join(sessions)}")
    return "\n".join(lines) or "  (no calibration files in the package)"


def user_calibration_dir(microscope_ID: str) -> Path:
    """
    Local calibration folder of the microscope, ``~/.autoemx/calibrations/<microscope_ID>/``.

    Created on first use and filled with a copy of the calibration files shipped in the package: the experimental
    standards files and the detector channel parameters (with any SDD calibration sessions). The copy is made in a
    temporary folder, renamed when complete, so an interrupted copy is never taken for a complete one.
    """
    user_dir = AUTOEMX_HOME / cnst.CALIBS_DIR / microscope_ID
    if user_dir.is_dir():
        return user_dir

    package_dir = package_calibration_dir(microscope_ID)
    files = _initial_calibration_files(package_dir) if package_dir.is_dir() else []
    tmp_dir = user_dir.with_name(f".{microscope_ID}_incomplete")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_DIR).mkdir(parents=True)
    for rel_path in files:
        (tmp_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(package_dir / rel_path, tmp_dir / rel_path)
    tmp_dir.rename(user_dir)

    logger.info(
        f"ℹ️ Created the local calibration folder of {microscope_ID} at '{user_dir}', "
        f"with a copy of the calibration files of the package:\n{_describe_copied_files(files)}\n"
        "AutoEMX reads and updates the calibrations of this microscope in this folder from now on."
    )
    return user_dir


def user_calibration_file(microscope_ID: str, filename: str) -> Path:
    """
    Path of a calibration file in the local calibration folder.

    If the local folder does not have the file but the package does, the package file is copied first (an existing
    local file is never replaced). The returned path may not exist, if neither has the file.
    """
    path = user_calibration_dir(microscope_ID) / filename
    package_path = package_calibration_dir(microscope_ID) / filename
    if not path.exists() and package_path.is_file():
        shutil.copy2(package_path, path)
        logger.info(f"ℹ️ Copied '{filename}' of the package to the local calibration folder '{path.parent}'.")
    return path


_merged_standards_files: set = set()  # local standards files already merged with the package in this process


def user_standards_file(microscope_ID: str, meas_type: str, beam_energy: float) -> Path:
    """
    Path of the experimental standards file in the local calibration folder (see user_calibration_file).

    The first time in a process, the standards published in the package since the last merge are merged into the
    local file (see autoemx.calibrations.standards_sync): entries changed only in the package are taken, entries
    changed locally are kept. A failed merge leaves the local file as it is.
    """
    filename = standards_filename(meas_type, beam_energy)
    path = user_calibration_file(microscope_ID, filename)
    if path not in _merged_standards_files:
        _merged_standards_files.add(path)
        _merge_package_standards(path, package_calibration_dir(microscope_ID) / filename)
    return path


def _merge_package_standards(local_path: Path, package_path: Path) -> None:
    """Merge the package standards file into the local one, logging what changed."""
    try:
        from autoemx.calibrations.standards_sync import sync_standards_file
        report = sync_standards_file(local_path, package_path)
    except Exception as e:
        logger.warning(f"⚠️ Could not merge the standards of the package into '{local_path}' (left unchanged): {e}")
        return
    if report is None or not (report.changed or report.conflicts):
        return
    message = f"Merged the standards published in the package into '{local_path}': {report.summary()}."
    if report.conflicts:
        logger.warning(f"⚠️ {message} Entries changed both locally and in the package keep the local values; "
                       f"see the merge report in '{local_path.parent}'.")
    else:
        logger.info(f"ℹ️ {message}")


def user_cache_dir(microscope_ID: str) -> Path:
    """Cache of quantities computed from the calibrations of the microscope, ``~/.autoemx/cache/<microscope_ID>/``."""
    path = AUTOEMX_HOME / "cache" / microscope_ID
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_detector_channel_params_file(microscope_ID: str) -> Optional[Path]:
    """Most recent detector channel parameters file in the local calibration folder (None if there is none)."""
    params_dir = user_calibration_dir(microscope_ID) / cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_DIR
    files = sorted(params_dir.glob(f"*_{cnst.DETECTOR_CHANNEL_PARAMS_CALIBR_FILENAME}.json"))
    return files[-1] if files else None


def _assignments(source: str) -> Dict[str, Tuple[int, int]]:
    """First and last line (1-based) of each top-level assignment of a module, by name."""
    lines: Dict[str, Tuple[int, int]] = {}
    for node in ast.parse(source).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            if isinstance(target, ast.Name):
                lines[target.id] = (node.lineno, node.end_lineno)
    return lines


def _local_defaults_source(package_source: str) -> str:
    """Initial local defaults file: the package file without its code (functions and calls) under a header."""
    from autoemx._version import __version__

    lines: List[Optional[str]] = list(package_source.splitlines())
    for node in ast.parse(package_source).body:
        if isinstance(node, ast.FunctionDef) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            # e.g. the call applying the local defaults: running it from the local file would recurse
            first = node.lineno - len(node.decorator_list) if isinstance(node, ast.FunctionDef) else node.lineno
            for i in range(first - 1, node.end_lineno):
                lines[i] = None
    header = [
        "# Local default values of AutoEMX, created from AutoEMX " + __version__ + ".",
        "#",
        "# Edit a value to change the default of AutoEMX. Values you have not changed are updated when a new version of",
        "# AutoEMX changes them, and defaults added by new versions are appended; values you changed are kept. To go",
        "# back to the default of AutoEMX, set the value back or delete its line. Changes apply the next time AutoEMX",
        "# is imported (restart Python or the GUI).",
        "",
    ]
    return "\n".join(header + [line for line in lines if line is not None]).rstrip("\n") + "\n"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _sync_local_defaults(
    local_source: str,
    local_values: Dict[str, Any],
    package_source: str,
    package_values: Dict[str, Any],
    published: Dict[str, List[str]],
) -> Tuple[str, List[str], List[str], List[str]]:
    """Bring the values not changed locally up to date with the package, as for the local standards files.

    A local value is unchanged when it equals a value the package has published (``published``: the repr of every
    value of each default seen in the package). Unchanged values that differ from the package value are replaced by
    the package definition, and defaults missing from the local file are appended.

    Returns the new local source and the names updated, added and changed locally.
    """
    local_lines = local_source.splitlines()
    package_lines = package_source.splitlines()
    local_assignments = _assignments(local_source)
    package_assignments = _assignments(package_source)

    def package_definition(name: str) -> List[str]:
        first, last = package_assignments[name]
        return package_lines[first - 1:last]

    updated, changed_locally = [], []
    # From the end of the file, so that the line numbers of the assignments not yet replaced stay valid
    for name, (first, last) in sorted(local_assignments.items(), key=lambda item: item[1], reverse=True):
        if name not in package_values:
            continue
        local_repr = repr(local_values.get(name))
        if local_repr == repr(package_values[name]):
            continue
        if local_repr in published.get(name, []):
            local_lines[first - 1:last] = package_definition(name)
            updated.append(name)
        else:
            changed_locally.append(name)

    added = [name for name in package_values if name not in local_assignments]
    if added:
        from autoemx._version import __version__

        local_lines += ["", f"# Added by AutoEMX {__version__}"]
        for name in added:
            local_lines += package_definition(name)
    return "\n".join(local_lines) + "\n", sorted(updated), added, sorted(changed_locally)


def load_local_defaults(package_defaults_file: Path, package_values: Dict[str, Any]) -> Dict[str, Any]:
    """Values of the local defaults file ``~/.autoemx/defaults.py``, after bringing it up to date with the package.

    The local file is created the first time as a copy of the package defaults. After that, like the local standards
    files, the values not changed locally follow the package: ``~/.autoemx/defaults_published.json`` keeps every value
    the package has published for each default, and a local value equal to one of them is replaced by the current
    package value. Values changed locally are kept. Names that are not package defaults (e.g. misspelled) are
    reported and ignored. If the local file cannot be read or run, the error is reported and the package values apply.

    Parameters
    ----------
    package_defaults_file : Path
        The package defaults module (autoemx/config/defaults.py).
    package_values : dict
        The value of each default defined in the package module.
    """
    path = AUTOEMX_HOME / LOCAL_DEFAULTS_FILENAME
    published_path = AUTOEMX_HOME / LOCAL_DEFAULTS_PUBLISHED_FILENAME
    try:
        package_source = package_defaults_file.read_text(encoding="utf-8")
        published: Dict[str, List[str]] = (
            json.loads(published_path.read_text(encoding="utf-8")) if published_path.exists() else {}
        )
        if not path.exists():
            _write_text_atomic(path, _local_defaults_source(package_source))
            logger.info(f"Created the local defaults file {path}: edit a value there to change it.")

        local_source = path.read_text(encoding="utf-8")
        namespace: Dict[str, Any] = {"__file__": str(path), "__name__": "autoemx_local_defaults"}
        exec(compile(local_source, str(path), "exec"), namespace)
        local_names = list(_assignments(local_source))
        local_values = {name: namespace[name] for name in local_names}

        new_source, updated, added, changed_locally = _sync_local_defaults(
            local_source, local_values, package_source, package_values, published
        )
        if updated or added:
            _write_text_atomic(path, new_source)
            if updated:
                logger.info(f"Local defaults updated to the values of AutoEMX: {', '.join(updated)}")
            if added:
                logger.info(f"Local defaults added: {', '.join(added)}")
            namespace = {"__file__": str(path), "__name__": "autoemx_local_defaults"}
            exec(compile(new_source, str(path), "exec"), namespace)
            local_names = list(_assignments(new_source))

        # Record the current package values as published
        for name, value in package_values.items():
            values = published.setdefault(name, [])
            if repr(value) not in values:
                values.append(repr(value))
        _write_text_atomic(published_path, json.dumps(published, indent=1, sort_keys=True))
    except Exception as e:
        logger.warning(f"⚠️ Local defaults file {path} not used, the defaults of AutoEMX apply instead: {e}")
        return {}

    unknown = sorted(name for name in local_names if name not in package_values)
    if unknown:
        logger.warning(f"⚠️ Ignored values of {path} that are not AutoEMX defaults: {', '.join(unknown)}")
    if changed_locally:
        logger.info(f"Local defaults changed from those of AutoEMX ({path}): {', '.join(changed_locally)}")
    return {name: namespace[name] for name in local_names if name in package_values}
