#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-way merge of the package standards into the local standards files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pytest

from autoemx.calibrations.standards_sync import (
    add_to_published_history,
    load_standards_file,
    published_fingerprints,
    published_history_path,
    merge_standards,
    package_base_path,
    save_package_base,
    sync_standards_file,
)
from autoemx.config.schema_models import EDSStandardsFile, StandardEntry, StandardLine

MODE = "point"


def _entry(std_id: str, pb: float, date: str = "2026-01-01 10:00:00") -> StandardEntry:
    return StandardEntry(standard_id=std_id, datetime=date, corrected_pb=pb, rel_stdev_pb_percent=1.0,
                         stdev_pb=pb / 100, use_for_mean_calc=True)


def _stds(entries: Dict[Tuple[str, str], float]) -> EDSStandardsFile:
    """Standards file from {(el_line, standard_id): corrected P/B}."""
    lines: Dict[str, StandardLine] = {}
    for (el_line, std_id), pb in entries.items():
        lines.setdefault(el_line, StandardLine()).entries.append(_entry(std_id, pb))
    for line in lines.values():
        line.reference_mean = line.compute_reference_mean("2026-01-01 10:00:00")
    stds = EDSStandardsFile(schema_version=1, measurement_type="EDS", beam_energy_keV=15, standards_by_mode={})
    stds.standards_by_mode = {MODE: lines}
    return stds


def _pb(stds: EDSStandardsFile, el_line: str, std_id: str) -> Optional[float]:
    line = stds.standards_by_mode[MODE].get(el_line)
    entries = [e.corrected_pb for e in line.entries if e.standard_id == std_id] if line else []
    return entries[0] if entries else None


def test_package_additions_and_updates_taken_when_local_unchanged():
    base = _stds({("Al_Ka1", "Al"): 100.0, ("Fe_Ka1", "Fe"): 200.0})
    local = _stds({("Al_Ka1", "Al"): 100.0, ("Fe_Ka1", "Fe"): 200.0})
    package = _stds({("Al_Ka1", "Al"): 110.0, ("Fe_Ka1", "Fe"): 200.0, ("Ho_La1", "Ho2O3"): 1700.0})
    merged, report = merge_standards(base, local, package)
    assert _pb(merged, "Al_Ka1", "Al") == 110.0
    assert _pb(merged, "Ho_La1", "Ho2O3") == 1700.0
    assert report.updated == [(MODE, "Al_Ka1", "Al")]
    assert report.added == [(MODE, "Ho_La1", "Ho2O3")]
    assert not report.conflicts
    # Reference means follow the merged entries
    assert merged.standards_by_mode[MODE]["Al_Ka1"].reference_mean.corrected_pb == 110.0
    assert merged.standards_by_mode[MODE]["Ho_La1"].reference_mean.corrected_pb == 1700.0


def test_local_changes_kept_when_package_unchanged():
    base = _stds({("Al_Ka1", "Al"): 100.0})
    local = _stds({("Al_Ka1", "Al"): 120.0, ("Cu_Ka1", "Cu"): 300.0})
    package = _stds({("Al_Ka1", "Al"): 100.0})
    merged, report = merge_standards(base, local, package)
    assert _pb(merged, "Al_Ka1", "Al") == 120.0
    assert _pb(merged, "Cu_Ka1", "Cu") == 300.0
    assert not report.changed and not report.conflicts


def test_conflicts_keep_local():
    base = _stds({("Al_Ka1", "Al"): 100.0, ("Fe_Ka1", "Fe"): 200.0})
    local = _stds({("Al_Ka1", "Al"): 120.0, ("Fe_Ka1", "Fe"): 210.0})
    package = _stds({("Al_Ka1", "Al"): 130.0})  # Al changed in both, Fe removed from package but changed locally
    merged, report = merge_standards(base, local, package)
    assert _pb(merged, "Al_Ka1", "Al") == 120.0
    assert _pb(merged, "Fe_Ka1", "Fe") == 210.0
    assert sorted(report.conflicts) == [(MODE, "Al_Ka1", "Al"), (MODE, "Fe_Ka1", "Fe")]
    assert not report.changed


def test_package_removal_applied_when_local_unchanged():
    base = _stds({("Al_Ka1", "Al"): 100.0, ("Al_Ka1", "Al2O3"): 90.0})
    local = _stds({("Al_Ka1", "Al"): 100.0, ("Al_Ka1", "Al2O3"): 90.0})
    package = _stds({("Al_Ka1", "Al"): 100.0})
    merged, report = merge_standards(base, local, package)
    assert _pb(merged, "Al_Ka1", "Al2O3") is None
    assert report.removed == [(MODE, "Al_Ka1", "Al2O3")]
    assert merged.standards_by_mode[MODE]["Al_Ka1"].reference_mean.corrected_pb == 100.0


def test_without_base_adds_new_and_keeps_differing_local():
    local = _stds({("Al_Ka1", "Al"): 120.0, ("Cu_Ka1", "Cu"): 300.0, ("O_Ka1", "Al2O3"): 50.0})
    package = _stds({("Al_Ka1", "Al"): 100.0, ("Ho_La1", "Ho2O3"): 1700.0, ("O_Ka1", "Al2O3"): 50.0})
    merged, report = merge_standards(None, local, package)
    assert _pb(merged, "Al_Ka1", "Al") == 120.0  # differs: conflict, local kept
    assert _pb(merged, "Cu_Ka1", "Cu") == 300.0  # local only: kept
    assert _pb(merged, "Ho_La1", "Ho2O3") == 1700.0  # package only: added
    assert report.added == [(MODE, "Ho_La1", "Ho2O3")]
    assert report.conflicts == [(MODE, "Al_Ka1", "Al")]  # identical O_Ka1 is no conflict


def test_merge_does_not_modify_local():
    local = _stds({("Al_Ka1", "Al"): 100.0})
    _, _ = merge_standards(None, local, _stds({("Ho_La1", "Ho2O3"): 1700.0}))
    assert "Ho_La1" not in local.standards_by_mode[MODE]


# --- File level ---------------------------------------------------------------------------------------------

@pytest.fixture
def files(tmp_path: Path):
    local_path = tmp_path / "local" / "EDS_Stds_15keV.json"
    package_path = tmp_path / "package" / "EDS_Stds_15keV.json"
    local_path.parent.mkdir()
    package_path.parent.mkdir()
    return local_path, package_path


def test_sync_file_merges_backs_up_and_records_base(files):
    local_path, package_path = files
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(local_path)
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(package_path)
    save_package_base(local_path, package_path)
    _stds({("Al_Ka1", "Al"): 100.0, ("Ho_La1", "Ho2O3"): 1700.0}).to_json_file(package_path)  # published

    report = sync_standards_file(local_path, package_path)
    assert report.added == [(MODE, "Ho_La1", "Ho2O3")]
    merged = load_standards_file(local_path)
    assert _pb(merged, "Ho_La1", "Ho2O3") == 1700.0
    assert len(list(local_path.parent.glob("EDS_Stds_15keV.json_before_merge_*"))) == 1
    assert len(list(local_path.parent.glob("EDS_Stds_15keV_merge_report_*.txt"))) == 1
    assert package_base_path(local_path).read_bytes() == package_path.read_bytes()
    # Nothing published since: no merge
    assert sync_standards_file(local_path, package_path) is None


def test_sync_file_dry_run_changes_nothing(files):
    local_path, package_path = files
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(local_path)
    _stds({("Ho_La1", "Ho2O3"): 1700.0}).to_json_file(package_path)
    before = local_path.read_bytes()
    report = sync_standards_file(local_path, package_path, dry_run=True)
    assert report.added == [(MODE, "Ho_La1", "Ho2O3")]
    assert local_path.read_bytes() == before
    assert not package_base_path(local_path).exists()
    assert sorted(p.name for p in local_path.parent.iterdir()) == ["EDS_Stds_15keV.json"]


def test_sync_file_without_changes_only_records_base(files):
    local_path, package_path = files
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(local_path)
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(package_path)
    report = sync_standards_file(local_path, package_path)
    assert report is not None and not report.changed and not report.conflicts
    assert sorted(p.name for p in local_path.parent.iterdir()) == [".package_base", "EDS_Stds_15keV.json"]


# --- History of published values ----------------------------------------------------------------------------

def test_outdated_published_value_updated_without_base():
    old_package = _stds({("Nd_La1", "NdF3"): 500.0})
    new_package = _stds({("Nd_La1", "NdF3"): 550.0})
    local = _stds({("Nd_La1", "NdF3"): 500.0})  # installed with the old package, not refitted
    published = published_fingerprints(old_package)
    merged, report = merge_standards(None, local, new_package, published=published)
    assert _pb(merged, "Nd_La1", "NdF3") == 550.0
    assert report.updated == [(MODE, "Nd_La1", "NdF3")] and not report.conflicts


def test_own_measurement_kept_despite_history():
    published = published_fingerprints(_stds({("Nd_La1", "NdF3"): 500.0}))
    local = _stds({("Nd_La1", "NdF3"): 480.0})  # refitted by the user
    merged, report = merge_standards(None, local, _stds({("Nd_La1", "NdF3"): 550.0}), published=published)
    assert _pb(merged, "Nd_La1", "NdF3") == 480.0
    assert report.conflicts == [(MODE, "Nd_La1", "NdF3")]


def test_history_file_used_by_sync(files):
    local_path, package_path = files
    old_package = _stds({("Nd_La1", "NdF3"): 500.0})
    old_package.to_json_file(local_path)
    history_path = published_history_path(package_path)
    assert add_to_published_history(history_path, [old_package]) == 1
    assert add_to_published_history(history_path, [old_package]) == 0  # already there
    _stds({("Nd_La1", "NdF3"): 550.0}).to_json_file(package_path)
    report = sync_standards_file(local_path, package_path)
    assert report.updated == [(MODE, "Nd_La1", "NdF3")]
    assert _pb(load_standards_file(local_path), "Nd_La1", "NdF3") == 550.0


# --- Automatic merge when the local standards file is read -----------------------------------------------------

def test_package_standards_merged_when_local_file_read(tmp_path: Path, monkeypatch, caplog):
    import logging

    import autoemx._paths as paths

    package_calibrations = tmp_path / "package_calibrations"
    (package_calibrations / "TestScope").mkdir(parents=True)
    monkeypatch.setattr(paths, "PACKAGE_CALIBRATIONS_DIR", package_calibrations)
    monkeypatch.setattr(paths, "_merged_standards_files", set())
    package_path = package_calibrations / "TestScope" / "EDS_Stds_15keV.json"
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(package_path)

    # New local folder: copied from the package, base recorded, nothing to merge
    local_path = paths.user_standards_file("TestScope", "EDS", 15)
    assert package_base_path(local_path).read_bytes() == package_path.read_bytes()

    # The user refits Al; new standards are then published in the package
    _stds({("Al_Ka1", "Al"): 120.0}).to_json_file(local_path)
    _stds({("Al_Ka1", "Al"): 100.0, ("Ho_La1", "Ho2O3"): 1700.0}).to_json_file(package_path)
    monkeypatch.setattr(paths, "_merged_standards_files", set())  # a new process
    with caplog.at_level(logging.INFO):
        assert paths.user_standards_file("TestScope", "EDS", 15) == local_path
    merged = load_standards_file(local_path)
    assert _pb(merged, "Al_Ka1", "Al") == 120.0  # local refit kept
    assert _pb(merged, "Ho_La1", "Ho2O3") == 1700.0  # published standard added
    assert "added 1 entry (Ho2O3)" in caplog.text


def test_failed_merge_leaves_local_file(tmp_path: Path, monkeypatch):
    import autoemx._paths as paths

    package_calibrations = tmp_path / "package_calibrations"
    (package_calibrations / "TestScope").mkdir(parents=True)
    monkeypatch.setattr(paths, "PACKAGE_CALIBRATIONS_DIR", package_calibrations)
    monkeypatch.setattr(paths, "_merged_standards_files", set())
    package_path = package_calibrations / "TestScope" / "EDS_Stds_15keV.json"
    _stds({("Al_Ka1", "Al"): 100.0}).to_json_file(package_path)
    local_path = paths.user_standards_file("TestScope", "EDS", 15)
    before = local_path.read_bytes()
    package_path.write_text("{not json")
    monkeypatch.setattr(paths, "_merged_standards_files", set())
    assert paths.user_standards_file("TestScope", "EDS", 15) == local_path
    assert local_path.read_bytes() == before


def test_mean_kept_when_only_entries_excluded_from_the_mean_change():
    base = _stds({("O_Ka1", "MgO"): 700.0, ("O_Ka1", "EuPO4"): 750.0})
    for stds in (base,):
        stds.standards_by_mode[MODE]["O_Ka1"].entries[1].use_for_mean_calc = False
    local = base.model_copy(deep=True)
    package = base.model_copy(deep=True)
    package_line = package.standards_by_mode[MODE]["O_Ka1"]
    package_line.entries[1].corrected_pb = 800.0  # entry excluded from the mean, updated
    package_line.entries.append(_entry("Eu2O3", 820.0))
    package_line.entries[-1].use_for_mean_calc = False  # new entry excluded from the mean
    original_mean = local.standards_by_mode[MODE]["O_Ka1"].reference_mean

    merged, report = merge_standards(base, local, package)

    assert report.updated == [(MODE, "O_Ka1", "EuPO4")] and report.added == [(MODE, "O_Ka1", "Eu2O3")]
    assert merged.standards_by_mode[MODE]["O_Ka1"].reference_mean == original_mean  # not recomputed (same datetime)
