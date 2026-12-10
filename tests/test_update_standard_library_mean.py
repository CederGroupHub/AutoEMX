#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Updating the standards library after fitting a standard: the reference mean of a line is recomputed only if the
new or the replaced entry of the standard counts toward it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autoemx.config.schema_models import EDSStandardsFile, StandardEntry, StandardLine
from autoemx.config.schema_models.standards import StandardFitLineResult, StandardsFitResults
from autoemx.core.composition_analysis.standards import StandardsModule

MODE = "point"
OLD_DATE = "2026-01-01 10:00:00"


def _entry(std_id: str, pb: float, used: bool) -> StandardEntry:
    return StandardEntry(standard_id=std_id, datetime=OLD_DATE, corrected_pb=pb, rel_stdev_pb_percent=1.0,
                         stdev_pb=1.0, use_for_mean_calc=used)


def _line(*entries: StandardEntry) -> StandardLine:
    line = StandardLine(entries=list(entries))
    line.reference_mean = line.compute_reference_mean(OLD_DATE)
    return line


def _fit_line(pb: float) -> StandardFitLineResult:
    return StandardFitLineResult(corrected_pb=pb, rel_stdev_pb_percent=1.0, stdev_pb=1.0, pb_ratios=[pb],
                                 peak_theoretical_energy_keV=1.0, n_spectra_used=1)


@pytest.fixture
def update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Runs the library update of standard 'EuPO4' on a standards file in memory; returns the updated file."""
    def _run(lines, fitted, els_to_use_for_mean):
        stds = EDSStandardsFile(schema_version=1, measurement_type="EDS", beam_energy_keV=15, standards_by_mode={})
        stds.standards_by_mode = {MODE: lines}
        monkeypatch.setattr(StandardsModule, "_load_standards",
                            staticmethod(lambda self: (stds, str(tmp_path / "EDS_Stds_15keV.json"))))
        analyzer = SimpleNamespace(
            standards=None, sample_id="EuPO4",
            measurement_cfg=SimpleNamespace(mode=MODE),
            exp_stds_cfg=SimpleNamespace(els_to_use_for_mean_PB_calc=els_to_use_for_mean, formula="EuPO4"),
            sample_cfg=SimpleNamespace(type="bulk"),
        )
        StandardsModule._update_standard_library(
            analyzer, StandardsFitResults(lines={el_line: _fit_line(pb) for el_line, pb in fitted.items()}))
        return stds.standards_by_mode[MODE]
    return _run


def test_mean_kept_when_refitted_entries_are_excluded_from_the_mean(update):
    lines = update({"O_Ka1": _line(_entry("MgO", 700.0, True), _entry("EuPO4", 750.0, False))},
                   {"O_Ka1": 800.0}, els_to_use_for_mean=["Eu"])
    assert next(e for e in lines["O_Ka1"].entries if e.standard_id == "EuPO4").corrected_pb == 800.0
    assert lines["O_Ka1"].reference_mean.corrected_pb == 700.0
    assert lines["O_Ka1"].reference_mean.datetime == OLD_DATE  # not recomputed


def test_mean_kept_for_new_line_entry_excluded_from_the_mean(update):
    lines = update({"P_Ka1": _line(_entry("InP", 750.0, True))}, {"P_Ka1": 800.0}, els_to_use_for_mean=[])
    assert lines["P_Ka1"].reference_mean.datetime == OLD_DATE


def test_mean_recomputed_when_entry_counts_toward_the_mean(update):
    lines = update({"Eu_La1": _line(_entry("EuF3", 1600.0, True), _entry("EuPO4", 1610.0, True))},
                   {"Eu_La1": 1710.0}, els_to_use_for_mean=["Eu"])
    assert lines["Eu_La1"].reference_mean.corrected_pb == pytest.approx(1655.0)
    assert lines["Eu_La1"].reference_mean.datetime != OLD_DATE


def test_mean_recomputed_when_entry_no_longer_counts_toward_the_mean(update):
    lines = update({"Eu_La1": _line(_entry("EuF3", 1600.0, True), _entry("EuPO4", 1800.0, True))},
                   {"Eu_La1": 1710.0}, els_to_use_for_mean=[])
    assert lines["Eu_La1"].reference_mean.corrected_pb == pytest.approx(1600.0)


def test_mean_recomputed_when_a_line_counting_toward_the_mean_is_not_fitted_again(update):
    lines = update({"Eu_Mz1": _line(_entry("EuF3", 300.0, True), _entry("EuPO4", 100.0, True))},
                   {"Eu_La1": 1710.0}, els_to_use_for_mean=["Eu"])
    assert [e.standard_id for e in lines["Eu_Mz1"].entries] == ["EuF3"]
    assert lines["Eu_Mz1"].reference_mean.corrected_pb == pytest.approx(300.0)
