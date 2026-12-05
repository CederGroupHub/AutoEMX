#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Outputs of the fit of an experimental standard, saved in its standards_quant{N} folder."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from autoemx.runners.batch_fit_experimental_stds import batch_fit_experimental_stds
import autoemx.utils.constants as cnst

# Al standard of an SDD calibration (5 spectra, already fitted)
AL_STANDARD = Path(__file__).resolve().parent / "inputs" / "SDD_calibration_Al"


@pytest.fixture
def stds_path(tmp_path: Path) -> Path:
    shutil.copytree(AL_STANDARD, tmp_path / "Al")
    return tmp_path


def test_standards_outputs_saved_in_quantification_folder(stds_path: Path):
    files_before = set((stds_path / "Al").glob("*.csv"))
    [analyzer] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False)
    quant_id = int(analyzer.current_quant_config.quantification_id)
    out_dir = stds_path / "Al" / f"standards_quant{quant_id}"

    pb_ratios = pd.read_csv(out_dir / "pb_ratios.csv")
    peak_columns = [col for col in pb_ratios.columns if "_" in col and col[0].isupper() and col.split("_")[0].isalpha()
                    and col not in (cnst.QUANT_FLAG_DF_KEY, cnst.SP_ID_DF_KEY, cnst.STD_PEAKS_EXCLUDED_KEY)]
    assert peak_columns and all(col.split("_")[0] in analyzer.detectable_els_sample for col in peak_columns)
    assert cnst.QUANT_FLAG_DF_KEY in pb_ratios.columns
    assert len(pb_ratios) == 5

    # Used marker consistent with the spectra counted for each peak
    assert pb_ratios[cnst.STD_SP_USED_KEY].dtype == bool
    results_n = pd.read_csv(out_dir / "standard_results.csv").set_index("peak")[cnst.N_SP_USED_KEY]
    assert int(pb_ratios[cnst.STD_SP_USED_KEY].sum()) == int(results_n["Al_Ka1"])

    results = pd.read_csv(out_dir / "standard_results.csv")
    assert list(results.columns[:5]) == ["peak", cnst.N_SP_USED_KEY, cnst.MEAS_PB_DF_KEY, cnst.STDEV_PB_DF_KEY,
                                         cnst.REL_ER_PERCENT_PB_DF_KEY]
    row = results.iloc[0]
    assert row[cnst.REL_ER_PERCENT_PB_DF_KEY] == pytest.approx(
        row[cnst.STDEV_PB_DF_KEY] / row[cnst.MEAS_PB_DF_KEY] * 100, abs=0.01)

    settings = (out_dir / "standards_settings.txt").read_text()
    assert "Standards file updated: not updated" in settings
    # Nothing written in the sample folder itself any more
    assert set((stds_path / "Al").glob("*.csv")) == files_before


def test_peaks_below_min_pb_ratio_marked_excluded(stds_path: Path):
    [analyzer] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False,
                                             min_acceptable_PB_ratio=7000)
    out_dir = stds_path / "Al" / f"standards_quant{int(analyzer.current_quant_config.quantification_id)}"
    pb_ratios = pd.read_csv(out_dir / "pb_ratios.csv", keep_default_na=False)
    accepted = pb_ratios[cnst.QUANT_FLAG_DF_KEY] == 0
    weak = accepted & (pb_ratios["Al_Ka1"] < 7000)
    assert weak.any()  # 7000 excludes some spectra of this standard
    assert (pb_ratios.loc[weak, cnst.STD_PEAKS_EXCLUDED_KEY] == "Al_Ka1").all()
    assert not pb_ratios.loc[weak, cnst.STD_SP_USED_KEY].any()  # Al_Ka1 is its only peak
    results = pd.read_csv(out_dir / "standard_results.csv").set_index("peak")
    assert int(pb_ratios[cnst.STD_SP_USED_KEY].sum()) == int(results.loc["Al_Ka1", cnst.N_SP_USED_KEY])


def test_spectra_excluded_by_user(stds_path: Path):
    [analyzer] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False,
                                             spectra_to_exclude={"Al": [1, 3]})
    out_dir = stds_path / "Al" / f"standards_quant{int(analyzer.current_quant_config.quantification_id)}"
    pb_ratios = pd.read_csv(out_dir / "pb_ratios.csv", keep_default_na=False).set_index(cnst.SP_ID_DF_KEY)
    assert not pb_ratios.loc[[1, 3], cnst.STD_SP_USED_KEY].any()
    assert pb_ratios.loc[[1, 3], cnst.COMMENTS_DF_KEY].str.startswith("excluded by user").all()
    assert pb_ratios.loc[[1, 3], "Al_Ka1"].gt(0).all()  # still fitted
    results = pd.read_csv(out_dir / "standard_results.csv").set_index("peak")
    used_pbs = pb_ratios.loc[[0, 2, 4], "Al_Ka1"]
    assert int(results.loc["Al_Ka1", cnst.N_SP_USED_KEY]) == 3
    assert results.loc["Al_Ka1", cnst.MEAS_PB_DF_KEY] == pytest.approx(used_pbs.mean(), abs=0.1)
    assert "Spectra excluded by user (Spectrum #): 1, 3" in (out_dir / "standards_settings.txt").read_text()


def test_element_identification_off_for_standards(stds_path: Path):
    from autoemx.core.composition_analysis.analyser import EMXSp_Composition_Analyzer

    import autoemx.runners.batch_fit_experimental_stds as runner

    ledger = runner.load_sample_ledger(stds_path / "Al" / (cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT))
    cfgs = runner.ledger_runtime_configs(ledger)
    cfgs.quant_cfg.identify_missing_elements = True  # e.g. saved on in the active quantification
    analyzer = EMXSp_Composition_Analyzer.from_ledger(
        ledger, cfgs, exp_stds_cfg=ledger.configs.measurement_cfg.exp_stds_cfg, sample_id="Al", verbose=False)
    assert analyzer.exp_stds_cfg.is_exp_std_measurement
    assert analyzer.quant_cfg.identify_missing_elements is False
    analyzer.quant_cfg.identify_missing_elements = True
    assert analyzer._identify_missing_elements() is False


def test_pb_ratios_used_has_only_values_used(stds_path: Path):
    [analyzer] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False,
                                             min_acceptable_PB_ratio=7000, spectra_to_exclude={"Al": [3]})
    out_dir = stds_path / "Al" / f"standards_quant{int(analyzer.current_quant_config.quantification_id)}"
    pb_ratios = pd.read_csv(out_dir / "pb_ratios.csv")
    used = pd.read_csv(out_dir / "pb_ratios_used.csv")
    assert used[cnst.STD_SP_USED_KEY].all()
    assert set(used[cnst.SP_ID_DF_KEY]) == set(pb_ratios.loc[pb_ratios[cnst.STD_SP_USED_KEY], cnst.SP_ID_DF_KEY])
    assert 3 not in set(used[cnst.SP_ID_DF_KEY])  # excluded by user
    results = pd.read_csv(out_dir / "standard_results.csv").set_index("peak")
    assert used["Al_Ka1"].count() == int(results.loc["Al_Ka1", cnst.N_SP_USED_KEY])
    assert used["Al_Ka1"].mean() == pytest.approx(results.loc["Al_Ka1", cnst.MEAS_PB_DF_KEY], abs=0.1)


def test_refit_ignores_changes_of_library_pb_values(stds_path: Path, monkeypatch):
    from autoemx.core.composition_analysis.ledger import LedgerModule

    [first] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False)
    first_id = int(first.current_quant_config.quantification_id)

    # The library P/B values change, e.g. after the standard was written to it
    original = LedgerModule._extract_reference_values_from_standards

    def changed_values(self, *args, **kwargs):
        values = original(self, *args, **kwargs) or {}
        return {key: (float(value) * 1.5 if isinstance(value, (int, float)) else value) for key, value in values.items()} \
            or {"Al_Ka1": 12345.0}

    monkeypatch.setattr(LedgerModule, "_extract_reference_values_from_standards", changed_values)
    [second] = batch_fit_experimental_stds(std_ids=["Al"], stds_path=str(stds_path), update_std_library=False)
    assert int(second.current_quant_config.quantification_id) == first_id
