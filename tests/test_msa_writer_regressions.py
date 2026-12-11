#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for MSA writing and acquisition-time spectrum persistence."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import autoemx.utils.constants as cnst
from autoemx.config.ledger_io import load_sample_ledger
from autoemx.utils.legacy.legacy_backfill import load_ledger_configs_from_legacy_json
from autoemx.utils.legacy.ledger_bootstrap import create_analyzer_ledger_from_legacy_data_csv
from autoemx.utils.legacy.spectrum_pointer_writer import write_spectrum_pointer_file

from ci_paths import INPUTS_DIR, WULFENITE_LEGACY_MINI_ID


def test_write_spectrum_pointer_file_preserves_template_tail(tmp_path: Path):
    template_path = tmp_path / "EM_metadata.msa"
    template_path.write_text(
        "".join(
            [
                "#FORMAT      : EMSA/MAS Spectral Data File\n",
                "#VERSION     : 1.0\n",
                "#NPOINTS     : 2\n",
                "#LIVETIME    : 1.00000000\n",
                "#REALTIME    : 2.00000000\n",
                "#SPECTRUM\n",
                "1.0\n",
                "2.0\n",
                "#ENDOFDATA   : \n",
                "TRAILER_LINE\n",
            ]
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "written.msa"

    write_spectrum_pointer_file(
        str(output_path),
        spectrum_vals=[10.0, 20.0, 30.0],
        xperchan=0.01,
        offset=-0.03,
        sample_result_dir=str(tmp_path),
        template_filename="EM_metadata.msa",
        live_time=7.5,
        real_time=8.5,
    )

    written_text = output_path.read_text(encoding="utf-8")

    assert "#ENDOFDATA   :" in written_text
    assert "TRAILER_LINE" in written_text
    assert "10.0\n" in written_text
    assert "20.0\n" in written_text
    assert "30.0\n" in written_text
    assert "#NPOINTS     : 3\n" in written_text
    assert "#LIVETIME    : 7.50000000\n" in written_text


def _header(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return text[: text.index("#SPECTRUM")]


def test_minimal_header_has_only_the_values_given(tmp_path: Path):
    path = tmp_path / "spectra" / "s.msa"
    write_spectrum_pointer_file(str(path), [1.0, 2.0], xperchan=10.0, offset=-30.0, beam_energy_keV=20.0,
                                emergence_angle=35.0, real_time=3.0)
    header = _header(path)
    assert "#BEAMKV   -kV: 20.000\n" in header and "#ELEVANGLE-dg: 35.0\n" in header
    assert "#OFFSET      : -30.000\n" in header and "#XPERCHAN    : 10.000\n" in header
    # Values AutoEMX does not know are left out, not assumed
    for key in ("#OWNER", "#EDSDET", "#AZIMANGLE", "#DATE", "#TIME", "#LIVETIME"):
        assert key not in header
    write_spectrum_pointer_file(str(path), [1.0, 2.0], xperchan=10.0, offset=-30.0)
    assert "#BEAMKV" not in _header(path) and "#ELEVANGLE" not in _header(path)


def test_template_date_is_dropped_and_acquisition_values_replaced(tmp_path: Path):
    (tmp_path / "EM_metadata.msa").write_text(
        "#FORMAT      : EMSA/MAS Spectral Data File\n#DATE        : 21-MAY-2026\n#TIME        : 09:25\n"
        "#NPOINTS     : 2\n#OFFSET      : -1.000\n#XPERCHAN    : 1.000\n#BEAMKV   -kV: 15.000\n"
        "#ELEVANGLE-dg: 28.5\n##INSTRUMENT : MVE081392\n#SPECTRUM    : Spectral Data Starts Here\n1.0\n2.0\n"
        "#ENDOFDATA   : \n",
        encoding="utf-8",
    )
    path = tmp_path / "written.msa"
    write_spectrum_pointer_file(str(path), [5.0, 6.0, 7.0], xperchan=10.0, offset=-30.0,
                                sample_result_dir=str(tmp_path), beam_energy_keV=20.0, emergence_angle=35.0)
    header = _header(path)
    assert "#DATE" not in header and "#TIME" not in header
    assert "#BEAMKV   -kV: 20.000\n" in header and "#ELEVANGLE-dg: 35.0\n" in header
    assert "#OFFSET      : -30.000\n" in header and "#XPERCHAN    : 10.000\n" in header
    assert "##INSTRUMENT : MVE081392\n" in header  # instrument details of the template are kept


def test_unknown_calibration_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="calibration"):
        write_spectrum_pointer_file(str(tmp_path / "s.msa"), [1.0], xperchan=None, offset=-30.0)


@pytest.fixture
def legacy_sample_dir(tmp_path: Path) -> Path:
    """Legacy sample (Data.csv, no spectrum files) measured, according to its configs, at 20 keV."""
    sample_dir = tmp_path / WULFENITE_LEGACY_MINI_ID
    shutil.copytree(INPUTS_DIR / WULFENITE_LEGACY_MINI_ID, sample_dir)
    config_path = sample_dir / "Comp_analysis_configs.json"
    configs = json.loads(config_path.read_text())
    configs["measurement_cfg"]["beam_energy_keV"] = 20
    config_path.write_text(json.dumps(configs))
    return sample_dir


def _first_spectrum_header(sample_dir: Path) -> str:
    return _header(sorted((sample_dir / cnst.SPECTRA_DIR).glob("*.msa"))[0])


def test_legacy_import_writes_the_configs_values(legacy_sample_dir: Path):
    load_sample_ledger(legacy_sample_dir / (cnst.LEDGER_FILENAME + cnst.LEDGER_FILEEXT))
    header = _first_spectrum_header(legacy_sample_dir)
    assert "#BEAMKV   -kV: 20.000\n" in header and "#ELEVANGLE-dg: 28.5\n" in header
    assert "#OFFSET      : -34.245\n" in header and "#XPERCHAN    : 9.972\n" in header


def test_analyzer_legacy_import_writes_spectrum_files(legacy_sample_dir: Path):
    configs = load_ledger_configs_from_legacy_json(str(legacy_sample_dir))
    analyzer = SimpleNamespace(
        sample_result_dir=str(legacy_sample_dir), sample_id=WULFENITE_LEGACY_MINI_ID,
        **{name: getattr(configs, name) for name in type(configs).model_fields},
        quant_cfg=SimpleNamespace(spectrum_lims=None, use_instrument_background=False),
    )
    ledger = create_analyzer_ledger_from_legacy_data_csv(analyzer, default_ledger_configs=configs)
    assert ledger.spectra
    assert "#BEAMKV   -kV: 20.000\n" in _first_spectrum_header(legacy_sample_dir)
