#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CI tests for single-spectrum fitting and quantification."""

from autoemx.runners.fit_and_quantify_spectrum_from_ledger import (
    fit_and_quantify_spectrum_from_ledger,
)

from ci_paths import WULFENITE_MINI_ID


def test_single_spectrum_quantification(results_path):
    quantifier = fit_and_quantify_spectrum_from_ledger(
        sample_ID=WULFENITE_MINI_ID,
        spectrum_ID=0,
        results_path=results_path,
        is_standard=False,
        quantify=False,
        plot_signal=False,
        zoom_plot=False,
        fit_tol=1e-4,
        is_particle=True,
        max_undetectable_w_fr=0,
        force_single_iteration=False,
        interrupt_fits_bad_spectra=False,
        print_results=False,
        quant_verbose=False,
        fitting_verbose=False,
    )

    assert quantifier is not None
    assert getattr(quantifier, "fit_result", None) is not None


def _set_active_quantification(results_path, **fields):
    """Edit the active (only) quantification of the Wulfenite_mini ledger copy."""
    import json
    from pathlib import Path

    ledger_path = Path(results_path) / WULFENITE_MINI_ID / "ledger.json"
    ledger = json.loads(ledger_path.read_text())
    quant = ledger["quantifications"][-1]
    options = fields.pop("options", {})
    quant.update(fields)
    quant["options"].update(options)
    ledger_path.write_text(json.dumps(ledger))


def _spy_fit(monkeypatch):
    """Record the arguments the ledger runner passes to fit_and_quantify_spectrum, without fitting."""
    import autoemx.runners.fit_and_quantify_spectrum_from_ledger as runner

    passed = {}
    monkeypatch.setattr(runner, "fit_and_quantify_spectrum", lambda **kw: passed.update(kw))
    return passed


def test_single_spectrum_uses_active_quantification_settings(results_path, monkeypatch):
    _set_active_quantification(
        results_path, sample_elements=["Pb", "Mo", "O", "Si"], substrate_elements=["C"],
        options={"fit_tolerance": 5e-3, "is_particle": False, "use_instrument_background": False},
    )
    passed = _spy_fit(monkeypatch)
    fit_and_quantify_spectrum_from_ledger(sample_ID=WULFENITE_MINI_ID, spectrum_ID=0, results_path=results_path,
                                          plot_signal=False)
    assert passed["els_sample"] == ["Pb", "Mo", "O", "Si"]
    assert passed["els_substrate"] == ["C"]
    assert passed["fit_tol"] == 5e-3
    assert passed["is_particle"] is False

    # Explicit arguments override the active quantification
    fit_and_quantify_spectrum_from_ledger(sample_ID=WULFENITE_MINI_ID, spectrum_ID=0, results_path=results_path,
                                          plot_signal=False, els_sample=["", "Fe"], fit_tol=1e-4, is_particle=True)
    assert passed["els_sample"] == ["Pb", "Mo", "O", "Si", "Fe"]
    assert passed["fit_tol"] == 1e-4
    assert passed["is_particle"] is True


def test_single_spectrum_uses_standards_file_of_active_quantification(results_path, monkeypatch, tmp_path):
    import pytest

    missing = str(tmp_path / "moved" / "EDS_Stds_15keV.json")
    _set_active_quantification(results_path, options={"use_project_specific_std_dict": True,
                                                      "project_std_dict_path": missing})
    passed = _spy_fit(monkeypatch)
    kwargs = dict(sample_ID=WULFENITE_MINI_ID, spectrum_ID=0, results_path=results_path, plot_signal=False)

    with pytest.raises(FileNotFoundError, match="active quantification"):
        fit_and_quantify_spectrum_from_ledger(**kwargs)

    fit_and_quantify_spectrum_from_ledger(**kwargs, standards_dict={"O_Ka1": []})  # explicit standards override
    assert passed["standards_dict"] == {"O_Ka1": []}

    fit_and_quantify_spectrum_from_ledger(**kwargs, quantify=False)  # fits need no standards
    assert passed["standards_dict"] is None


def test_detector_model_overrides_apply_to_the_fit_only(results_path):
    import pytest
    import autoemx.calibrations as calibs

    def escape_area_max(overrides):
        quantifier = fit_and_quantify_spectrum_from_ledger(
            sample_ID=WULFENITE_MINI_ID, spectrum_ID=0, results_path=results_path, quantify=False,
            plot_signal=False, print_results=False, quant_verbose=False, fitting_verbose=False,
            detector_model_overrides=overrides,
        )
        return quantifier.fit_result.params["Mo_La1_escSiKa_area"].max

    calibrated = escape_area_max(None)
    probability = calibs.escape_peak_probability["point"]
    assert escape_area_max({"escape_peak_probability": probability / 3}) == pytest.approx(calibrated / 3, rel=0.05)
    assert calibs.escape_peak_probability["point"] == probability  # restored after the fit

    with pytest.raises(ValueError, match="Unknown detector model values"):
        with calibs.detector_model_overrides("point", {"escape_probability": 0.01}):
            pass
