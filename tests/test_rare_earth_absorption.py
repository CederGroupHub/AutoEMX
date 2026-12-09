#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of the rare-earth M4,5 absorption: Elam values near the M4,5 edges of Pr-Ho for the continuum and other
elements' lines, and the effective self-absorption factor for each rare earth's own M lines.

Why and how these values were chosen: see the docstring of autoemx.data.Xray_absorption_coeffs.
"""
import shutil

import numpy as np
import pytest

from autoemx.data.Xray_absorption_coeffs import (
    ELAM_BLEND_EV,
    _elam_m45_tables,
    _line_self_abs_table,
    henke_mass_absorption_coeff,
    line_self_absorption_factor,
    xray_mass_absorption_coeff,
)
from autoemx.core.fitter.background import Background_Model
from ci_paths import INPUTS_DIR

EU_MA1, EU_MZ1 = 1.1371, 0.8719  # keV, autoemx line library
RARE_EARTHS_ELAM = ["Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho"]


def test_tables_load():
    elam = _elam_m45_tables()
    assert sorted(elam) == sorted(RARE_EARTHS_ELAM)
    for el, (E, mu) in elam.items():
        assert np.all(np.diff(E) > 0), el
        assert np.all(mu > 0), el
    factors = _line_self_abs_table()
    assert {el: f for el, (f, *_) in factors.items()} == dict(Pr=0.93, Sm=1.73, Eu=1.30, Gd=1.39, Tb=1.21, Ho=1.96,
                                                              Ge=0.23)
    for el, (_, lo, full, hi) in factors.items():
        assert lo < full <= hi, el
        if el in elam:  # rare earths: the factor ends with the Elam window
            assert hi == elam[el][0][-1], el


def test_elam_inside_window_henke_outside():
    # Eu at Ma1: Elam (2914 cm2/g in xraydb 4.5.8), not Henke (11250)
    assert xray_mass_absorption_coeff("Eu", EU_MA1) == pytest.approx(2913.6, rel=2e-3)
    assert henke_mass_absorption_coeff("Eu", EU_MA1)[0] == pytest.approx(11250, rel=2e-3)
    # Unchanged: far from the window, other elements, and elements from Er on
    for el, e in [("Eu", 5.0), ("Eu", 0.5), ("Fe", 6.4), ("O", 1.2), ("Er", 1.4), ("Yb", 1.5), ("Lu", 1.6)]:
        assert xray_mass_absorption_coeff(el, e) == pytest.approx(henke_mass_absorption_coeff(el, e)[0], rel=1e-12)


def test_scalar_and_array_outputs():
    assert np.isscalar(xray_mass_absorption_coeff("Eu", EU_MA1)) or np.ndim(xray_mass_absorption_coeff("Eu", EU_MA1)) == 0
    out = xray_mass_absorption_coeff("Eu", np.array([EU_MZ1, EU_MA1]))
    assert out.shape == (2,)
    assert out[1] == pytest.approx(xray_mass_absorption_coeff("Eu", EU_MA1))


@pytest.mark.parametrize("el", RARE_EARTHS_ELAM)
def test_continuous_at_window_ends(el):
    """
    Elam blends into Henke over ELAM_BLEND_EV at both window ends: no step there. Checked up to 4 eV outside the
    window, since windows that end at M3 - 5 eV (Gd, Ho) are followed by the real M3 edge.
    """
    E, _ = _elam_m45_tables()[el]
    for x_eV in (np.arange(E[0] - 4, E[0] + 1.5 * ELAM_BLEND_EV, 0.1), np.arange(E[-1] - 1.5 * ELAM_BLEND_EV, E[-1] + 4, 0.1)):
        x, end = x_eV / 1000, x_eV[0]
        steps = np.abs(np.diff(np.log(xray_mass_absorption_coeff(el, x))))
        assert steps.max() < 0.01, (el, end, steps.max())


def test_self_absorption_factor():
    mu_ma1 = xray_mass_absorption_coeff("Eu", EU_MA1)
    assert xray_mass_absorption_coeff("Eu", EU_MA1, self_absorption=True) == pytest.approx(1.30 * mu_ma1)
    # Below M5 (Mz), for elements without a factor (Nd: Elam), and for other elements: no factor
    assert xray_mass_absorption_coeff("Eu", EU_MZ1, self_absorption=True) == pytest.approx(
        xray_mass_absorption_coeff("Eu", EU_MZ1))
    assert line_self_absorption_factor("Nd", 1.0) == pytest.approx([1.0])
    assert xray_mass_absorption_coeff("Fe", 1.2, self_absorption=True) == pytest.approx(xray_mass_absorption_coeff("Fe", 1.2))
    # Full factor from M5 to M4 + 50 eV, back to 1 at the window end
    _, m5, full, hi = _line_self_abs_table()["Eu"]
    f = line_self_absorption_factor("Eu", np.array([m5 - 1, m5 + 1, full - 1, (full + hi) / 2, hi + 1]) / 1000)
    assert f == pytest.approx([1.0, 1.30, 1.30, 1.15, 1.0])


def test_ge_lb1_self_absorption():
    """Ge Lb1 straddles Ge's L3 edge: 0.23 x Henke for Ge's own lines just above L3, Henke for everything else."""
    lb1, la1, lb3 = 1.2183, 1.1878, 1.2938
    for e in (lb1, la1, lb3):
        assert xray_mass_absorption_coeff("Ge", e) == pytest.approx(henke_mass_absorption_coeff("Ge", e)[0])
    assert xray_mass_absorption_coeff("Ge", lb1, self_absorption=True) == pytest.approx(
        0.23 * henke_mass_absorption_coeff("Ge", lb1)[0])
    for e in (la1, lb3):  # below L3, or well above it
        assert xray_mass_absorption_coeff("Ge", e, self_absorption=True) == pytest.approx(xray_mass_absorption_coeff("Ge", e))


def test_line_el_scales_only_the_emitters_own_absorption():
    x = np.array([EU_MA1])
    comp = {"f_Eu": 0.6154, "f_P": 0.1254, "f_O": 0.2592}
    mu_cont = Background_Model._mass_abs_coeff(x, **comp)[0]
    mu_eu_line = Background_Model._mass_abs_coeff(x, line_el="Eu", **comp)[0]
    mu_p_line = Background_Model._mass_abs_coeff(x, line_el="P", **comp)[0]
    mu_eu = xray_mass_absorption_coeff("Eu", EU_MA1)
    assert mu_eu_line - mu_cont == pytest.approx(0.6154 * 0.30 * mu_eu, rel=1e-6)
    assert mu_p_line == pytest.approx(mu_cont)  # another element's line at the same energy: continuum absorption


def test_phirho_cache_distinguishes_line_el():
    Background_Model(False, beam_energy=15.0, emergence_angle=28.5)
    x = np.array([EU_MZ1, EU_MA1])
    kw = dict(det_angle=28.5, adr_abs=0, f_Eu=1.0)
    a_cont = Background_Model._abs_attenuation_phirho(x, **kw).copy()
    a_line = Background_Model._abs_attenuation_phirho(x, line_el="Eu", **kw).copy()  # same x object: cache must reset
    assert a_line[0] == pytest.approx(a_cont[0])  # Mz1 below M5: no factor
    assert a_line[1] < a_cont[1]  # Ma1 absorbed more


def test_line_el_is_not_a_fit_parameter():
    bm = Background_Model(False, beam_energy=15.0, emergence_angle=28.5)
    _, params = bm.get_abs_attenuation_mod_pars()
    assert "line_el" not in params


def test_eupo4_standard_pure_weight(tmp_path):
    """
    EuPO4 standard, 1 spectrum, fitted as in the tests that set the values (Ma1, Mz1, Mz2, Mg free): the pure-Eu
    (Mz1+Mz2)/Ma1 weight comes out at 1.76 (2.05 with Henke alone, which made EuPO4 and Eu2O3 disagree by 15 %).
    """
    from autoemx.runners.fit_and_quantify_spectrum_from_ledger import fit_and_quantify_spectrum_from_ledger

    shutil.copytree(INPUTS_DIR / "EuPO4_mini", tmp_path / "EuPO4_mini")
    q = fit_and_quantify_spectrum_from_ledger(
        sample_ID="EuPO4_mini", spectrum_ID=0, results_path=str(tmp_path), is_standard=True, quantify=False,
        plot_signal=False, is_particle=False, use_instrument_background=False, fit_tol=1e-4, max_undetectable_w_fr=0,
        print_results=False, quant_verbose=False, fitting_verbose=False,
        free_area_el_lines=["Eu_Ma1", "Eu_Mz1", "Eu_Mz2", "Eu_Mg"], identify_missing_elements=False)
    P, fitter = q.fit_result.params, q.fitter
    ratio = (P["Eu_Mz1_area"].value + P["Eu_Mz2_area"].value) / P["Eu_Ma1_area"].value

    bm = Background_Model(False, beam_energy=fitter.beam_energy, emergence_angle=fitter.emergence_angle)
    comp = {"Eu": 0.6154, "P": 0.1254, "O": 0.2592}
    A = lambda c, line: fitter._abs_attenuation_for_line(f"Eu_{line}", c, bm)
    corr = (A(comp, "Mz1") / A(comp, "Ma1")) / (A({"Eu": 1.0}, "Mz1") / A({"Eu": 1.0}, "Ma1"))
    assert corr == pytest.approx(0.732, abs=0.005)
    assert ratio / corr == pytest.approx(1.76, abs=0.05)
