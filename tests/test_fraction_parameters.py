#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Free mass fractions of the first fit are non-negative and sum to 1 (or at most 1), whatever the fitted shares.

Previously, fractions were differences of running sums each bounded to [0, 1] on its own: a decreasing running sum gave
a negative fraction, clipped to 0, and a total above 1. No spectra are fitted.
"""

from __future__ import annotations

import pytest

from autoemx.core.fitter.fitter import XSp_Fitter

ELS = ["A", "B", "C", "D", "E"]


def _fraction_pars(force_fr_total=True, els_w_fr=None):
    fitter = XSp_Fitter.__new__(XSp_Fitter)
    fitter.els_w_fr = els_w_fr
    fitter.force_fr_total = force_fr_total
    fitter.verbose = False
    return fitter._get_fraction_pars(ELS)


def _fractions(pars):
    pars.update_constraints()
    return {el: pars["f_" + el].value for el in ELS}


@pytest.mark.parametrize("force_fr_total", [True, False])
def test_fractions_start_equal(force_fr_total):
    assert _fractions(_fraction_pars(force_fr_total)) == pytest.approx({el: 0.2 for el in ELS})


@pytest.mark.parametrize("shares", [(0.05, 0.99, 0.0, 0.9), (1, 1, 1, 1), (0, 0, 0, 0), (0.5, 0.2, 0.9, 0.3)])
def test_fractions_non_negative_and_summing_to_one(shares):
    pars = _fraction_pars()
    for el, share in zip(ELS, shares):
        pars["share_" + el].set(value=share)
    frs = _fractions(pars)
    assert min(frs.values()) >= 0
    assert sum(frs.values()) == pytest.approx(1)


def test_total_at_most_one_without_forced_total():
    pars = _fraction_pars(force_fr_total=False)
    for el, share in zip(ELS, (0.3, 0.5, 0.1, 0.7, 0.4)):
        pars["share_" + el].set(value=share)
    frs = _fractions(pars)
    assert min(frs.values()) >= 0
    assert sum(frs.values()) < 1


def test_given_fractions_fixed():
    w_frs = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.15, "E": 0.25}
    pars = _fraction_pars(els_w_fr=w_frs)
    assert {el: pars["f_" + el].value for el in ELS} == w_frs
    assert not any(p.vary for p in pars.values())
