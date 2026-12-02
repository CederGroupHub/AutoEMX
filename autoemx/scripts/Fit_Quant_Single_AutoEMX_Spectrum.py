#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fitting and quantification of a single X-ray spectrum.

For spectrum-level analysis of fitting and quantification performance.

Run this module directly to process a spectrum with the defined configuration options

Notes
-----
- Only the `sample_ID` and 'spectrum_ID' are required if acquisition output is saved in the default Results directory;
  otherwise, specify `results_path`.

Created on Tue Jul 29 13:18:16 2025

@author: Andrea

Citation
--------
If you use this package, please cite:
A. Giunto et al., Accurate SEM-EDS Quantification, Automation, and Machine Learning Enable
High-Throughput Compositional Characterization of Powders,
Nature Communications 17, 9735 (2026).
https://doi.org/10.1038/s41467-026-76633-x
"""

# =============================================================================
# Sample and spectrum to process
# =============================================================================
sample_ID = 'Wulfenite_example'

els_sample = None  # None = elements of the active quantification; ['', 'Fe'] appends 'Fe' to them

spectrum_ID = 1  # Value reported in 'Spectrum #' metadata for the sample ledger

import os
results_path = os.path.dirname(os.path.abspath(__file__)) # Default: save and load results in the same folder as this script. Set to None to use the current working directory, or replace with another path.

# =============================================================================
# Options
# =============================================================================
is_standard = False
quantify = True
plot_signal = True
zoom_plot = False
line_to_plot = 'O_Ka'

max_undetectable_w_fr = 0
force_single_iteration = False
interrupt_fits_bad_spectra = False

# Params of the active quantification in the ledger when left unspecified (None)
energy_range_keV = None  # Fitted energy range (keV), e.g. (0.1, None)
els_substrate = None  # e.g. ['C', 'O', 'Al']; ['', 'Si'] appends 'Si' to the saved elements
fit_tol = None  # e.g. 1e-4
is_particle = None  # True: powder particles (particle geometry fitting parameters)
use_instrument_background = None

# Standards: path of a standards file (any name) or a dict of standards. None = those of the active
# quantification (its chosen standards file, if any), else the file in the microscope calibration folder
standards_dict = None


# =============================================================================
# Run
# =============================================================================
from autoemx.runners.fit_and_quantify_spectrum_from_ledger import fit_and_quantify_spectrum_from_ledger

quantifier = fit_and_quantify_spectrum_from_ledger(
    sample_ID=sample_ID,
    els_sample=els_sample,
    spectrum_ID=spectrum_ID,
    is_standard = is_standard,
    energy_range_keV = energy_range_keV,
    use_instrument_background=use_instrument_background,
    quantify=quantify,
    plot_signal=plot_signal,
    zoom_plot=zoom_plot,
    line_to_plot=line_to_plot,
    els_substrate=els_substrate,
    fit_tol=fit_tol,
    is_particle=is_particle,
    max_undetectable_w_fr=max_undetectable_w_fr,
    force_single_iteration=force_single_iteration,
    interrupt_fits_bad_spectra=interrupt_fits_bad_spectra,
    standards_dict=standards_dict,
    results_path = results_path
)

#%% Optionally print atomic and mass fractions of reference compound
# from autoemx.utils import print_element_fractions_table

# This uses the elements from the loaded sample config
# print_element_fractions_table('ZnF2')  # Or use: print_element_fractions_table(''.join(sample_cfg.elements))




