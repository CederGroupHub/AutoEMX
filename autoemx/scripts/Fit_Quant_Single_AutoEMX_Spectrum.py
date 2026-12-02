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
# Advanced fit options
# =============================================================================
# Detector model values to use for this fit instead of the calibrated ones (the calibration files are not changed).
# Calibrated values of PhenomXL, point mode (see your microscope's detector_model.json):
#   'escape_peak_probability': 0.03       max escape peak area / parent peak area
#   'pileup_peak_probability': 0.003      max pile-up peak area / parent peak area
#   'weight_Ll_ref_Ka1': 0.05             max Ll / Ka1 area (12 < Z < 20; x5 for particles)
#   'gen_background_time_scaling_factor': 0.0853   continuum scaling K per second of live time (initial guess)
#   'strobe_peak_int_factor': 1.0         zero strobe peak intensity per second of collection time (initial guess)
#   'zero_strobe_peak_sigma': 0.16        zero strobe peak width (keV, fixed)
detector_model_overrides = None  # e.g. {'escape_peak_probability': 0.02}

# Parameters fitted freely instead of being fixed by the detector model or tied by calibrated weights. None = default
free_area_el_lines = None  # e.g. ['Fe_Kb1']: area not tied to the reference line (Fe_Ka1)
free_peak_shape_els = None  # e.g. ['Fe']: elements whose peak shapes are fitted
free_peak_shape_params = None  # for free_peak_shape_els, among ['gamma', 'f_tail', 'R_e', 'F_loss']; None = all
free_background_params = None  # among ['P', 'F', 'beta']; None = beta free for bulk samples only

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
    free_area_el_lines=free_area_el_lines,
    free_peak_shape_els=free_peak_shape_els,
    free_peak_shape_params=free_peak_shape_params,
    free_background_params=free_background_params,
    detector_model_overrides=detector_model_overrides,
    results_path = results_path
)

#%% Optionally print atomic and mass fractions of reference compound
# from autoemx.utils import print_element_fractions_table

# This uses the elements from the loaded sample config
# print_element_fractions_table('ZnF2')  # Or use: print_element_fractions_table(''.join(sample_cfg.elements))




