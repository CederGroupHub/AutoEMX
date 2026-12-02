#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fitting and quantification of a single X-ray spectrum, extracted from a .msa file (typycally exported by EDS software).

For spectrum-level analysis of fitting and quantification performance.

Run this module directly to process a spectrum with the defined configuration options

Created on Thu Jan 15 15:49:51 2026

@author: Andrea

Citation
--------
If you use this package, please cite:
A. Giunto et al., Accurate SEM-EDS Quantification, Automation, and Machine Learning Enable
High-Throughput Compositional Characterization of Powders,
Nature Communications 17, 9735 (2026).
https://doi.org/10.1038/s41467-026-76633-x
"""
import os

from autoemx.utils import load_msa
from autoemx.config import defaults
from autoemx.runners.fit_and_quantify_spectrum import fit_and_quantify_spectrum

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

#%% Sample definition
spectrum_path = os.path.join('input', 'Example_spectrum.msa')

els_sample = ['Bi','Fe','O']
els_substrate = ['C']

is_particle = True

#%% Fit and Quant definitions
quantify = True

energy_range_keV = (0.1, None)  # Fitted energy range (keV); upper None = beam energy / overvoltage (defaults.fit_max_energy_overvoltage)
fit_tol = 1e-3
max_undetectable_w_fr = 0

interrupt_fits_bad_spectra = False
force_single_iteration = False

print_results = True
plot_signal = True

#%% Instrument definition
microscope_ID = defaults.microscope_ID
measurement_type = defaults.measurement_type
measurement_mode = defaults.measurement_mode

# Standards to quantify with: path of a standards file, e.g. '/path/to/EDS_Stds_20keV.json' (any name), whose
# standards for measurement_mode are used, or a dict of standards. None = standards file in the microscope calibration folder
standards_dict = None

#%% Advanced fit options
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

#%% Extract metadata
_, spectrum_vals, metadata = load_msa(spectrum_path)
# print(metadata)
en_axis_units = metadata['XUNITS']
if 'keV' in en_axis_units:
    en_scaling_factor = 1
elif 'eV' in en_axis_units:
    en_scaling_factor = 1000
else:
    raise ValueError(f"Energy axis unit '{en_axis_units}' unrecognized. Please correct")

offset = float(metadata['OFFSET'])/en_scaling_factor
scale = float(metadata['XPERCHAN'])/en_scaling_factor

beam_en_key = [k for k in metadata.keys() if 'BEAMKV' in k][0]
beam_energy = float(metadata[beam_en_key])

emergence_angle_key = [k for k in metadata.keys() if 'ELEVANGLE' in k][0]
emergence_angle = float(metadata[emergence_angle_key])

livetime_key = [k for k in metadata.keys() if 'LIVETIME' in k][0]
sp_collection_time = float(metadata[livetime_key])

#%% Quantification
quantifier = fit_and_quantify_spectrum(
    spectrum_vals = spectrum_vals,
    microscope_ID = microscope_ID,
    meas_type = measurement_type,
    meas_mode = measurement_mode,
    det_ch_offset = offset,
    det_ch_width = scale,
    beam_energy = beam_energy,
    emergence_angle = emergence_angle,
    sp_collection_time = sp_collection_time,
    background_vals=None,
    els_sample = els_sample,
    els_substrate = els_substrate,
    spectrum_lims = None,
    energy_range_keV = energy_range_keV,
    quantify = quantify,
    plot_signal = plot_signal,
    fit_tol = fit_tol,
    is_particle = is_particle,
    max_undetectable_w_fr = max_undetectable_w_fr,
    force_single_iteration = force_single_iteration,
    interrupt_fits_bad_spectra = interrupt_fits_bad_spectra,
    standards_dict = standards_dict,
    free_area_el_lines=free_area_el_lines,
    free_peak_shape_els=free_peak_shape_els,
    free_peak_shape_params=free_peak_shape_params,
    free_background_params=free_background_params,
    detector_model_overrides=detector_model_overrides,
    print_results = print_results,
    quant_verbose = True,
    fitting_verbose = True
    )
