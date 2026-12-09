#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mass absorption coefficients.

Henke tables everywhere, except around the M4,5 edges of Pr-Ho (Z 59-67), where the Elam tables are used. For these
rare earths, the absorption of an element's own M lines above M5 (Ma, Mb) is further scaled by an effective factor.

Why Elam near the rare-earth M4,5 edges: Henke puts the whole M4,5 jump in one x6.3 step at M5, Elam splits it
(x1.36 at M5, x1.25 at M4), so the two differ by x2.5-5 just above M5, where the Ma and Mb lines sit. With Henke, the
fitted background falls below the data above M5 and the absorption-corrected peak weights of standards of the same
element with different chemistry (e.g. Eu2O3 vs EuPO4) disagree by 5-24 %. With Elam, the background fits better in
every standard tested.

Why an extra factor for the element's own M lines: Ma and Mb coincide with the 3d->4f absorption resonance at the
M5/M4 edges (white line; Fischer & Baun, J. Appl. Phys. 38 (1967) 4830), which no atomic table describes. They are
absorbed more than the continuum (0.93-1.96 x Elam), while the background and other elements' lines follow Elam.

How it was tested (December 2026): 22 standards of Pr, Nd, Sm, Eu, Gd, Tb, Ho, Er, Yb and Lu, each element with two
chemistries (oxide powders, phosphates, fluoride, garnet, metal), up to 20 spectra each, Ma1, Mz1, Mz2 and Mg free.
The factors were fitted so that all standards of an element give the same pure-element (Mz1+Mz2)/Ma1; after a refit
with them, the standards agree within 0.1-0.3 % (Gd 4.5 %, between two GdPO4 standards), and Gd3Ga5O12, left out of
the fit, lands within 0.4 %. Elam made Er and Yb fits worse, so Er onward keep Henke. Report: "Report_rare_earth_
absorption.pptx" (SEM EDX automation project folder).

Ge Lb1 gets an effective factor too (0.23 on Henke): it lies 1.3 eV above Ge's own L3 edge, so it straddles the edge
and is absorbed far less than the tabulated value above it. Tested (December 2026) on 60 spectra of Ge (5 sessions)
and 37 of GeO2 powder, La1 and Lb1 free: the measured GeO2/Ge Lb1/La1 ratio is 1.085 +- 0.033, against 1.45 with
Henke and 1.29 with Elam.

Created on Wed Jan 15 15:31:09 2025

@author: Andrea
"""

import functools
import os

import numpy as np
import pandas as pd
from pymatgen.core import Element
from scipy import constants


# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

### Import libraries
# Scattering factors from Henke database: https://henke.lbl.gov/optical_constants/asf.html
# Accessed: January 15th, 2025

# Directory of scattering factor files
xray_sf_dir = os.path.join(script_dir, 'Xray_scattering_factors')

# Elam values around the M4,5 edges of Pr-Ho (see the header of the file for the source)
ELAM_M45_FILE = os.path.join(script_dir, 'Elam_M45_edges.csv')
# Effective factors for the absorption of an element's own lines just above one of its edges (rare-earth Ma, Mb; Ge Lb1)
LINE_SELF_ABS_FILE = os.path.join(script_dir, 'line_self_absorption.csv')
# Width (eV) over which Elam blends into Henke at both ends of each Elam window, so that the coefficient is continuous
ELAM_BLEND_EV = 20.0


def _xray_wavelength_from_energy(energy_eV):
    # Convert energy from eV to Joules
    energy_J = energy_eV * constants.e  # 1 eV = 1.60218e-19 J

    # Calculate wavelength using the formula λ = hc / E
    wavelength_m = (constants.h * constants.c) / energy_J

    return wavelength_m


def _to_energy_array(energies):
    if isinstance(energies, list):
        return np.array(energies, dtype=float)
    elif isinstance(energies, (int, float)):
        return np.array([energies], dtype=float)
    elif isinstance(energies, np.ndarray):
        return np.atleast_1d(energies).astype(float)
    raise ValueError("energies must be float, int or np.array")


def _to_element(element):
    if isinstance(element, str):
        return Element(element)
    elif isinstance(element, int):
        return Element.from_Z(element)
    elif isinstance(element, Element):
        return element
    raise ValueError(f"You entered el={element}. The value of 'el' must be the element abbreviation or its atomic number")


@functools.lru_cache(maxsize=None)
def _henke_f2_table(symbol):
    el_sf_dir = os.path.join(xray_sf_dir, symbol.lower() + '.nff')
    data = np.loadtxt(el_sf_dir, delimiter='\t', skiprows=1, usecols=[0, 1, 2])
    df = pd.DataFrame(data, columns=('E(eV)', 'f1', 'f2'))
    df.replace(-9999., np.nan, inplace=True)  # Replace missing data with np.nan
    return df['E(eV)'].values, df['f2'].values


def _henke_mu(el_obj, energies_keV):
    """Henke mass absorption coefficient (cm²/g) at energies in keV, always as an array."""
    energies = energies_keV * 1000  # Convert to eV
    energy_values, f2_values = _henke_f2_table(el_obj.symbol)
    f2_interp = np.interp(energies, energy_values, f2_values)

    # Calculate mass absorption coefficient from f2
    # https://gisaxs.com/index.php/Absorption_length#:~:text=The%20absorption%20length%20arises%20from,displaystyle%20%5Cmu%20/%5Crho%20%7D%20.
    atomic_mass = el_obj.atomic_mass  # in amu
    e_r = constants.physical_constants['classical electron radius'][0]
    Na = constants.Avogadro
    xray_lambda = _xray_wavelength_from_energy(energies)
    return Na * 2 * f2_interp * e_r * xray_lambda / atomic_mass * 10**4  # convert from m^2 to cm^2


@functools.lru_cache(maxsize=None)
def _elam_m45_tables():
    """{symbol: (energies_eV, mu_cm2_g)} from Elam_M45_edges.csv."""
    df = pd.read_csv(ELAM_M45_FILE, comment='#')
    return {el: (g['energy_eV'].values, g['mu_cm2_g'].values) for el, g in df.groupby('element')}


@functools.lru_cache(maxsize=None)
def _line_self_abs_table():
    """{symbol: (factor, start_eV, full_until_eV, end_eV)} from line_self_absorption.csv."""
    df = pd.read_csv(LINE_SELF_ABS_FILE, comment='#')
    return {r.element: (float(r.factor), float(r.start_eV), float(r.full_until_eV), float(r.end_eV))
            for r in df.itertuples()}


def _blend_weight(E_eV, lo, hi):
    """Weight of Elam vs Henke: 1 inside the window, linear to 0 over ELAM_BLEND_EV at both ends, 0 outside."""
    return np.clip((E_eV - lo) / ELAM_BLEND_EV, 0, 1) * np.clip((hi - E_eV) / ELAM_BLEND_EV, 0, 1)


def line_self_absorption_factor(element, energies):
    '''
    Factor on the mass absorption coefficient of an element for its own lines just above one of its edges.

    Rare earths (Pr-Ho): Ma and Mb sit on the 3d->4f absorption resonance at the M5/M4 edges, which is not in any
    atomic table (factor on Elam). Ge: Lb1 straddles the L3 edge (factor on Henke). The factors were fitted on
    standards of two chemistries per element (see line_self_absorption.csv and the module docstring). Each applies in
    full from start_eV to full_until_eV, then tapers linearly to 1 at end_eV; it is 1 outside, and for elements not
    in the file.

    Parameters
    ----------
    element : str, int or pymatgen Element
        Absorbing element, which is also the element emitting the line.
    energies : float, list or numpy.array
        Line energies in keV.

    Returns
    -------
    numpy.array
        Factor at each energy.
    '''
    el_obj = _to_element(element)
    E = _to_energy_array(energies) * 1000
    fac = np.ones_like(E)
    entry = _line_self_abs_table().get(el_obj.symbol)
    if entry is None:
        return fac
    sc, lo, a, hi = entry
    taper = sc + (1 - sc) * (E - a) / max(hi - a, 1e-6)
    return np.where(E < lo, 1.0, np.where(E <= a, sc, np.where(E <= hi, taper, 1.0)))


def henke_mass_absorption_coeff(element, energies):
    '''
    Mass absorption coefficient (cm²/g) of an element from the Henke tables only, at energies in keV.
    Calculated from the atomic scattering factors f2 (https://henke.lbl.gov/optical_constants/asf.html).
    Always returns an array.
    '''
    return _henke_mu(_to_element(element), _to_energy_array(energies))


# Returns dictionary of xray lines with their energy (in keV) and weights for element el
def xray_mass_absorption_coeff(element, energies, self_absorption=False):
    '''
    Returns mass absorption coefficient of element at given energies.

    Calculated from atomic form factors from Henke database (https://henke.lbl.gov/optical_constants/asf.html),
    except around the M4,5 edges of Pr-Ho (Z 59-67), where the Elam values are used (W.T. Elam, B.D. Ravel,
    J.R. Sieber, Radiat. Phys. Chem. 63 (2002) 121; stored in Elam_M45_edges.csv), blended into Henke over 20 eV at
    both ends of each window. See the module docstring for why and how this was tested.

    Parameters
    ----------
    el : str or int
        The element symbol (e.g., 'O' for oxygen) or atomic number (e.g., 8 for oxygen).

    energy : float, list, or numpy.array
        The X-ray energy values in keV at which to compute the mass absorption coefficient.
        The energy can be provided as a single value (float), a list of energies,
        or a numpy array. All input energies will be converted into a numpy array
        for consistent processing.

    self_absorption : bool, optional
        True when the energies are those of lines emitted by `element` itself (absorption of an element's own lines):
        the effective factor of line_self_absorption_factor is then applied (rare-earth Ma, Mb; Ge Lb1). Use False
        (default) for the continuum and for other elements' lines.

    Returns
    -------
    mass_abs : numpy.array
        The mass absorption coefficient (in cm²/g) at the provided energies.
        The result is computed using the interpolation of atomic scattering factors
        (`f2`) for the given energies and based on the atomic form factor data.
        A single value is returned if a single energy is given.
    '''
    el_obj = _to_element(element)
    energies = _to_energy_array(energies)
    mass_abs = _henke_mu(el_obj, energies)

    elam = _elam_m45_tables().get(el_obj.symbol)
    if elam is not None:
        E_eV = energies * 1000
        e_tab, mu_tab = elam
        w = _blend_weight(E_eV, e_tab[0], e_tab[-1])
        if np.any(w > 0):
            mu_elam = np.interp(E_eV, e_tab, mu_tab)
            in_win = w > 0
            # Geometric blend: continuous, and equal to Elam (w = 1) inside the window
            mass_abs = mass_abs.copy()
            mass_abs[in_win] = mass_abs[in_win] ** (1 - w[in_win]) * mu_elam[in_win] ** w[in_win]
    if self_absorption:
        mass_abs = mass_abs * line_self_absorption_factor(el_obj, energies)

    # If the input was a single value, return a single value
    if energies.size == 1:
        mass_abs = mass_abs[0]  # Return the single value

    return mass_abs
