#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers to write per-spectrum pointer files with optional vendor template patching."""

import os
import traceback
from typing import List, Optional, Sequence


def load_vendor_msa_template_lines(sample_result_dir: str, template_filename: str) -> Optional[List[str]]:
    """Load vendor-exported MSA template lines from sample root when available."""
    template_path = os.path.join(sample_result_dir, template_filename)
    if not os.path.exists(template_path):
        return None

    try:
        with open(template_path, "r", encoding="utf-8") as f:
            return f.readlines()
    except Exception:
        traceback.print_exc()
        return None


def _replace_msa_header_value(line: str, value: str) -> str:
    """Replace value in a '#KEY: value' MSA header line while preserving the original key."""
    if ":" not in line:
        return line if line.endswith("\n") else line + "\n"
    prefix = line.split(":", maxsplit=1)[0]
    return f"{prefix}: {value}\n"


# Header keywords of the vendor template that describe the acquisition of the template spectrum only: not copied to
# the spectra written from it (each spectrum's own date and time are unknown)
_TEMPLATE_KEYS_NOT_COPIED = {"DATE", "TIME"}


def _header_line(key: str, value: str) -> str:
    """EMSA header line '#KEY        : value' (keys padded to 12 characters, as in EMSA files)."""
    return f"#{key:<12}: {value}\n"


def _write_minimal_spectrum_pointer_file(
    pointer_path: str,
    spectrum_vals: Sequence[float],
    *,
    xperchan: float,
    offset: float,
    live_time: Optional[float] = None,
    real_time: Optional[float] = None,
    beam_energy_keV: Optional[float] = None,
    emergence_angle: Optional[float] = None,
) -> None:
    """Write an EMSA spectrum file with only the header values that are known: those given, never assumed ones."""
    os.makedirs(os.path.dirname(pointer_path), exist_ok=True)
    n_points = len(spectrum_vals)
    if n_points == 0:
        raise ValueError("Cannot write an empty spectrum pointer file")

    lines = [
        _header_line("FORMAT", "EMSA/MAS Spectral Data File"),
        _header_line("VERSION", "1.0"),
        _header_line("TITLE", "EDS Spectrum"),
        _header_line("NPOINTS", str(n_points)),
        _header_line("NCOLUMNS", "1"),
        _header_line("XUNITS", "eV"),
        _header_line("YUNITS", "Counts"),
        _header_line("DATATYPE", "Y"),
        _header_line("OFFSET", f"{float(offset):.3f}"),
        _header_line("XPERCHAN", f"{float(xperchan):.3f}"),
        _header_line("XLABEL", "Energy"),
        _header_line("YLABEL", "Counts"),
        _header_line("SIGNALTYPE", "EDS"),
    ]
    if beam_energy_keV is not None:
        lines.append(_header_line("BEAMKV   -kV", f"{float(beam_energy_keV):.3f}"))
    if emergence_angle is not None:
        lines.append(_header_line("ELEVANGLE-dg", f"{float(emergence_angle):.1f}"))
    if live_time is not None:
        lines.append(_header_line("LIVETIME  -s", f"{float(live_time):.8f}"))
    if real_time is not None:
        lines.append(_header_line("REALTIME  -s", f"{float(real_time):.8f}"))
    lines.append(_header_line("SPECTRUM", "Spectral Data Starts Here"))
    lines.extend(f"{float(count):.1f}\n" for count in spectrum_vals)
    lines.append(_header_line("ENDOFDATA", ""))
    with open(pointer_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def write_spectrum_pointer_file(
    pointer_path: str,
    spectrum_vals: Sequence[float],
    *,
    xperchan: float,
    offset: float,
    sample_result_dir: Optional[str] = None,
    template_filename: str = "EM_metadata.msa",
    live_time: Optional[float] = None,
    real_time: Optional[float] = None,
    beam_energy_keV: Optional[float] = None,
    emergence_angle: Optional[float] = None,
) -> None:
    """
    Write a spectrum file (.msa) that AutoEMX has the counts of, but that the microscope software did not save.

    With the vendor template ``template_filename`` (a spectrum file exported by the microscope software) in
    ``sample_result_dir``, the header of the template is kept, except its date and time, which are those of the
    template spectrum; the channel count, calibration, live and real time, beam energy and emergence angle are
    replaced by the values given. Without the template, only the values given are written.

    Parameters
    ----------
    xperchan, offset : float
        Energy width of a channel and energy of the first channel, in eV.
    beam_energy_keV : float, optional
        Beam energy, in keV.
    emergence_angle : float, optional
        X-ray emergence (take-off) angle, in degrees (EMSA keyword ELEVANGLE).
    live_time, real_time : float, optional
        Live and real acquisition times, in s.
    """
    if xperchan is None or offset is None:
        raise ValueError(f"Cannot write '{pointer_path}': the detector calibration (xperchan, offset) is unknown")
    template_lines = None
    if sample_result_dir is not None and template_filename:
        template_lines = load_vendor_msa_template_lines(sample_result_dir, template_filename)
    minimal_kwargs = dict(
        xperchan=xperchan, offset=offset, live_time=live_time, real_time=real_time,
        beam_energy_keV=beam_energy_keV, emergence_angle=emergence_angle,
    )
    if not template_lines:
        _write_minimal_spectrum_pointer_file(pointer_path, spectrum_vals, **minimal_kwargs)
        return

    os.makedirs(os.path.dirname(pointer_path), exist_ok=True)
    n_points = len(spectrum_vals)
    if n_points == 0:
        raise ValueError("Cannot write an empty spectrum pointer file")

    replacements = {
        "NPOINTS": str(n_points),
        "OFFSET": f"{float(offset):.3f}",
        "XPERCHAN": f"{float(xperchan):.3f}",
        "LIVETIME": None if live_time is None else f"{float(live_time):.8f}",
        "REALTIME": None if real_time is None else f"{float(real_time):.8f}",
        "BEAMKV": None if beam_energy_keV is None else f"{float(beam_energy_keV):.3f}",
        "ELEVANGLE": None if emergence_angle is None else f"{float(emergence_angle):.1f}",
    }

    output_lines: List[str] = []
    spectrum_section_replaced = False
    preserving_tail = False

    for raw_line in template_lines:
        line = raw_line if raw_line.endswith("\n") else raw_line + "\n"
        stripped = line.strip()
        upper = stripped.upper()

        if not spectrum_section_replaced and upper.startswith("#SPECTRUM"):
            output_lines.append(line)
            for count in spectrum_vals:
                output_lines.append(f"{float(count):.1f}\n")
            spectrum_section_replaced = True
            continue

        if spectrum_section_replaced and not preserving_tail:
            # Skip only the original spectrum data rows. Once the template reaches
            # its post-spectrum footer/header content, preserve the remainder verbatim.
            if stripped.startswith("#"):
                output_lines.append(line)
                preserving_tail = True
            continue

        if preserving_tail:
            output_lines.append(line)
            continue

        if stripped.startswith("#") and not stripped.startswith("##") and ":" in stripped:
            # Keyword without its unit suffix, e.g. 'BEAMKV   -kV' -> 'BEAMKV'
            key = stripped[1:].split(":", maxsplit=1)[0].split("-", maxsplit=1)[0]
            key_norm = key.replace("_", "").replace(" ", "").upper()
            if key_norm in _TEMPLATE_KEYS_NOT_COPIED:
                continue
            if replacements.get(key_norm) is not None:
                output_lines.append(_replace_msa_header_value(line, replacements[key_norm]))
                continue

        output_lines.append(line)

    if not spectrum_section_replaced:  # template without spectrum data
        _write_minimal_spectrum_pointer_file(pointer_path, spectrum_vals, **minimal_kwargs)
        return

    with open(pointer_path, "w", encoding="utf-8") as f:
        f.writelines(output_lines)
