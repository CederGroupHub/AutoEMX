# Spectral Database Modifications

_Last updated: 2026-06-05_

## 1. Added Lines

**M5-O3 peaks (column BT):** Added energies for elements Z = 83 (Bi) through Z = 96. These had been set to zero but are clearly visible for Bi in the spectrum, so the values were included.

**La M-series lines:** Added energies for the M1-N3, M3-O1, M3-O4, and M3-O5 lines of La, as these are clearly present.

**Ll and Ln lines:** These lines were missing for Mg, Al, Si, and P; their values were added from the xraydb database. The Ll weight was set to 1 and the Ln weight kept at 0, consistent with NIST. This distinction has negligible practical effect, as the line energies are nearly identical.

## 2. Added or Adjusted Line Weights

**M2-N1 lines:** Assigned a weight of 0.0005 to the M2-N1 line of Rb, Sr, Y, and Zr, based on its presence in Kr and Nb. The peak is clearly visible in Y.

**Ca Lα lines:** Added weights for the Ca Lα1 and Lα2 lines, setting them equal to those of Sc, which works perfectly.

**Mζ1, Mζ2 lines:** Doubled the weights for Z = 75–83, as these were uncalibrated. More precise calibration would be desirable.

**Mg lines:** Quickly adjusted weights for Nb, Mo, Ag, Cd, and In, none of which were calibrated by NIST.

**Y, Nb (preliminary adjustments):** Adjusted the weight of the Y Ll line and the Nb Lβ1 line, both of which were off despite being calibrated. These changes were not subjected to rigorous testing.

## 3. Energy Shifts

**Mn:** Red-shifted the Kβ1 peak energy by 8.1 eV to match the measured spectra.

## 4. Code-Compatibility Adjustments

**Li, Be:** Modified the Kα1 line weight from 0 to 1 and the Kα2 weight vice versa, for compatibility with the code, which expects a Kα1 line to be present for all elements.
**Pr:** Modified the Mα1 line weight from 0.008 to 1 and the Mα2 weight vice versa, for compatibility with the code, which expects a Mα1 line to be the reference for M lines when present.

## 5. Recalibrated Weights
Recalibration = Modified original NIST calibrations
Recalibrated weights for Si, Bi, Pb, V, and In, along with the following:

| #  | Group     | Note                                                 |
|----|-----------|------------------------------------------------------|
| 21 | Sc Lα     | Recalibration                                        |
| 22 | Ti Lα     | Recalibration                                        |
| 25 | Mn Kβ     | Recalibration                                        |
| 26 | Fe Lα     | Recalibration                                        |
| 28 | Ni Lα     | Calibrated by NIST, but slightly overestimated     |
| 32 | Ge Lα     | Lb1 0.507 → 0.671: pure-Ge Lb1/La1 fitted with Lb1 free (60 spectra, 5 sessions, 15 kV) |
| 34 | Se Lα     | Calibrated by NIST, but slightly underestimated    |
| 56 | Ba Mζ     | Previously calibrated, but at half the actual signal |
| 57 | La Mζ     | Previously calibrated, but at 60% of the actual signal |
| 59 | Pr Lα     | Slight recalibration of Lb1 and Lb4 |
| 59 | Pr Mα     | Mz1+Mz2 = 3.397 (PrPO4 3.440, 15 spectra; Pr6O11 powder 3.355, 30 spectra), median per-spectrum geometry, C-corrected phosphate composition, Elam + effective absorption at k = 0.93 (22 Dec 2026), split kept: Mz1 3.710 → 3.2224, Mz2 0.201 → 0.1746 |
| 60 | Nd Lα     | Slight recalibration of Lb1, Lb4, Ll, Lb3             |
| 60 | Nd Mα     | Recalibration of M2N4, Mz1, Mz2             |
| 62 | Sm Mα     | Mz1+Mz2 = 2.226 (SmPO4, 30 spectra; Sm2O3 powder 2.365), Elam + effective absorption, split Mz2/Mz1 0.034 → 0.17; Mg 0.249 |
| 62 | Sm Lα     | Lb1 + Lb4 = 0.489 (SmPO4, 30 spectra), library split kept: Lb1 0.4351 → 0.4078, Lb4 0.0869 → 0.0814; Lb3 + Lb6 = 0.093 (same spectra), library split kept: Lb3 0.12669 → 0.0841, Lb6 0.014 → 0.0093 |
| 63 | Eu Mα     | Mz1+Mz2 = 1.68 (EuPO4 1.665, Eu2O3 1.692, Elam + effective absorption), split Mz2/Mz1 2.0 → 0.17 (as Tb–Er); Mg 0.202. 1.534 (median per-spectrum geometry, C-corrected EuPO4, 22 Dec 2026) was tried and rejected: it raised the quantification-fit chi2 of EuPO4 by 3.5 % (13/15 spectra worse) and Eu2O3 by 1.3 %, and Eu in Eu2O3 by 1 % |
| 63 | Eu Lα     | Lb1 + Lb4 = 0.540 (EuPO4, 15 spectra), library split kept: Lb1 0.460 → 0.4113, Lb4 0.144 → 0.1287; Lb3 + Lb6 = 0.099 (same spectra), library split kept: Lb3 0.0998 → 0.0824, Lb6 0.0199 → 0.0164 |
| 64 | Gd Mα     | Mz1+Mz2 = 1.265 (GdPO4, 15 spectra; Gd2O3 powder 1.325), Elam + effective absorption; Mg 0.147 |
| 64 | Gd Lα     | Lb1 + Lb4 = 0.534 (GdPO4, 15 spectra), library split kept: Lb1 0.496 → 0.4381, Lb4 0.109 → 0.0963; Lb3 + Lb6 = 0.103 (same spectra), library split kept: Lb3 0.0873 → 0.0773, Lb6 0.0287 → 0.0254 |
| 65 | Tb Mα     | Mz1+Mz2 = 1.153 (TbPO4 1.180, 10 spectra; Tb4O7 powder 1.126, 14 spectra), median per-spectrum geometry, C-corrected phosphate composition, Elam without effective factor (22 Dec 2026), split kept: Mz1 1.029 → 0.9854, Mz2 0.175 → 0.1676 (earlier 1.204); Mg 0.190 |
| 65 | Tb Lα     | Lb1 + Lb4 = 0.477 (TbPO4, 10 spectra), library split kept: Lb1 0.4410 → 0.3979, Lb4 0.0874 → 0.0789; Lb3 + Lb6 = 0.077 (same spectra), library split kept: Lb3 0.124 → 0.0694, Lb6 0.014 → 0.0078 |
| 67 | Ho Mα     | Mz1+Mz2 = 0.849 (HoPO4 0.849, 15 spectra; Ho2O3 powder 0.849, 14 spectra), median per-spectrum geometry, C-corrected phosphate composition, Elam + effective absorption at k = 1.46 (22 Dec 2026), split kept: Mz1 0.759 → 0.7257, Mz2 0.129 → 0.1233 (earlier 0.888); Mg 0.151 |
| 67 | Ho Lα     | Lb1 + Lb4 = 0.471 (HoPO4, 15 spectra), library split kept: Lb1 0.508 → 0.4125, Lb4 0.0722 → 0.0586; Lb3 + Lb6 = 0.092 (same spectra), library split kept: Lb3 0.106 → 0.0841, Lb6 0.0105 → 0.0083 |
| 68 | Er Lα     | Slight recalibration of Lb1, Lb4, Lb7, Lb10, Lb3, Lb6, Ll|
| 68 | Er Mα     | Recalibration of Mb, Mg, M2N4, Mz1, Mz2              |
| 69 | Tm Mα     | From TmPO4 (only Tm standard; Ma1, Mb, Mz1, Mz2, Mg, M2N1 free, 19 spectra, median per-spectrum geometry, Elam): Mb 0.803 → 1.196; Mz1+Mz2 0.366 → 0.436, split 6:1 as Er and Yb (Mz1 0.0845 → 0.374, Mz2 0.281 → 0.062; the two lines are 1 eV apart and fit only as a sum). Mg (0.118, 30% scatter) and M2N1 (0.041, 34%) kept |
| 70 | Yb Mα     | From Yb2O3 powder (Yb3+; Ma1, Mb, Mz1, Mz2, Mg, M2N1 free, 13 spectra): Mb 0.5944 → 0.7375, Mz1+Mz2 = 0.266 (split kept: Mz1 0.1765 → 0.2281, Mz2 0.0294 → 0.0380). Yb metal (Yb2+) gives Mb 0.546, Mz1+Mz2 0.217: Ma1 is weaker in Yb3+ (4f7/2 hole, resonant 3d→4f self-absorption at M5; Ma1/La1 corrected P/B of Yb2O3 is 0.71× the metal's), so these weights depend on valence; oxide chosen as real samples are Yb3+. Mg and M2N1 kept (oxide and metal agree within scatter). Henke absorption (Elam changes these by < 1%) |
| 70 | Yb Lα     | Lb1 + Lb4 = 0.386 (Yb metal, 30 spectra; Yb2O3 powder 0.434), library split kept: Lb1 0.4622 → 0.3193, Lb4 0.0959 → 0.0662; Lb3 + Lb6 = 0.071 (same spectra, 40% spread; powder 0.075), library split kept: Lb3 0.1279 → 0.0640, Lb6 0.014 → 0.0070 |
| 72 | Hf Mα + N | Mostly uncalibrated from NIST                       |
| 72 | Hf Lα     | Partially uncalibrated by NIST                      |
| 73 | Ta Mα + N | Mostly uncalibrated from NIST                       |
| 73 | Ta Lα     | Partially uncalibrated by NIST                      |
| 74 | W Lα      | Partially uncalibrated by NIST                      |