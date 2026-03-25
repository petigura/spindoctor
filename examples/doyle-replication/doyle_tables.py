"""
Reference data from Doyle et al. (2014, MNRAS, 444, 3592).

Doyle Line List (Table 1): 20 well-separated spectral lines used for vmac fitting.
Stellar Parameters (Table 3 subset): 5 representative stars spanning Teff 5290--6264 K.
"""

import numpy as np

# --- Doyle Table 1: spectral lines used for vmac fitting ---
# Columns: wavelength_air (Å), species, excitation_potential (eV), log_gf
DOYLE_LINES = [
    (5238.964, "Cr I",  2.709, -1.305),
    (5295.780, "Ti I",  1.067, -1.633),
    (5402.774, "Y II",  1.839, -0.510),
    (5418.751, "Ti II", 1.582, -2.110),
    (5425.257, "Fe II", 3.199, -3.220),
    (5538.517, "Fe I",  4.218, -3.244),
    (5576.090, "Fe I",  3.430, -1.000),
    (5651.470, "Fe I",  4.473, -2.000),
    (5867.563, "Ca I",  2.933, -1.570),
    (6111.066, "Ni I",  4.088, -0.870),
    (6151.617, "Fe I",  2.176, -3.299),
    (6200.319, "Fe I",  2.609, -2.437),
    (6204.600, "Ni I",  4.088, -1.100),
    (6223.980, "Ni I",  4.105, -0.910),
    (6252.554, "Fe I",  2.404, -1.687),
    (6258.104, "Ti I",  1.443, -0.355),
    (6378.247, "Ni I",  4.154, -0.830),
    (6772.313, "Ni I",  3.658, -0.980),
    (6810.257, "Fe I",  4.607, -0.986),
    (6857.249, "Fe I",  4.076, -2.150),
]

LINE_WINDOW_HALF_WIDTH = 3.0  # Å, each fitting window is ±3 Å around the line

# Structured array for convenience
DOYLE_LINES_DTYPE = np.dtype([
    ("wav_air", float), ("species", "U8"),
    ("chi", float), ("loggf", float),
])
DOYLE_LINES_ARR = np.array(
    [(w, s, c, g) for w, s, c, g in DOYLE_LINES],
    dtype=DOYLE_LINES_DTYPE,
)


# --- Doyle Table 3 (subset): stellar parameters ---
# Columns: id, Teff (K), logg (dex), vmic (km/s), vsini (km/s), vmac (km/s), feh (dex)
# Errors from Bruntt et al. (2012): Teff ±60 K, logg ±0.03, vmic ±0.05 km/s
STARS = [
    {"id": "Sun",         "teff": 5777, "teff_err": 1.0, "logg": 4.44, "vmic": 1.00, "vsini": 1.90, "vsini_err": 0.10, "vmac": 3.21, "feh": 0.0},
    {"id": "KIC7970740",  "teff": 5290, "teff_err": 60.0, "logg": 4.58, "vmic": 0.68, "vsini": 0.70, "vsini_err": 0.20, "vmac": 2.50, "feh": 0.0},
    {"id": "KIC4914923",  "teff": 5905, "teff_err": 60.0, "logg": 4.21, "vmic": 1.19, "vsini": 2.46, "vsini_err": 0.39, "vmac": 4.13, "feh": 0.0},
    {"id": "KIC6106415",  "teff": 5990, "teff_err": 60.0, "logg": 4.31, "vmic": 1.15, "vsini": 3.66, "vsini_err": 0.14, "vmac": 4.14, "feh": 0.0},
    {"id": "KIC1435467",  "teff": 6264, "teff_err": 60.0, "logg": 4.09, "vmic": 1.45, "vsini": 10.58, "vsini_err": 0.70, "vmac": 5.61, "feh": 0.0},
]


def vmic_bruntt2012(teff_k: float, logg_dex: float) -> float:
    """
    Microturbulence (km/s) from Bruntt et al. (2012, MNRAS 423, 122), equation (2).

    Valid for roughly 5300--6900 K on the main sequence and cooler subgiants in their
    Fig. 3; extrapolation is unvalidated.
    """
    dt = float(teff_k) - 5700.0
    return (
        1.095
        + 5.44e-4 * dt
        + 2.56e-7 * dt * dt
        - 0.378 * (float(logg_dex) - 4.0)
    )
