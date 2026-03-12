"""Broadening kernels for stellar spectra.

Implements the combined rotation + macroturbulence kernel from
Hirano et al. (2011), Appendix B, Formula B12. Adapted from
petigura/specmatch-syn (smsyn/kernels.py).
"""

import numpy as np
from numpy import fft
from scipy.special import jn
from scipy import integrate


def rotmacro_ft(sigma, xi, vsini, u1=0.43, u2=0.31, intres=100):
    """Fourier transform of the combined rotation+macroturbulence kernel.

    Hirano et al. (2011), Formula B12.

    Args:
        sigma: velocity frequency array (s/km)
        xi: radial/tangential macroturbulence (km/s)
        vsini: projected rotational velocity (km/s)
        u1: first quadratic limb-darkening coefficient
        u2: second quadratic limb-darkening coefficient
        intres: number of integration points over the stellar disk

    Returns:
        Fourier transform of the rot-macro profile evaluated at sigma
    """
    tarr = np.outer(np.ones(sigma.shape[0]), np.linspace(0, 1, intres))
    tarr = tarr.transpose()

    t1 = (
        (1 - u1 * (1 - np.sqrt(1 - tarr**2))
         - u2 * (1 - np.sqrt(1 - tarr**2))**2)
        / (1 - u1 / 3 - u2 / 6)
    )
    t2 = (
        (np.exp(-np.pi**2 * xi**2 * sigma**2 * (1 - tarr**2))
         + np.exp(-np.pi**2 * xi**2 * sigma**2 * tarr**2))
        * jn(0, 2 * np.pi * sigma * vsini * tarr) * tarr
    )

    m = t1 * t2
    kernel_ft = integrate.trapezoid(
        m, dx=np.mean(tarr[1:] - tarr[0:-1]), axis=0
    )
    return kernel_ft


def rotmacro(n, dv, xi, vsini, **kwargs):
    """Combined rotation+macroturbulence broadening kernel in velocity space.

    Args:
        n: number of points in the kernel (should be odd)
        dv: velocity spacing between points (km/s)
        xi: macroturbulence (km/s)
        vsini: projected rotational velocity (km/s)
        **kwargs: passed to rotmacro_ft

    Returns:
        varr: velocity array (km/s)
        kernel: normalized broadening kernel
    """
    nind = (n + 1) // 2
    vmax = dv * nind
    varr = np.linspace(-vmax, vmax, n)

    sigarr = fft.fftfreq(n, d=dv)
    sigarr = sigarr[:nind]
    kernel_ft = rotmacro_ft(sigarr, xi, vsini, **kwargs)
    kernel_ft = np.hstack([kernel_ft, kernel_ft[1:][::-1]])
    kernel = fft.ifft(kernel_ft)
    kernel = fft.fftshift(kernel)
    kernel = kernel.real
    kernel = kernel / np.sum(kernel)
    return varr, kernel


def broaden(wav, flux, vsini, xi, n=151):
    """Apply combined rotation+macroturbulence broadening to a spectrum.

    Args:
        wav: wavelength array (Angstrom), assumed uniform in log-lambda
        flux: flux array
        vsini: projected rotational velocity (km/s)
        xi: macroturbulence (km/s)
        n: number of kernel points

    Returns:
        broadened flux array
    """
    import scipy.ndimage as nd

    c_km = 2.9979246e5
    dv = np.median(np.diff(wav) / wav[:-1]) * c_km
    _, kernel = rotmacro(n, dv, xi, vsini)
    return nd.convolve1d(flux, kernel)
