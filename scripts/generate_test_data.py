"""
Generate a simulated solar spectrum with Poisson noise at a given S/N.

Noise model: for a normalized spectrum with continuum flux ~1, S/N in the
continuum sets the total photon count N_cont = SNR^2.  At each pixel with
true flux f, the photon count is N_cont * f, so the 1-sigma uncertainty on
the normalized flux is  sigma(f) = sqrt(f) / SNR.  This gives 1% errors in
the continuum and larger *fractional* errors in line cores.
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from juliacall import Main as jl

jl.seval("using Korg")
jl.seval('include("../broadening.jl")')
Korg = jl.Korg
convolve_hirano = jl.convolve_hirano

WAVMIN, WAVMAX = 5160, 5210
TEFF0 = 5777
LOGG0 = 4.44
FEH0 = 0.0
VSINI0 = 2.0
VMIC0 = 1.0
ZETA0 = 4.0
R = 100_000
SNR = 100


def synth(teff, logg, feh, vsini, zeta, R, vmic=VMIC0):
    """Synthesize a spectrum with Korg + Hirano broadening."""
    wls, flux, _ = Korg.synth(
        Teff=teff, logg=logg, m_H=feh,
        vsini=0.0, vmic=vmic, R=R,
        wavelengths=(WAVMIN, WAVMAX),
    )
    wav = np.array(wls)
    flux = np.array(flux)
    vsini_ms = vsini * 1e3
    zeta_ms = zeta * 1e3
    flux = np.array(convolve_hirano(wav, flux, vsini_ms, zeta_ms))
    return wav, flux


def add_poisson_noise(flux, snr, rng=None):
    """Add Poisson-like noise to a normalized spectrum.

    Parameters
    ----------
    flux : array
        True (noiseless) normalized flux.
    snr : float
        Signal-to-noise ratio per pixel in the continuum (flux=1).
    rng : numpy.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    flux_noisy : array
        Flux with noise added.
    flux_err : array
        1-sigma uncertainty at each pixel.
    """
    if rng is None:
        rng = np.random.default_rng()
    flux_clipped = np.clip(flux, 1e-6, None)
    flux_err = np.sqrt(flux_clipped) / snr
    flux_noisy = flux + rng.normal(0, flux_err)
    return flux_noisy, flux_err


def main():
    print(f"Synthesizing solar spectrum at R={R:,} ...")
    wav, flux_true = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0, R)

    rng = np.random.default_rng(seed=42)
    flux_noisy, flux_err = add_poisson_noise(flux_true, SNR, rng=rng)

    outfile = f"../output/solar_test_snr{SNR}_R{R // 1000}k.npz"
    np.savez(
        outfile,
        wav=wav, flux_true=flux_true, flux_noisy=flux_noisy, flux_err=flux_err,
        teff=TEFF0, logg=LOGG0, feh=FEH0, vsini=VSINI0, zeta=ZETA0,
        vmic=VMIC0, R=R, snr=SNR,
    )
    print(f"Saved {outfile}")

    # --- Diagnostic plot ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    ax = axes[0]
    ax.plot(wav, flux_noisy, "k", lw=0.4, alpha=0.6, label="Noisy")
    ax.plot(wav, flux_true, "C3", lw=0.8, label="True")
    ax.set_ylabel("Normalized flux")
    ax.legend(fontsize=9)
    ax.set_title(
        f"Solar test spectrum: S/N={SNR} in continuum, R={R:,}\n"
        f"$T_{{\\rm eff}}$={TEFF0} K, log g={LOGG0}, "
        f"[Fe/H]={FEH0}, v sin i={VSINI0} km/s, "
        f"$\\zeta_{{\\rm RT}}$={ZETA0} km/s"
    )

    ax = axes[1]
    residual = flux_noisy - flux_true
    ax.plot(wav, residual, "k", lw=0.4)
    ax.fill_between(wav, -flux_err, flux_err, color="C0", alpha=0.3,
                     label=r"$\pm 1\sigma$")
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.set_ylabel("Residual (noisy - true)")
    ax.legend(fontsize=9)

    ax = axes[2]
    ax.plot(wav, 100 * flux_err / np.clip(flux_true, 1e-6, None),
            "k", lw=0.8)
    ax.set_ylabel("Fractional error (%)")
    ax.set_xlabel(r"Wavelength ($\AA$)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.5, label="1% (continuum)")
    ax.legend(fontsize=9)

    figname = f"../output/solar_test_snr{SNR}_R{R // 1000}k.png"
    fig.savefig(figname, dpi=150, bbox_inches="tight")
    print(f"Saved {figname}")
    plt.close(fig)


if __name__ == "__main__":
    main()
