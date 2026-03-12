"""
Compute spectral derivatives df/dTeff, df/dlogg, df/d[Fe/H], df/dvsini, df/dζ_RT
using Korg spectral synthesis at solar parameters with Hirano et al. (2011)
combined rotation+macroturbulence broadening from FormationTemps.jl.

Korg handles: atmosphere, line absorption, microturbulence, instrumental LSF.
broadening.jl handles: combined rotation + macroturbulence (Hirano kernel).
"""

import os
os.environ.setdefault("JULIA_NUM_THREADS", "auto")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from juliacall import Main as jl

jl.seval("using Korg")
jl.seval('include("../broadening.jl")')
print(f"Julia threads: {jl.seval('Threads.nthreads()')}")
Korg = jl.Korg
convolve_hirano = jl.convolve_hirano

# --- Configuration ---
WAVMIN, WAVMAX = 5160, 5210  # Angstrom, Mg b region
TEFF0 = 5777   # K (solar)
LOGG0 = 4.44   # dex
FEH0 = 0.0     # dex
VSINI0 = 2.0   # km/s (solar-like)
VMIC0 = 1.0    # km/s
ZETA0 = 4.0    # km/s, radial-tangential macroturbulence
R_VALUES = [100_000, 200_000]  # spectral resolving powers to compute

# Perturbation sizes for finite differences
DTEFF = 50     # K
DLOGG = 0.1    # dex
DFEH = 0.1     # dex
DVSINI = 0.5   # km/s
DZETA = 0.5    # km/s
DVMIC = 0.2    # km/s


def synth(teff, logg, feh, vsini, zeta, R, vmic=VMIC0):
    """Synthesize a spectrum with Korg + Hirano broadening.

    Korg synthesizes with vsini=0 (no internal rotation); the Hirano kernel
    applies the combined rotation+macroturbulence broadening.  Instrumental
    LSF (R) is applied by Korg.
    """
    wls, flux, _ = Korg.synth(
        Teff=teff, logg=logg, m_H=feh,
        vsini=0.0, vmic=vmic, R=R,
        wavelengths=(WAVMIN, WAVMAX),
    )
    wav = np.array(wls)
    flux = np.array(flux)

    # Hirano kernel expects m/s
    vsini_ms = vsini * 1e3
    zeta_ms = zeta * 1e3
    flux = np.array(convolve_hirano(wav, flux, vsini_ms, zeta_ms))
    return wav, flux


def compute_derivatives(R):
    """Compute centered finite-difference spectral derivatives."""
    print("Fiducial spectrum (solar)...")
    wav, f0 = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0, R)

    print("df/dTeff...")
    _, fp = synth(TEFF0 + DTEFF, LOGG0, FEH0, VSINI0, ZETA0, R)
    _, fm = synth(TEFF0 - DTEFF, LOGG0, FEH0, VSINI0, ZETA0, R)
    dfdT = (fp - fm) / (2 * DTEFF)

    print("df/dlogg...")
    _, fp = synth(TEFF0, LOGG0 + DLOGG, FEH0, VSINI0, ZETA0, R)
    _, fm = synth(TEFF0, LOGG0 - DLOGG, FEH0, VSINI0, ZETA0, R)
    dfdg = (fp - fm) / (2 * DLOGG)

    print("df/d[Fe/H]...")
    _, fp = synth(TEFF0, LOGG0, FEH0 + DFEH, VSINI0, ZETA0, R)
    _, fm = synth(TEFF0, LOGG0, FEH0 - DFEH, VSINI0, ZETA0, R)
    dfdZ = (fp - fm) / (2 * DFEH)

    print("df/dvsini...")
    _, fp = synth(TEFF0, LOGG0, FEH0, VSINI0 + DVSINI, ZETA0, R)
    _, fm = synth(TEFF0, LOGG0, FEH0, VSINI0 - DVSINI, ZETA0, R)
    dfdv = (fp - fm) / (2 * DVSINI)

    print("df/dzeta_RT...")
    _, fp = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0 + DZETA, R)
    _, fm = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0 - DZETA, R)
    dfdzeta = (fp - fm) / (2 * DZETA)

    print("df/dvmic...")
    _, fp = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0, R, vmic=VMIC0 + DVMIC)
    _, fm = synth(TEFF0, LOGG0, FEH0, VSINI0, ZETA0, R, vmic=VMIC0 - DVMIC)
    dfdvmic = (fp - fm) / (2 * DVMIC)

    return wav, f0, dfdT, dfdg, dfdZ, dfdv, dfdzeta, dfdvmic


def plot_derivatives(wav, f0, dfdT, dfdg, dfdZ, dfdv, dfdzeta, dfdvmic, R):
    """Plot the spectrum and its six partial derivatives."""
    fig, axes = plt.subplots(7, 1, figsize=(12, 14), sharex=True)
    fig.subplots_adjust(hspace=0.05)

    axes[0].plot(wav, f0, "k", lw=0.8)
    axes[0].set_ylabel("Normalized flux")
    axes[0].set_title(
        f"Korg + Hirano kernel (R={R:,}): "
        f"$T_{{\\rm eff}}$={TEFF0} K, "
        f"log g={LOGG0}, "
        f"[Fe/H]={FEH0}, "
        f"v sin i={VSINI0}, "
        f"$\\zeta_{{\\rm RT}}$={ZETA0}, "
        f"$\\xi$={VMIC0} km/s"
    )

    panels = [
        (dfdT * 100,     r"$\Delta f$ per 100 K"),
        (dfdg * 0.1,     r"$\Delta f$ per 0.1 dex ($\log g$)"),
        (dfdZ * 0.01,    r"$\Delta f$ per 0.01 dex ([Fe/H])"),
        (dfdv * 1.0,     r"$\Delta f$ per 1 km/s ($v\sin i$)"),
        (dfdzeta * 1.0,  r"$\Delta f$ per 1 km/s ($\zeta_{\rm RT}$)"),
        (dfdvmic * 0.1,  r"$\Delta f$ per 0.1 km/s ($\xi$)"),
    ]

    for ax, (deriv, ylabel) in zip(axes[1:], panels):
        ax.plot(wav, deriv, "k", lw=0.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.axhline(0, color="gray", ls="--", lw=0.5)

    axes[-1].set_xlabel(r"Wavelength ($\AA$)")

    Rk = R // 1000
    fname = f"../output/derivatives_R{Rk}k.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"Saved {fname}")
    plt.close(fig)


def plot_vsini_vs_zeta(wav, f0, dfdv, dfdzeta, R):
    """Compare vsini and zeta_RT derivatives, with a zoom panel on the right."""
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[3, 1], hspace=0.05, wspace=0.3,
                          height_ratios=[3, 2, 2])

    ax_spec  = fig.add_subplot(gs[0, 0])
    ax_deriv = fig.add_subplot(gs[1, 0], sharex=ax_spec)
    ax_diff  = fig.add_subplot(gs[2, 0], sharex=ax_spec)

    ax_spec_z  = fig.add_subplot(gs[0, 1])
    ax_deriv_z = fig.add_subplot(gs[1, 1], sharex=ax_spec_z)
    ax_diff_z  = fig.add_subplot(gs[2, 1], sharex=ax_spec_z)

    zoom = (wav >= 5195) & (wav <= 5200)
    diff = dfdv - dfdzeta

    title = (
        f"Korg + Hirano kernel (R={R:,}): "
        f"$T_{{\\rm eff}}$={TEFF0} K, "
        f"log g={LOGG0}, "
        f"[Fe/H]={FEH0}, "
        f"v sin i={VSINI0}, "
        f"$\\zeta_{{\\rm RT}}$={ZETA0} km/s"
    )

    for ax_s, ax_d, ax_df, w, f, dv, dz, d in [
        (ax_spec, ax_deriv, ax_diff, wav, f0, dfdv, dfdzeta, diff),
        (ax_spec_z, ax_deriv_z, ax_diff_z, wav[zoom], f0[zoom],
         dfdv[zoom], dfdzeta[zoom], diff[zoom]),
    ]:
        ax_s.plot(w, f, "k", lw=0.8)
        ax_s.set_ylabel("Normalized flux")

        ax_d.plot(w, dv * 1.0, "C0", lw=0.8,
                  label=r"$\partial f / \partial\, v\sin i$")
        ax_d.plot(w, dz * 1.0, "C3", lw=0.8,
                  label=r"$\partial f / \partial\, \zeta_{\rm RT}$")
        ax_d.axhline(0, color="gray", ls="--", lw=0.5)
        ax_d.set_ylabel(r"$\Delta f$ per 1 km/s")

        ax_df.plot(w, d * 1.0, "C4", lw=0.8)
        ax_df.axhline(0, color="gray", ls="--", lw=0.5)
        ax_df.set_xlabel(r"Wavelength ($\AA$)")

    ax_spec.set_title(title)
    ax_spec_z.set_title(r"Zoom: 5195–5200 $\AA$")
    ax_deriv.legend(fontsize=9)
    ax_diff.set_ylabel(r"Difference per 1 km/s" "\n"
                       r"$(\partial f/\partial\, v\sin i)"
                       r" - (\partial f/\partial\, \zeta_{\rm RT})$",
                       fontsize=8)

    plt.setp(ax_spec.get_xticklabels(), visible=False)
    plt.setp(ax_deriv.get_xticklabels(), visible=False)
    plt.setp(ax_spec_z.get_xticklabels(), visible=False)
    plt.setp(ax_deriv_z.get_xticklabels(), visible=False)

    Rk = R // 1000
    fname = f"../output/vsini_vs_zeta_R{Rk}k.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"Saved {fname}")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        r_values = [int(sys.argv[1])]
    else:
        r_values = R_VALUES
    for R in r_values:
        print(f"\n=== R = {R:,} ===")
        wav, f0, dfdT, dfdg, dfdZ, dfdv, dfdzeta, dfdvmic = compute_derivatives(R)
        plot_derivatives(wav, f0, dfdT, dfdg, dfdZ, dfdv, dfdzeta, dfdvmic, R)
        plot_vsini_vs_zeta(wav, f0, dfdv, dfdzeta, R)
