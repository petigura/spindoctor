"""
Plot spectral derivatives computed entirely via ForwardDiff autodiff
(Korg + Hirano broadening pipeline).

Reads derivatives_autodiff.npz produced by compute_jacobian.jl.
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

# --- Configuration (must match compute_jacobian.jl) ---
TEFF0 = 5777
LOGG0 = 4.44
FEH0 = 0.0
VMIC0 = 1.0
VSINI0 = 2.0
ZETA0 = 4.0
R = 100_000

# --- Load autodiff results ---
d = np.load("../output/derivatives_autodiff.npz")
wav       = d["wav"]
f0        = d["flux"]
dfdTeff   = d["dfdTeff"]
dfdlogg   = d["dfdlogg"]
dfdMH     = d["dfdMH"]
dfdvmic   = d["dfdvmic"]
dfdvsini  = d["dfdvsini"]
dfdzeta   = d["dfdzeta"]


def plot_all_derivatives():
    fig, axes = plt.subplots(7, 1, figsize=(12, 14), sharex=True)
    fig.subplots_adjust(hspace=0.05)

    axes[0].plot(wav, f0, "k", lw=0.8)
    axes[0].set_ylabel("Normalized flux")
    axes[0].set_title(
        f"Autodiff derivatives (R={R:,}): "
        f"$T_{{\\rm eff}}$={TEFF0} K, "
        f"log g={LOGG0}, "
        f"[Fe/H]={FEH0}, "
        f"v sin i={VSINI0}, "
        f"$\\zeta_{{\\rm RT}}$={ZETA0}, "
        f"$\\xi$={VMIC0} km/s"
    )

    panels = [
        (dfdTeff * 100,    r"$\Delta f$ per 100 K", "autodiff"),
        (dfdlogg * 0.1,    r"$\Delta f$ per 0.1 dex ($\log g$)", "autodiff"),
        (dfdMH * 0.01,     r"$\Delta f$ per 0.01 dex ([Fe/H])", "autodiff"),
        (dfdvsini * 1.0,   r"$\Delta f$ per 1 km/s ($v\sin i$)", "autodiff"),
        (dfdzeta * 1.0,    r"$\Delta f$ per 1 km/s ($\zeta_{\rm RT}$)", "autodiff"),
        (dfdvmic * 0.1,    r"$\Delta f$ per 0.1 km/s ($\xi$)", "autodiff"),
    ]

    for ax, (deriv, ylabel, method) in zip(axes[1:], panels):
        ax.plot(wav, deriv, "k", lw=0.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.axhline(0, color="gray", ls="--", lw=0.5)
        ax.annotate(method, xy=(1, 1), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7, color="C0" if method == "autodiff" else "C3",
                    fontweight="bold")

    axes[-1].set_xlabel(r"Wavelength ($\AA$)")

    fig.savefig("../output/derivatives_autodiff.png", dpi=150, bbox_inches="tight")
    print("Saved derivatives_autodiff.png")
    plt.close(fig)


def plot_vsini_vs_zeta():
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
    diff = dfdvsini - dfdzeta

    title = (
        f"Autodiff + Hirano kernel (R={R:,}): "
        f"$T_{{\\rm eff}}$={TEFF0} K, "
        f"log g={LOGG0}, "
        f"[Fe/H]={FEH0}, "
        f"v sin i={VSINI0}, "
        f"$\\zeta_{{\\rm RT}}$={ZETA0} km/s"
    )

    for ax_s, ax_d, ax_df, w, fl, dv, dz, dd in [
        (ax_spec, ax_deriv, ax_diff, wav, f0, dfdvsini, dfdzeta, diff),
        (ax_spec_z, ax_deriv_z, ax_diff_z, wav[zoom], f0[zoom],
         dfdvsini[zoom], dfdzeta[zoom], diff[zoom]),
    ]:
        ax_s.plot(w, fl, "k", lw=0.8)
        ax_s.set_ylabel("Normalized flux")

        ax_d.plot(w, dv * 1.0, "C0", lw=0.8,
                  label=r"$\partial f / \partial\, v\sin i$")
        ax_d.plot(w, dz * 1.0, "C3", lw=0.8,
                  label=r"$\partial f / \partial\, \zeta_{\rm RT}$")
        ax_d.axhline(0, color="gray", ls="--", lw=0.5)
        ax_d.set_ylabel(r"$\Delta f$ per 1 km/s")

        ax_df.plot(w, dd * 1.0, "C4", lw=0.8)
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

    fig.savefig("../output/vsini_vs_zeta_autodiff.png", dpi=150, bbox_inches="tight")
    print("Saved vsini_vs_zeta_autodiff.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_all_derivatives()
    plot_vsini_vs_zeta()
