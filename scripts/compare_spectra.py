"""
Compare the solar spectrum to a star with different vsini,
at two resolving powers: R=100,000 and R=Inf.

Solar:    Teff=5777, logg=4.44, [Fe/H]=0.0, vsini=2.0 km/s
Perturbed: same but vsini=1.5 km/s
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from juliacall import Main as jl

jl.seval("using Korg")
Korg = jl.Korg

WAVMIN, WAVMAX = 5160, 5210

SOLAR = dict(Teff=5777, logg=4.44, m_H=0.0, vsini=2.0)
PERTURBED = dict(Teff=5777, logg=4.44, m_H=0.0, vsini=1.5)

RESOLUTIONS = [
    (None,    "R = $\\infty$ (no LSF)", "../output/compare_spectra_Rinf.png"),
    (200_000, "R = 200,000", "../output/compare_spectra_R200k.png"),
    (100_000, "R = 100,000", "../output/compare_spectra_R100k.png"),
]


def synth(R=None, **params):
    kw = dict(**params, wavelengths=(WAVMIN, WAVMAX))
    if R is not None:
        kw["R"] = R
    wls, flux, _ = Korg.synth(**kw)
    return np.array(wls), np.array(flux)


def make_plot(wav, f_sol, f_per, R_label, outfile):
    residual = f_per - f_sol

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 2]})
    fig.subplots_adjust(hspace=0.05)

    sol_label = (
        f"Solar: $T_{{\\rm eff}}$={SOLAR['Teff']}, "
        f"log g={SOLAR['logg']}, "
        f"[Fe/H]={SOLAR['m_H']}, "
        f"v sin i={SOLAR['vsini']}"
    )
    per_label = (
        f"Perturbed: $T_{{\\rm eff}}$={PERTURBED['Teff']}, "
        f"log g={PERTURBED['logg']}, "
        f"[Fe/H]={PERTURBED['m_H']}, "
        f"v sin i={PERTURBED['vsini']}"
    )

    axes[0].plot(wav, f_sol, "C0", lw=0.8, label=sol_label)
    axes[0].plot(wav, f_per, "C3", lw=0.8, label=per_label)
    axes[0].set_ylabel("Normalized flux")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].set_title(R_label)

    axes[1].plot(wav, f_sol, "C0", lw=0.8, alpha=0.5)
    axes[1].plot(wav, f_per, "C3", lw=0.8, alpha=0.5)
    axes[1].set_ylabel("Normalized flux (zoom)")
    axes[1].set_ylim(0.55, 1.02)

    axes[2].plot(wav, residual, "k", lw=0.8)
    axes[2].axhline(0, color="gray", ls="--", lw=0.5)
    axes[2].set_ylabel("Residual\n(perturbed $-$ solar)")
    axes[2].set_xlabel(r"Wavelength ($\AA$)")

    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"Saved {outfile}")
    plt.close(fig)


results = []
for R, R_label, outfile in RESOLUTIONS:
    tag = R_label.replace("$\\infty$", "inf")
    print(f"Synthesizing solar spectrum ({tag})...")
    wav, f_sol = synth(R=R, **SOLAR)
    print(f"Synthesizing perturbed spectrum ({tag})...")
    _, f_per = synth(R=R, **PERTURBED)
    results.append((wav, f_sol, f_per, R_label))
    make_plot(wav, f_sol, f_per, R_label, outfile)

# --- Combined plot: all resolutions on same figure ---
colors = ["C0", "C1", "C2"]
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                         gridspec_kw={"height_ratios": [3, 2]})
fig.subplots_adjust(hspace=0.05)

for (wav, f_sol, f_per, R_label), color in zip(results, colors):
    axes[0].plot(wav, f_sol, color, lw=0.7, alpha=0.4)
    axes[0].plot(wav, f_per, color, lw=0.7, alpha=0.4, ls="--")
    residual = f_per - f_sol
    axes[1].plot(wav, residual, color, lw=0.8, label=R_label)

axes[0].set_ylabel("Normalized flux")
axes[0].set_title(
    f"Solar (v sin i={SOLAR['vsini']}) vs "
    f"perturbed (v sin i={PERTURBED['vsini']}) — solid vs dashed"
)

axes[1].axhline(0, color="gray", ls="--", lw=0.5)
axes[1].set_ylabel("Residual\n(perturbed $-$ solar)")
axes[1].set_xlabel(r"Wavelength ($\AA$)")
axes[1].legend(fontsize=9)

fig.savefig("../output/compare_spectra_combined.png", dpi=150, bbox_inches="tight")
print("Saved compare_spectra_combined.png")
plt.close(fig)
