"""
Diagnostic plots for the Doyle vmac fitting experiment.

For each star, produces:
  1. A 4x5 grid showing noisy data + best-fit model for all 20 lines
  2. A vmac constraint figure: per-line estimates with error bars,
     combined Fisher posterior, and true value

Usage (run from examples/doyle-replication/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u plot_results.py
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_chunks.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single
jl_air_to_vac = jl.seval("Korg.air_to_vacuum")

STAR_IDS = ["Sun", "KIC7970740", "KIC1435467"]
R = 100_000
ZOOM_HALF = 0.25  # Å


def plot_star(star_id):
    tag = f"R{R // 1000}k"
    star = next(s for s in STARS if s["id"] == star_id)

    data = np.load(f"output/{star_id}_{tag}.npz")
    fit = np.load(f"output/fit_vmac_fixed_vsini_{star_id}_{tag}.npz")

    wav_all = data["wav"]
    flux_true = data["flux_true"]
    flux_noisy = data["flux_noisy"]
    flux_err = data["flux_err"]
    chunk_slices = data["chunk_slices"]
    true_vmac = float(data["vmac"])
    true_vsini = float(data["vsini"])

    vmac_fits = fit["vmac_fits"]
    sigmas = fit["sigmas"]
    vmac_wmean = float(fit["vmac_wmean"])
    sigma_wmean = float(fit["sigma_wmean"])

    # Recompute best-fit model for each line at the weighted-mean vmac
    print(f"  Precomputing spectra for {star_id} ...")
    wav_chunks_jl, flux_lsf_chunks_jl = precompute_all_chunks(
        float(star["teff"]), star["logg"], star["feh"], star["vmic"], R,
    )

    # -------------------------------------------------------------------
    # Plot 1: data + best-fit model (zoomed, 4x5 grid)
    # -------------------------------------------------------------------
    fig, axes = plt.subplots(4, 5, figsize=(20, 12))
    fig.subplots_adjust(hspace=0.40, wspace=0.25)

    for idx, (ax, (wl_air, species, chi, loggf)) in enumerate(zip(axes.flat, DOYLE_LINES)):
        s0, s1 = chunk_slices[idx]
        wav = wav_all[s0:s1]
        fd = flux_noisy[s0:s1]
        ft = flux_true[s0:s1]
        fe = flux_err[s0:s1]

        flux_bestfit = np.array(apply_broadening_single(
            wav_chunks_jl[idx], flux_lsf_chunks_jl[idx],
            true_vsini, vmac_fits[idx],
        ))

        wl_vac = float(jl_air_to_vac(wl_air))

        ax.plot(wav, fd, "k", lw=0.4, alpha=0.5, label="Data (S/N=100)")
        ax.plot(wav, flux_bestfit, "C3", lw=1.0, label="Best fit")
        ax.plot(wav, ft, "C0", lw=0.6, alpha=0.5, ls="--", label="Truth")

        ax.set_xlim(wl_vac - ZOOM_HALF, wl_vac + ZOOM_HALF)
        ax.set_title(
            f"{species} {wl_air:.1f} Å\n"
            f"vmac={vmac_fits[idx]:.2f}±{sigmas[idx]:.2f}",
            fontsize=8,
        )
        ax.tick_params(labelsize=7)

        if idx == 0:
            ax.legend(fontsize=5.5, loc="lower left")

    for ax in axes[-1, :]:
        ax.set_xlabel("Wavelength (Å)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized flux", fontsize=8)

    fig.suptitle(
        f"{star_id} — S/N=100, R={R:,}, vsini={true_vsini:.2f} km/s (fixed)\n"
        f"Per-line vmac fits; combined vmac = {vmac_wmean:.3f} ± {sigma_wmean:.3f} km/s "
        f"(true = {true_vmac:.3f})",
        fontsize=11,
    )

    outfile1 = f"output/fit_data_{star_id}_{tag}.pdf"
    fig.savefig(outfile1, bbox_inches="tight")
    print(f"  Saved {outfile1}")
    plt.close(fig)

    # -------------------------------------------------------------------
    # Plot 2: vmac constraint summary (2-panel)
    # -------------------------------------------------------------------
    fig2, (ax_lines, ax_post) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]},
    )

    # Left panel: per-line vmac estimates with error bars
    good = sigmas < 5.0
    n_lines = len(DOYLE_LINES)
    line_labels = [f"{s} {w:.0f}" for w, s, _, _ in DOYLE_LINES]

    y_pos = np.arange(n_lines)
    colors = ["0.3" if g else "0.8" for g in good]

    for i in range(n_lines):
        if good[i]:
            ax_lines.errorbar(vmac_fits[i], y_pos[i], xerr=sigmas[i],
                              fmt="o", ms=4, color="k", ecolor="0.5", capsize=2)
        else:
            ax_lines.plot(vmac_fits[i], y_pos[i], "x", ms=6, color="0.7")

    ax_lines.axvline(true_vmac, color="C0", ls="-", lw=1.5, label=f"True vmac = {true_vmac:.3f}")
    ax_lines.axvline(vmac_wmean, color="C3", ls="--", lw=1.5,
                     label=f"Combined = {vmac_wmean:.3f} ± {sigma_wmean:.3f}")
    ax_lines.axvspan(vmac_wmean - sigma_wmean, vmac_wmean + sigma_wmean,
                     color="C3", alpha=0.15)

    ax_lines.set_yticks(y_pos)
    ax_lines.set_yticklabels(line_labels, fontsize=7)
    ax_lines.set_xlabel("vmac (km/s)", fontsize=10)
    ax_lines.set_title("Per-line vmac estimates (vsini fixed)", fontsize=10)
    ax_lines.legend(fontsize=8, loc="lower right")
    ax_lines.invert_yaxis()

    vmac_range = max(true_vmac * 0.5, vmac_wmean - 8 * sigma_wmean)
    vmac_hi = min(true_vmac * 1.5 + 1, vmac_wmean + 8 * sigma_wmean)
    ax_lines.set_xlim(vmac_range, vmac_hi)

    # Right panel: combined Fisher posterior
    vmac_grid = np.linspace(vmac_wmean - 5 * sigma_wmean,
                            vmac_wmean + 5 * sigma_wmean, 300)
    posterior = np.exp(-0.5 * ((vmac_grid - vmac_wmean) / sigma_wmean)**2)

    ax_post.fill_between(vmac_grid, posterior, alpha=0.3, color="C3")
    ax_post.plot(vmac_grid, posterior, "C3", lw=1.5)
    ax_post.axvline(true_vmac, color="C0", ls="-", lw=1.5, label="True")
    ax_post.axvline(vmac_wmean, color="C3", ls="--", lw=1.5, label="MLE")

    pull = (vmac_wmean - true_vmac) / sigma_wmean
    ax_post.set_xlabel("vmac (km/s)", fontsize=10)
    ax_post.set_ylabel("Posterior (Fisher)", fontsize=10)
    ax_post.set_title(
        f"Combined: {vmac_wmean:.4f} ± {sigma_wmean:.4f} km/s\n"
        f"pull = {pull:+.2f}σ",
        fontsize=10,
    )
    ax_post.legend(fontsize=8)

    fig2.suptitle(
        f"{star_id} — vmac recovery (R={R:,}, S/N=100, vsini={true_vsini:.2f} fixed)",
        fontsize=12, y=1.02,
    )

    outfile2 = f"output/fit_vmac_summary_{star_id}_{tag}.pdf"
    fig2.savefig(outfile2, bbox_inches="tight")
    print(f"  Saved {outfile2}")
    plt.close(fig2)


def main():
    for star_id in STAR_IDS:
        print(f"\n--- {star_id} ---")
        plot_star(star_id)
    print("\nDone.")


if __name__ == "__main__":
    main()
