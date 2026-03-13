"""
CHECKPOINT: Synthesize and plot all 20 Doyle lines for the Sun at R=100k.

Produces a 4x5 grid of subplots showing each line with and without broadening.
Inspect the output before proceeding to data generation and fitting.

Usage (run from examples/doyle-replication/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u plot_doyle_lines.py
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

from doyle_tables import DOYLE_LINES, STARS, LINE_WINDOW_HALF_WIDTH

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_chunks.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single

sun = STARS[0]
R = 100_000

print(f"Precomputing all 20 chunks for the Sun at R={R:,} ...")
wav_chunks_jl, flux_lsf_chunks_jl = precompute_all_chunks(
    sun["teff"], sun["logg"], sun["feh"], sun["vmic"], R,
)

wav_chunks = [np.array(w) for w in wav_chunks_jl]
flux_lsf_chunks = [np.array(f) for f in flux_lsf_chunks_jl]

print("Applying broadening ...")
flux_broad_full = []
flux_broad_rot_only = []
for i in range(len(DOYLE_LINES)):
    fb = np.array(apply_broadening_single(
        wav_chunks_jl[i], flux_lsf_chunks_jl[i], sun["vsini"], sun["vmac"],
    ))
    flux_broad_full.append(fb)

    fb_rot = np.array(apply_broadening_single(
        wav_chunks_jl[i], flux_lsf_chunks_jl[i], sun["vsini"], 0.01,
    ))
    flux_broad_rot_only.append(fb_rot)

# --- Plot: 4x5 grid ---
fig, axes = plt.subplots(4, 5, figsize=(20, 12))
fig.subplots_adjust(hspace=0.35, wspace=0.25)

jl_air_to_vac = jl.seval("Korg.air_to_vacuum")

for idx, (ax, (wl_air, species, chi, loggf)) in enumerate(zip(axes.flat, DOYLE_LINES)):
    wav = wav_chunks[idx]
    ax.plot(wav, flux_lsf_chunks[idx], color="0.7", ls="--", lw=0.8,
            label="No broadening")
    ax.plot(wav, flux_broad_rot_only[idx], color="C0", lw=0.8, alpha=0.7,
            label=f"rot only (vsini={sun['vsini']})")
    ax.plot(wav, flux_broad_full[idx], color="k", lw=1.0,
            label=f"rot+mac (vmac={sun['vmac']})")

    wl_vac = float(jl_air_to_vac(wl_air))
    ax.axvline(wl_vac, color="C3", ls=":", lw=0.7, alpha=0.6)

    ax.set_title(f"{species} {wl_air:.3f} Å", fontsize=9)
    ax.set_ylim(None, 1.05)
    ax.tick_params(labelsize=7)

    if idx == 0:
        ax.legend(fontsize=6, loc="lower left")

for ax in axes[-1, :]:
    ax.set_xlabel("Wavelength (Å, vacuum)", fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("Normalized flux", fontsize=8)

fig.suptitle(
    f"Doyle (2014) lines — Solar spectrum, R={R:,}, "
    f"vsini={sun['vsini']} km/s, vmac={sun['vmac']} km/s\n"
    f"(custom 20-line Korg linelist, no blending lines)",
    fontsize=12,
)

outfile = "output/doyle_lines_solar_R100k.pdf"
fig.savefig(outfile, bbox_inches="tight")
print(f"\nSaved {outfile}")
plt.close(fig)

# --- Zoomed plot: ±0.25 Å around each line center ---
ZOOM_HALF = 0.25  # Å

fig_z, axes_z = plt.subplots(4, 5, figsize=(20, 12))
fig_z.subplots_adjust(hspace=0.35, wspace=0.25)

for idx, (ax, (wl_air, species, chi, loggf)) in enumerate(zip(axes_z.flat, DOYLE_LINES)):
    wav = wav_chunks[idx]
    wl_vac = float(jl_air_to_vac(wl_air))

    ax.plot(wav, flux_lsf_chunks[idx], color="0.7", ls="--", lw=1.0,
            label="No broadening")
    ax.plot(wav, flux_broad_rot_only[idx], color="C0", lw=1.0, alpha=0.7,
            label=f"rot only (vsini={sun['vsini']})")
    ax.plot(wav, flux_broad_full[idx], color="k", lw=1.2,
            label=f"rot+mac (vmac={sun['vmac']})")

    ax.axvline(wl_vac, color="C3", ls=":", lw=0.7, alpha=0.6)
    ax.set_xlim(wl_vac - ZOOM_HALF, wl_vac + ZOOM_HALF)

    depth = 1.0 - np.min(flux_broad_full[idx])
    ax.set_title(f"{species} {wl_air:.3f} Å  (depth={depth:.2f})", fontsize=9)
    ax.tick_params(labelsize=7)

    if idx == 0:
        ax.legend(fontsize=6, loc="lower left")

for ax in axes_z[-1, :]:
    ax.set_xlabel("Wavelength (Å, vacuum)", fontsize=8)
for ax in axes_z[:, 0]:
    ax.set_ylabel("Normalized flux", fontsize=8)

fig_z.suptitle(
    f"Doyle (2014) lines — ZOOMED ±{ZOOM_HALF} Å — Solar spectrum, R={R:,}, "
    f"vsini={sun['vsini']} km/s, vmac={sun['vmac']} km/s\n"
    f"(custom 20-line Korg linelist, no blending lines)",
    fontsize=12,
)

outfile_z = "output/doyle_lines_solar_R100k_zoom.pdf"
fig_z.savefig(outfile_z, bbox_inches="tight")
print(f"Saved {outfile_z}")
plt.close(fig_z)

# --- Print line depths ---
print(f"\n{'#':>3s}  {'Species':<8s}  {'wav_air':>10s}  {'wav_vac':>10s}  "
      f"{'depth_unbroad':>14s}  {'depth_broad':>12s}  {'loggf':>8s}  {'chi':>6s}")
print("-" * 85)
for idx, (wl_air, species, chi, loggf) in enumerate(DOYLE_LINES):
    wl_vac = float(jl_air_to_vac(wl_air))
    depth_unbroad = 1.0 - np.min(flux_lsf_chunks[idx])
    depth_broad = 1.0 - np.min(flux_broad_full[idx])
    print(f"{idx+1:3d}  {species:<8s}  {wl_air:10.3f}  {wl_vac:10.3f}  "
          f"{depth_unbroad:14.4f}  {depth_broad:12.4f}  {loggf:8.3f}  {chi:6.3f}")

print("\nDone. Please inspect the plot before proceeding.")
