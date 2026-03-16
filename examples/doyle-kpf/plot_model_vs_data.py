"""
Overlay Korg model spectrum on KPF data for all 20 Doyle line windows.

Reads the extracted KPF data, synthesizes the Korg model at the Doyle
initial-guess parameters, and plots both to check wavelength registration.

Usage (run from examples/doyle-kpf/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
        python -u plot_model_vs_data.py
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_kpf.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single

R_KPF = 92_000

STAR_PARAMS = {s["id"]: s for s in STARS}
STAR_PARAMS["KIC8006161"] = {
    "id": "KIC8006161", "teff": 5488, "logg": 4.50,
    "vmic": 0.90, "vsini": 0.5, "vsini_err": 0.5, "vmac": 2.0, "feh": 0.34,
}


def plot_star(starname):
    star = STAR_PARAMS[starname]
    datafile = f"output/{starname}_kpf.npz"
    if not os.path.exists(datafile):
        print(f"  No data file {datafile}, run load_kpf_doyle.py first")
        return

    data = np.load(datafile)
    wav_all = data["wav"]
    flux_all = data["flux_cn"]
    err_all = data["flux_err_cn"]
    cs = data["chunk_slices"]
    n_chunks = len(cs)

    vsini = star["vsini"]
    vmac = star["vmac"]

    print(f"  Synthesizing Korg model: Teff={star['teff']}, logg={star['logg']:.2f}, "
          f"[Fe/H]={star['feh']:.2f}, vmic={star['vmic']:.2f}")
    print(f"  Broadening: vsini={vsini:.2f}, vmac={vmac:.2f} km/s")

    wav_jl, flux_jl = precompute_all_chunks(
        float(star["teff"]), star["logg"], star["feh"], star["vmic"], R_KPF,
    )

    fig, axes = plt.subplots(5, 4, figsize=(18, 14))
    axes_flat = axes.ravel()

    for i in range(n_chunks):
        ax = axes_flat[i]
        s0, s1 = cs[i]
        wav_data = wav_all[s0:s1]
        flux_data = flux_all[s0:s1]
        flux_err = err_all[s0:s1]

        wav_model = np.array(wav_jl[i])
        flux_broad = np.array(apply_broadening_single(
            wav_jl[i], flux_jl[i], vsini, vmac,
        ))

        # Interpolate model onto data grid for residual computation
        fi = interp1d(wav_model, flux_broad, kind="cubic",
                      bounds_error=False, fill_value=1.0)
        flux_model_interp = fi(wav_data)

        ax.plot(wav_data, flux_data, "k-", lw=0.6, label="KPF data")
        ax.plot(wav_model, flux_broad, "r-", lw=0.6, alpha=0.7, label="Korg model")

        # Residual (shifted down)
        resid = flux_data - flux_model_interp
        ax.plot(wav_data, resid - 0.15, "b-", lw=0.3, alpha=0.6)
        ax.axhline(-0.15, color="b", ls=":", lw=0.3, alpha=0.3)

        rms = np.sqrt(np.mean(resid**2))
        line_wav, species = DOYLE_LINES[i][0], DOYLE_LINES[i][1]
        ax.set_title(f"{line_wav:.1f} {species}  rms={rms:.3f}", fontsize=7)
        ax.set_ylim(-0.35, 1.15)
        ax.tick_params(labelsize=6)

    axes_flat[0].legend(fontsize=7, loc="lower left")

    fig.suptitle(
        f"{starname} — KPF data vs Korg initial guess\n"
        f"Teff={star['teff']}, logg={star['logg']:.2f}, [Fe/H]={star['feh']:.2f}, "
        f"vsini={vsini:.2f}, vmac={vmac:.2f} km/s  |  R={R_KPF:,}",
        fontsize=11,
    )
    fig.tight_layout()
    outfile = f"output/model_vs_data_{starname}.png"
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stars", nargs="*",
                        default=["KIC7970740", "KIC4914923", "KIC8006161"])
    args = parser.parse_args()

    for starname in args.stars:
        if starname not in STAR_PARAMS:
            print(f"WARNING: no params for {starname}, skipping")
            continue
        print(f"\n{'='*60}")
        print(f"{starname}")
        print(f"{'='*60}")
        plot_star(starname)


if __name__ == "__main__":
    main()
