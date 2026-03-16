"""
Register KPF data to Korg model via cross-correlation per chunk.

For each Doyle line window, cross-correlate the data and model to find the
velocity offset, then plot both before and after registration.

Usage (run from examples/doyle-kpf/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
        python -u register_spectra.py --stars KIC6106415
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
from scipy.signal import correlate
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

C_KMS = 299792.458


def xcorr_velocity_offset(wav_data, flux_data, wav_model, flux_model):
    """
    Cross-correlate model onto data grid to find velocity offset.
    Returns offset in km/s (positive = data is redshifted relative to model).
    """
    # Interpolate model onto data wavelength grid
    fi = interp1d(wav_model, flux_model, kind="cubic",
                  bounds_error=False, fill_value=1.0)
    model_on_data = fi(wav_data)

    # Subtract continuum (use 1 - flux so absorption lines are positive peaks)
    d = 1.0 - flux_data
    m = 1.0 - model_on_data

    d -= np.mean(d)
    m -= np.mean(m)

    cc = correlate(d, m, mode="full")
    lags = np.arange(len(cc)) - (len(m) - 1)

    # Find peak near zero lag (within ±50 pixels)
    center = len(m) - 1
    search = 50
    lo = max(0, center - search)
    hi = min(len(cc), center + search)
    cc_sub = cc[lo:hi]
    lags_sub = lags[lo:hi]

    # Parabolic interpolation around peak
    ipeak = np.argmax(cc_sub)
    if 1 <= ipeak <= len(cc_sub) - 2:
        y0, y1, y2 = cc_sub[ipeak - 1], cc_sub[ipeak], cc_sub[ipeak + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        lag_best = lags_sub[ipeak] + delta
    else:
        lag_best = float(lags_sub[ipeak])

    # Convert pixel lag to velocity
    dlambda_per_pix = np.median(np.diff(wav_data))
    lambda_center = np.median(wav_data)
    dv = lag_best * dlambda_per_pix / lambda_center * C_KMS

    return dv


def register_star(starname, vsini_kms=None, vmac_kms=None):
    """Register all chunks for one star, return velocity offsets."""
    star = STAR_PARAMS[starname]
    data = np.load(f"output/{starname}_kpf.npz")

    wav_all = data["wav"]
    flux_all = data["flux_cn"]
    cs = data["chunk_slices"]
    n_chunks = len(cs)

    if vsini_kms is None:
        vsini_kms = star["vsini"]
    if vmac_kms is None:
        vmac_kms = star["vmac"]

    print(f"\nSynthesizing Korg model for {starname} at R={R_KPF:,} ...")
    print(f"  Teff={star['teff']}, logg={star['logg']}, [Fe/H]={star['feh']}, vmic={star['vmic']}")
    wav_jl, flux_jl = precompute_all_chunks(
        float(star["teff"]), star["logg"], star["feh"], star["vmic"], R_KPF,
    )

    print(f"  Broadening: vsini={vsini_kms:.2f}, vmac={vmac_kms:.2f} km/s")

    dv_all = []
    for i in range(n_chunks):
        s0, s1 = cs[i]
        wav_data = wav_all[s0:s1]
        flux_data = flux_all[s0:s1]

        wav_model = np.array(wav_jl[i])
        flux_model = np.array(apply_broadening_single(
            wav_jl[i], flux_jl[i], vsini_kms, vmac_kms,
        ))

        dv = xcorr_velocity_offset(wav_data, flux_data, wav_model, flux_model)
        dv_all.append(dv)

        line_wav, species = DOYLE_LINES[i][0], DOYLE_LINES[i][1]
        print(f"  chunk {i:2d}  {line_wav:8.3f} {species:6s}  dv = {dv:+7.3f} km/s")

    dv_all = np.array(dv_all)
    median_dv = np.median(dv_all)
    print(f"\n  Median velocity offset: {median_dv:+.3f} km/s")
    print(f"  Scatter (MAD):          {np.median(np.abs(dv_all - median_dv)):.3f} km/s")

    return dv_all, wav_jl, flux_jl


def plot_registration(starname, dv_all, wav_jl, flux_jl):
    """Plot data vs model before and after registration for all 20 chunks."""
    star = STAR_PARAMS[starname]
    data = np.load(f"output/{starname}_kpf.npz")
    wav_all = data["wav"]
    flux_all = data["flux_cn"]
    cs = data["chunk_slices"]
    n_chunks = len(cs)

    vsini_kms = star["vsini"]
    vmac_kms = star["vmac"]
    median_dv = np.median(dv_all)

    fig, axes = plt.subplots(5, 4, figsize=(18, 14))
    axes_flat = axes.ravel()

    for i in range(n_chunks):
        ax = axes_flat[i]
        s0, s1 = cs[i]
        wav_data = wav_all[s0:s1]
        flux_data = flux_all[s0:s1]

        wav_model = np.array(wav_jl[i])
        flux_model = np.array(apply_broadening_single(
            wav_jl[i], flux_jl[i], vsini_kms, vmac_kms,
        ))

        # Shift data wavelengths by the median velocity offset
        shift_factor = 1.0 - median_dv / C_KMS
        wav_data_shifted = wav_data * shift_factor

        # Affine correction for depth matching (after shift)
        fi = interp1d(wav_model, flux_model, kind="cubic",
                      bounds_error=False, fill_value=1.0)
        fm = fi(wav_data_shifted)
        fd = flux_data

        # Analytic affine: data ≈ a + b * model
        n = len(fd)
        Sm = np.sum(fm); Sm2 = np.sum(fm**2)
        Sd = np.sum(fd); Smd = np.sum(fd * fm)
        det = n * Sm2 - Sm * Sm
        b = (n * Smd - Sm * Sd) / det
        a = (Sd - b * Sm) / n

        ax.plot(wav_data_shifted, flux_data, "k-", lw=0.6, label="KPF (shifted)")
        ax.plot(wav_model, a + b * flux_model, "r-", lw=0.6, alpha=0.7,
                label=f"Korg (a={a:.2f}, b={b:.2f})")

        resid = flux_data - (a + b * fm)
        ax.fill_between(wav_data_shifted, -0.02, resid - 0.02,
                         color="blue", alpha=0.15)
        ax.axhline(-0.02, color="b", ls=":", lw=0.3, alpha=0.3)

        rms = np.sqrt(np.mean(resid**2))
        line_wav, species = DOYLE_LINES[i][0], DOYLE_LINES[i][1]
        ax.set_title(f"{line_wav:.1f} {species}  dv={dv_all[i]:+.2f}  rms={rms:.3f}",
                     fontsize=7)
        ax.set_ylim(-0.15, 1.15)
        ax.tick_params(labelsize=6)

    fig.suptitle(
        f"{starname} — registered (median dv={median_dv:+.2f} km/s)\n"
        f"Korg: Teff={star['teff']}, logg={star['logg']:.2f}, [Fe/H]={star['feh']:.2f}, "
        f"vsini={vsini_kms:.2f}, vmac={vmac_kms:.2f}",
        fontsize=11,
    )
    axes_flat[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    outfile = f"output/register_{starname}.png"
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stars", nargs="*",
                        default=["KIC7970740", "KIC4914923", "KIC6106415"])
    args = parser.parse_args()

    for starname in args.stars:
        if starname not in STAR_PARAMS:
            print(f"WARNING: no params for {starname}, skipping")
            continue
        if not os.path.exists(f"output/{starname}_kpf.npz"):
            print(f"WARNING: no KPF data for {starname}, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"Registering {starname}")
        print(f"{'='*60}")
        dv_all, wav_jl, flux_jl = register_star(starname)
        plot_registration(starname, dv_all, wav_jl, flux_jl)


if __name__ == "__main__":
    main()
