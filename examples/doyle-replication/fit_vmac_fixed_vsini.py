"""
Doyle replication: fit vmac per line with vsini fixed to the true (asteroseismic) value.

For each star and each of the 20 Doyle lines independently:
  - Precompute un-broadened spectrum (Korg synthesis + LSF, done once per star)
  - 1D optimization over vmac using scipy.optimize.minimize_scalar (Brent)
  - Compute Fisher uncertainty from d(flux)/d(vmac)

Reports per-line vmac +/- sigma, and the weighted mean across lines.

Usage (run from examples/doyle-replication/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u fit_vmac_fixed_vsini.py
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_chunks.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single
broadening_jacobian_vmac = jl.broadening_jacobian_vmac

STAR_IDS = {"Sun", "KIC7970740", "KIC1435467"}
R = 100_000
VMAC_BOUNDS = (0.5, 10.0)


def fit_single_line(wav_jl, flux_lsf_jl, wav_data, flux_data, flux_err, vsini_fixed):
    """Fit vmac for a single spectral line chunk (1D Brent optimization)."""
    inv_var = 1.0 / flux_err**2

    def chi2_vmac(vmac):
        flux_model = np.array(apply_broadening_single(wav_jl, flux_lsf_jl, vsini_fixed, vmac))
        return float(np.sum((flux_data - flux_model)**2 * inv_var))

    result = minimize_scalar(chi2_vmac, bounds=VMAC_BOUNDS, method="bounded",
                             options={"xatol": 1e-4})
    vmac_best = result.x

    flux_best, dflux_dvmac = broadening_jacobian_vmac(
        wav_jl, flux_lsf_jl, vsini_fixed, vmac_best,
    )
    flux_best = np.array(flux_best)
    dflux_dvmac = np.array(dflux_dvmac)

    fisher_vmac = float(np.sum(dflux_dvmac**2 * inv_var))
    sigma_vmac = 1.0 / np.sqrt(fisher_vmac) if fisher_vmac > 0 else np.inf

    n_pix = len(wav_data)
    chi2_min = result.fun
    chi2_red = chi2_min / (n_pix - 1)

    return vmac_best, sigma_vmac, chi2_red, flux_best


def fit_star(star):
    """Fit vmac for all 20 Doyle lines for one star."""
    tag = f"R{R // 1000}k"
    datafile = f"output/{star['id']}_{tag}.npz"
    data = np.load(datafile)

    wav_all = data["wav"]
    flux_noisy_all = data["flux_noisy"]
    flux_err_all = data["flux_err"]
    chunk_slices = data["chunk_slices"]
    true_vmac = float(data["vmac"])
    true_vsini = float(data["vsini"])

    print(f"\nPrecomputing un-broadened spectra for {star['id']} at R={R:,} ...")
    wav_chunks_jl, flux_lsf_chunks_jl = precompute_all_chunks(
        float(star["teff"]), star["logg"], star["feh"], star["vmic"], R,
    )

    results = []
    print(f"\n{'#':>3s}  {'Species':<8s}  {'wav_air':>10s}  {'vmac_true':>10s}  "
          f"{'vmac_fit':>10s}  {'sigma':>8s}  {'pull':>8s}  {'chi2red':>8s}")
    print("-" * 75)

    for i, (wl_air, species, chi, loggf) in enumerate(DOYLE_LINES):
        s0, s1 = chunk_slices[i]
        wav_data = wav_all[s0:s1]
        flux_data = flux_noisy_all[s0:s1]
        flux_err = flux_err_all[s0:s1]

        vmac_fit, sigma, chi2_red, flux_best = fit_single_line(
            wav_chunks_jl[i], flux_lsf_chunks_jl[i],
            wav_data, flux_data, flux_err, true_vsini,
        )
        pull = (vmac_fit - true_vmac) / sigma if sigma < 100 else np.nan
        results.append({
            "species": species, "wav_air": wl_air,
            "vmac_fit": vmac_fit, "sigma": sigma,
            "chi2_red": chi2_red, "pull": pull,
        })

        print(f"{i+1:3d}  {species:<8s}  {wl_air:10.3f}  {true_vmac:10.3f}  "
              f"{vmac_fit:10.4f}  {sigma:8.4f}  {pull:+8.2f}  {chi2_red:8.4f}")

    vmac_fits = np.array([r["vmac_fit"] for r in results])
    sigmas = np.array([r["sigma"] for r in results])
    weights = 1.0 / sigmas**2
    vmac_wmean = np.sum(vmac_fits * weights) / np.sum(weights)
    sigma_wmean = 1.0 / np.sqrt(np.sum(weights))
    scatter = np.std(vmac_fits)

    print(f"\nTrue vmac:          {true_vmac:.3f} km/s")
    print(f"Weighted mean vmac: {vmac_wmean:.4f} ± {sigma_wmean:.4f} km/s")
    print(f"Line-to-line scatter: {scatter:.4f} km/s")
    print(f"Pull (wmean):       {(vmac_wmean - true_vmac) / sigma_wmean:+.2f} sigma")

    outfile = f"output/fit_vmac_fixed_vsini_{star['id']}_{tag}.npz"
    np.savez(
        outfile,
        star_id=star["id"], R=R,
        true_vmac=true_vmac, true_vsini=true_vsini,
        vmac_fits=vmac_fits, sigmas=sigmas,
        vmac_wmean=vmac_wmean, sigma_wmean=sigma_wmean,
        scatter=scatter,
        line_wav_air=np.array([r["wav_air"] for r in results]),
        line_species=np.array([r["species"] for r in results]),
        line_chi2_red=np.array([r["chi2_red"] for r in results]),
    )
    print(f"Saved {outfile}")

    return results, vmac_wmean, sigma_wmean, true_vmac


def main():
    stars_to_fit = [s for s in STARS if s["id"] in STAR_IDS]
    all_summaries = []

    for star in stars_to_fit:
        t0 = time.time()
        results, wmean, sigma, true_vmac = fit_star(star)
        elapsed = time.time() - t0
        print(f"  [{star['id']} done in {elapsed:.1f}s]")
        all_summaries.append({
            "id": star["id"], "teff": star["teff"],
            "vmac_wmean": wmean, "sigma_wmean": sigma,
            "true_vmac": true_vmac,
        })

    print("\n" + "=" * 60)
    print("SUMMARY: vmac recovery (vsini fixed)")
    print("=" * 60)
    print(f"{'Star':<15s}  {'Teff':>5s}  {'vmac_true':>10s}  "
          f"{'vmac_fit':>10s}  {'sigma':>8s}  {'pull':>8s}")
    print("-" * 60)
    for s in all_summaries:
        pull = (s["vmac_wmean"] - s["true_vmac"]) / s["sigma_wmean"]
        print(f"{s['id']:<15s}  {s['teff']:5d}  {s['true_vmac']:10.3f}  "
              f"{s['vmac_wmean']:10.4f}  {s['sigma_wmean']:8.4f}  {pull:+8.2f}")


if __name__ == "__main__":
    main()
