"""
Joint vsini + vmac fit across all 20 Doyle lines simultaneously.

For each star:
  - Precompute un-broadened spectra (Korg synthesis + LSF, done once)
  - Fit vsini and vmac jointly using L-BFGS-B with ForwardDiff gradients
  - Compute 2x2 Fisher matrix: sigma_vsini, sigma_vmac, and their correlation

Usage (run from examples/doyle-replication/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u fit_vmac_vsini_joint.py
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
from scipy.optimize import minimize
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_chunks.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single
broadening_jacobian_vsini_vmac = jl.broadening_jacobian_vsini_vmac

STAR_IDS = {"Sun", "KIC7970740", "KIC1435467"}
R = 100_000
BOUNDS = [(0.1, 30.0), (0.5, 15.0)]  # [vsini, vmac] in km/s


def fit_star_joint(star):
    """Joint vsini+vmac fit across all 20 lines for one star."""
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

    n_chunks = len(DOYLE_LINES)
    data_chunks = []
    err_chunks = []
    inv_var_chunks = []
    for i in range(n_chunks):
        s0, s1 = chunk_slices[i]
        data_chunks.append(flux_noisy_all[s0:s1])
        err_chunks.append(flux_err_all[s0:s1])
        inv_var_chunks.append(1.0 / flux_err_all[s0:s1]**2)

    def chi2_and_grad(theta):
        vsini_kms, vmac_kms = theta
        chi2_val = 0.0
        grad = np.zeros(2)

        for i in range(n_chunks):
            flux_broad_jl, J_jl = broadening_jacobian_vsini_vmac(
                wav_chunks_jl[i], flux_lsf_chunks_jl[i], vsini_kms, vmac_kms,
            )
            flux_model = np.array(flux_broad_jl)
            J = np.array(J_jl)  # n_pix x 2

            resid = data_chunks[i] - flux_model
            iv = inv_var_chunks[i]

            chi2_val += float(np.sum(resid**2 * iv))
            grad -= 2.0 * (J.T @ (iv * resid))

        return chi2_val, grad

    # Initial guess: perturbed from truth
    theta0 = np.array([true_vsini * 1.3 + 0.5, true_vmac * 0.8])
    theta0 = np.clip(theta0, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])

    print(f"  True:  vsini={true_vsini:.3f}, vmac={true_vmac:.3f}")
    print(f"  Start: vsini={theta0[0]:.3f}, vmac={theta0[1]:.3f}")

    result = minimize(
        chi2_and_grad, theta0, method="L-BFGS-B", jac=True,
        bounds=BOUNDS, options={"maxiter": 100, "ftol": 1e-8, "gtol": 1e-6},
    )
    theta_best = result.x
    vsini_best, vmac_best = theta_best

    n_pix_total = sum(len(d) for d in data_chunks)
    chi2_red = result.fun / (n_pix_total - 2)

    print(f"  Converged: {result.success}  ({result.message})")
    print(f"  Best:  vsini={vsini_best:.4f}, vmac={vmac_best:.4f}  (chi2_red={chi2_red:.4f})")

    # Fisher matrix at best fit
    Fisher = np.zeros((2, 2))
    for i in range(n_chunks):
        _, J_jl = broadening_jacobian_vsini_vmac(
            wav_chunks_jl[i], flux_lsf_chunks_jl[i], vsini_best, vmac_best,
        )
        J = np.array(J_jl)
        iv = inv_var_chunks[i]
        Fisher += J.T @ (J * iv[:, None])

    Cov = np.linalg.inv(Fisher)
    sigma_vsini = np.sqrt(Cov[0, 0])
    sigma_vmac = np.sqrt(Cov[1, 1])
    corr = Cov[0, 1] / (sigma_vsini * sigma_vmac)

    pull_vsini = (vsini_best - true_vsini) / sigma_vsini
    pull_vmac = (vmac_best - true_vmac) / sigma_vmac

    print(f"\n  {'Param':<8s}  {'True':>8s}  {'Fit':>10s}  {'Sigma':>8s}  {'Pull':>8s}")
    print(f"  {'-'*46}")
    print(f"  {'vsini':<8s}  {true_vsini:8.3f}  {vsini_best:10.4f}  {sigma_vsini:8.4f}  {pull_vsini:+8.2f}")
    print(f"  {'vmac':<8s}  {true_vmac:8.3f}  {vmac_best:10.4f}  {sigma_vmac:8.4f}  {pull_vmac:+8.2f}")
    print(f"  vsini-vmac correlation: {corr:+.4f}")

    outfile = f"output/fit_vmac_vsini_joint_{star['id']}_{tag}.npz"
    np.savez(
        outfile,
        star_id=star["id"], R=R,
        true_vsini=true_vsini, true_vmac=true_vmac,
        vsini_best=vsini_best, vmac_best=vmac_best,
        sigma_vsini=sigma_vsini, sigma_vmac=sigma_vmac,
        correlation=corr, covariance=Cov, fisher=Fisher,
        chi2=result.fun, chi2_red=chi2_red,
        theta0=theta0,
    )
    print(f"  Saved {outfile}")

    return {
        "id": star["id"], "teff": star["teff"],
        "true_vsini": true_vsini, "true_vmac": true_vmac,
        "vsini_best": vsini_best, "vmac_best": vmac_best,
        "sigma_vsini": sigma_vsini, "sigma_vmac": sigma_vmac,
        "corr": corr, "Cov": Cov,
    }


def main():
    stars_to_fit = [s for s in STARS if s["id"] in STAR_IDS]
    all_results = []

    for star in stars_to_fit:
        t0 = time.time()
        res = fit_star_joint(star)
        elapsed = time.time() - t0
        print(f"  [{star['id']} done in {elapsed:.1f}s]")
        all_results.append(res)

    print("\n" + "=" * 70)
    print("SUMMARY: joint vsini + vmac recovery")
    print("=" * 70)
    print(f"{'Star':<15s}  {'Teff':>5s}  {'vsini_true':>10s}  {'vsini_fit':>10s}  "
          f"{'sig_vsini':>10s}  {'vmac_true':>10s}  {'vmac_fit':>10s}  "
          f"{'sig_vmac':>9s}  {'corr':>6s}")
    print("-" * 100)
    for r in all_results:
        print(f"{r['id']:<15s}  {r['teff']:5d}  {r['true_vsini']:10.3f}  "
              f"{r['vsini_best']:10.4f}  {r['sigma_vsini']:10.4f}  "
              f"{r['true_vmac']:10.3f}  {r['vmac_best']:10.4f}  "
              f"{r['sigma_vmac']:9.4f}  {r['corr']:+6.3f}")


if __name__ == "__main__":
    main()
