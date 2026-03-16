"""
Joint vsini + vmac fit of real KPF spectra using Korg forward models.

For each star:
  - Load extracted KPF data (from load_kpf_doyle.py)
  - Precompute un-broadened Korg spectra (20 Doyle line windows)
  - Fit vsini and vmac jointly using L-BFGS-B with ForwardDiff gradients
  - Per-chunk multiplicative scale factors are fit analytically at each step
  - Compute Fisher matrix uncertainties and vsini-vmac correlation

Usage (run from examples/doyle-kpf/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
        python -u fit_kpf_vsini_vmac.py --stars KIC6106415
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS


def air_to_vacuum(wave_air):
    """Convert air wavelengths to vacuum (Morton 2000 IAU standard)."""
    s2 = (1e4 / wave_air) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wave_air * n

# --- Julia setup ---
print("Loading Julia pipeline (Doyle linelist) ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_kpf.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single
flux_and_jacobian_chunk = jl.flux_and_jacobian_chunk

R_KPF = 92_000

STAR_PARAMS = {s["id"]: s for s in STARS}
STAR_PARAMS["KIC8006161"] = {
    "id": "KIC8006161", "teff": 5488, "logg": 4.50,
    "vmic": 0.90, "vsini": 0.5, "vsini_err": 0.5, "vmac": 2.0, "feh": 0.34,
}

BOUNDS = [(0.1, 30.0), (0.5, 15.0)]  # [vsini, vmac] in km/s

# Bounds for Teff (K) and [Fe/H] (dex) when varied
TEFF_BOUNDS = (5500, 6500)
FEH_BOUNDS = (-0.5, 0.5)

# Julia: flux_and_jacobian_chunk(chunk_idx, p, R) with p = [Teff, logg, feh, vmic, vsini, vmac]
# Returns (wav, flux, J) where J columns are [teff, logg, feh, vmic, vsini, vmac]
# We vary indices 0, 2, 4, 5 (teff, feh, vsini, vmac)
J_COLS_VARYING = [0, 2, 4, 5]


def fit_star(starname, verbose=True):
    """Joint Teff + [Fe/H] + vsini + vmac fit across all 20 Doyle lines."""
    star = STAR_PARAMS[starname]
    datafile = f"output/{starname}_kpf.npz"
    data = np.load(datafile)

    wav_data_all = data["wav"]
    flux_data_all = data["flux_cn"]
    flux_err_all = data["flux_err_cn"]
    chunk_slices = data["chunk_slices"]
    n_chunks = len(chunk_slices)
    logg = star["logg"]
    vmic = star["vmic"]

    data_chunks = []
    err_chunks = []
    inv_var_chunks = []
    wav_data_chunks = []

    for i in range(n_chunks):
        s0, s1 = chunk_slices[i]
        wd = wav_data_all[s0:s1]
        fd = flux_data_all[s0:s1]
        fe = flux_err_all[s0:s1]

        wav_data_chunks.append(wd)
        data_chunks.append(fd)
        err_chunks.append(fe)
        inv_var_chunks.append(1.0 / fe**2)

    def compute_model_and_jacobian_full(teff, feh, vsini_kms, vmac_kms):
        """
        Compute broadened model + full Jacobian via ForwardDiff (Teff, feh, vsini, vmac).
        Returns (model_chunks, J_chunks_4col, scale_factors, wav_chunks_jl, flux_lsf_chunks_jl).
        """
        p_full = np.array([float(teff), logg, feh, vmic, vsini_kms, vmac_kms])
        wav_chunks_jl, flux_lsf_chunks_jl = precompute_all_chunks(
            float(teff), logg, feh, vmic, R_KPF,
        )

        model_chunks = []
        J_chunks = []
        scale_factors = []

        for i in range(n_chunks):
            wls_jl, flux_jl, J_jl = flux_and_jacobian_chunk(i + 1, p_full, R_KPF)
            # Ensure 1D arrays (juliacall may return different array layouts)
            wav_korg = np.atleast_1d(np.asarray(wls_jl, dtype=float)).flatten()
            flux_model_korg = np.atleast_1d(np.asarray(flux_jl, dtype=float)).ravel()
            J_full = np.asarray(J_jl, dtype=float)
            if J_full.ndim == 1:
                J_full = J_full.reshape(-1, 6)
            wd = wav_data_chunks[i]

            f_interp = interp1d(wav_korg, flux_model_korg, kind="cubic",
                                bounds_error=False, fill_value=1.0)
            flux_model = f_interp(wd)

            J_interp = np.zeros((len(wd), 4))
            for j, col in enumerate(J_COLS_VARYING):
                j_interp = interp1d(wav_korg, J_full[:, col], kind="cubic",
                                    bounds_error=False, fill_value=0.0)
                J_interp[:, j] = j_interp(wd)

            iv = inv_var_chunks[i]
            fd = data_chunks[i]
            scale = np.sum(fd * flux_model * iv) / np.sum(flux_model**2 * iv)
            scale = np.clip(scale, 0.8, 1.2)

            model_chunks.append(scale * flux_model)
            J_chunks.append(scale * J_interp)
            scale_factors.append(scale)

        return model_chunks, J_chunks, scale_factors, wav_chunks_jl, flux_lsf_chunks_jl

    def chi2_and_grad(theta):
        teff, feh, vsini_kms, vmac_kms = theta

        model_chunks, J_chunks, scales, _, _ = compute_model_and_jacobian_full(
            teff, feh, vsini_kms, vmac_kms,
        )

        chi2_val = 0.0
        grad = np.zeros(4)
        for i in range(n_chunks):
            resid = data_chunks[i] - model_chunks[i]
            iv = inv_var_chunks[i]
            chi2_val += float(np.sum(resid**2 * iv))
            grad -= 2.0 * (J_chunks[i].T @ (iv * resid))

        n_pix = sum(len(d) for d in data_chunks)
        chi2r = chi2_val / (n_pix - 4 - n_chunks)
        iter_log["n"] += 1
        print(f"    iter {iter_log['n']:3d}  Teff={teff:6.0f}  [Fe/H]={feh:6.2f}  "
              f"vsini={vsini_kms:6.2f}  vmac={vmac_kms:6.2f}  "
              f"chi2r={chi2r:8.2f}  |grad|={np.linalg.norm(grad):.2e}  "
              f"scales={np.min(scales):.3f}-{np.max(scales):.3f}")

        return chi2_val, grad

    iter_log = {"n": 0}

    theta0 = np.array([
        star["teff"], star["feh"], star["vsini"], star["vmac"],
    ])
    bounds = [
        (TEFF_BOUNDS[0], TEFF_BOUNDS[1]),
        (FEH_BOUNDS[0], FEH_BOUNDS[1]),
        BOUNDS[0],
        BOUNDS[1],
    ]

    doyle_teff = star["teff"]
    doyle_feh = star["feh"]
    doyle_vsini = star["vsini"]
    doyle_vmac = star["vmac"]

    print(f"\nFitting {starname} (logg={logg:.2f}, vmic={vmic:.2f} fixed) ...")
    print(f"  Doyle central lines (log gf from Doyle et al.):")
    for i, (wav, species, chi, loggf) in enumerate(DOYLE_LINES):
        print(f"    {wav:.1f}  {species:6s}  log gf = {loggf:+.3f}")
    print(f"  Doyle: Teff={doyle_teff}, [Fe/H]={doyle_feh:.2f}, vsini={doyle_vsini:.3f}, vmac={doyle_vmac:.3f}")
    print(f"  Initial: Teff={theta0[0]:.0f}, [Fe/H]={theta0[1]:.2f}, vsini={theta0[2]:.3f}, vmac={theta0[3]:.3f}")
    print(f"  {'iter':>5s}  {'Teff':>6s}  {'[Fe/H]':>6s}  {'vsini':>6s}  {'vmac':>6s}  "
          f"{'chi2r':>10s}  {'|grad|':>10s}  {'scales':>15s}")

    t0 = time.time()
    result = minimize(
        chi2_and_grad, theta0, method="L-BFGS-B", jac=True,
        bounds=bounds, options={"maxiter": 150, "ftol": 1e-12, "gtol": 1e-8},
    )
    elapsed = time.time() - t0
    theta_best = result.x
    teff_best, feh_best, vsini_best, vmac_best = theta_best

    n_pix_total = sum(len(d) for d in data_chunks)
    chi2_red = result.fun / (n_pix_total - 4 - n_chunks)

    print(f"\n  Converged: {result.success}  ({result.message})")
    print(f"  Best:  Teff={teff_best:.0f}, [Fe/H]={feh_best:.3f}, vsini={vsini_best:.4f}, vmac={vmac_best:.4f}")
    print(f"  chi2_red={chi2_red:.4f}, {elapsed:.1f}s, {iter_log['n']} evals")

    # Fisher matrix at best fit (4x4) from autodiff Jacobian
    _, J_best_chunks, scales_best, wav_chunks_jl, flux_lsf_chunks_jl = (
        compute_model_and_jacobian_full(teff_best, feh_best, vsini_best, vmac_best)
    )

    W = np.concatenate(inv_var_chunks)
    J_full = np.concatenate(J_best_chunks, axis=0)
    Fisher = J_full.T @ (J_full * W[:, None])
    Cov = np.linalg.inv(Fisher)
    sigma_teff = np.sqrt(Cov[0, 0])
    sigma_feh = np.sqrt(Cov[1, 1])
    sigma_vsini = np.sqrt(Cov[2, 2])
    sigma_vmac = np.sqrt(Cov[3, 3])

    print(f"\n  {'Param':<8s}  {'Doyle':>8s}  {'KPF Fit':>10s}  {'Sigma':>8s}")
    print(f"  {'-'*38}")
    print(f"  {'Teff':<8s}  {doyle_teff:8.0f}  {teff_best:10.0f}  {sigma_teff:8.0f}")
    print(f"  {'[Fe/H]':<8s}  {doyle_feh:8.2f}  {feh_best:10.3f}  {sigma_feh:8.3f}")
    print(f"  {'vsini':<8s}  {doyle_vsini:8.3f}  {vsini_best:10.4f}  {sigma_vsini:8.4f}")
    print(f"  {'vmac':<8s}  {doyle_vmac:8.3f}  {vmac_best:10.4f}  {sigma_vmac:8.4f}")

    # Per-chunk summary
    print(f"\n  Per-chunk summary at best fit:")
    print(f"  {'chunk':>5s}  {'line':>8s}  {'species':>6s}  {'scale':>6s}  {'chi2/pix':>8s}  {'rms':>8s}")
    print(f"  {'-'*50}")
    for i in range(n_chunks):
        wd = wav_data_chunks[i]
        fd = data_chunks[i]
        flux_broad_jl = apply_broadening_single(
            wav_chunks_jl[i], flux_lsf_chunks_jl[i], vsini_best, vmac_best,
        )
        wav_korg = np.array(wav_chunks_jl[i])
        flux_korg = np.array(flux_broad_jl)
        fi = interp1d(wav_korg, flux_korg, kind="cubic",
                      bounds_error=False, fill_value=1.0)
        fm = scales_best[i] * fi(wd)
        resid = fd - fm
        chi2_i = np.sum(resid**2 * inv_var_chunks[i])
        n = len(wd)
        rms = np.sqrt(np.mean(resid**2))
        line_wav, species = DOYLE_LINES[i][0], DOYLE_LINES[i][1]
        print(f"  {i:5d}  {line_wav:8.1f}  {species:>6s}  {scales_best[i]:6.3f}  "
              f"{chi2_i/n:8.1f}  {rms:8.4f}")

    outfile = f"output/fit_kpf_{starname}.npz"
    np.savez(
        outfile,
        star_id=starname, R=R_KPF,
        doyle_teff=doyle_teff, doyle_feh=doyle_feh,
        doyle_vsini=doyle_vsini, doyle_vmac=doyle_vmac,
        teff_best=teff_best, feh_best=feh_best,
        vsini_best=vsini_best, vmac_best=vmac_best,
        sigma_teff=sigma_teff, sigma_feh=sigma_feh,
        sigma_vsini=sigma_vsini, sigma_vmac=sigma_vmac,
        covariance=Cov, fisher=Fisher,
        chi2=result.fun, chi2_red=chi2_red,
        theta0=theta0, scale_factors=np.array(scales_best),
    )
    print(f"  Saved: {outfile}")

    plot_fit(starname, star, wav_data_chunks, data_chunks, err_chunks,
             scales_best, teff_best, feh_best, vsini_best, vmac_best, chi2_red,
             wav_chunks_jl, flux_lsf_chunks_jl, chunk_slices)

    return {
        "id": starname, "teff": teff_best, "feh": feh_best,
        "doyle_teff": doyle_teff, "doyle_feh": doyle_feh,
        "doyle_vsini": doyle_vsini, "doyle_vmac": doyle_vmac,
        "vsini_best": vsini_best, "vmac_best": vmac_best,
        "sigma_teff": sigma_teff, "sigma_feh": sigma_feh,
        "sigma_vsini": sigma_vsini, "sigma_vmac": sigma_vmac,
        "chi2_red": chi2_red,
    }


def plot_fit(starname, star, wav_data_chunks, data_chunks, err_chunks,
             scale_factors, teff_best, feh_best, vsini_best, vmac_best, chi2_red,
             wav_chunks_jl, flux_lsf_chunks_jl, chunk_slices):
    """Diagnostic plot: data, best-fit model, and residuals for all 20 lines."""
    n_chunks = len(data_chunks)
    fig, axes = plt.subplots(5, 4, figsize=(16, 14))
    axes_flat = axes.ravel()

    for i in range(n_chunks):
        ax = axes_flat[i]
        wd = wav_data_chunks[i]
        fd = data_chunks[i]

        flux_broad_jl = apply_broadening_single(
            wav_chunks_jl[i], flux_lsf_chunks_jl[i], vsini_best, vmac_best,
        )
        wav_korg = np.array(wav_chunks_jl[i])
        flux_korg = np.array(flux_broad_jl)
        f_interp = interp1d(wav_korg, flux_korg, kind="cubic",
                            bounds_error=False, fill_value=1.0)
        flux_model = scale_factors[i] * f_interp(wd)

        ax.plot(wd, fd, "k-", lw=0.5, label="KPF data")
        ax.plot(wd, flux_model, "r-", lw=0.5, alpha=0.8, label="Korg model")
        resid = fd - flux_model
        ax.plot(wd, resid + 0.1, "b-", lw=0.3, alpha=0.5)
        ax.axhline(0.1, color="b", ls=":", lw=0.3, alpha=0.3)

        line_wav_air, species = DOYLE_LINES[i][0], DOYLE_LINES[i][1]
        line_wav_vac = air_to_vacuum(line_wav_air)
        ax.axvline(line_wav_vac, color="green", ls="--", lw=0.7, alpha=0.7)
        ax.set_title(f"{line_wav_air:.1f} {species}  s={scale_factors[i]:.3f}", fontsize=8)
        ax.set_ylim(-0.05, 1.15)
        ax.tick_params(labelsize=6)

    axes_flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        f"{starname} — KPF fit: Teff={teff_best:.0f}, [Fe/H]={feh_best:.2f}, "
        f"vsini={vsini_best:.2f}, vmac={vmac_best:.2f} km/s\n"
        f"(logg={star['logg']:.2f} fixed)  chi2_red={chi2_red:.1f}",
        fontsize=12,
    )
    fig.tight_layout()
    outfile = f"output/fit_kpf_{starname}.png"
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stars", nargs="*", default=None)
    args = parser.parse_args()

    available = []
    for sid in (args.stars or ["KIC7970740", "KIC4914923", "KIC6106415", "KIC8006161"]):
        if sid not in STAR_PARAMS:
            print(f"WARNING: {sid} has no stellar parameters, skipping")
            continue
        if not os.path.exists(f"output/{sid}_kpf.npz"):
            print(f"WARNING: {sid} has no KPF data (run load_kpf_doyle.py first), skipping")
            continue
        available.append(sid)

    all_results = []
    for starname in available:
        t0 = time.time()
        res = fit_star(starname)
        elapsed = time.time() - t0
        print(f"  [{starname} done in {elapsed:.1f}s]")
        all_results.append(res)

    if all_results:
        print("\n" + "=" * 110)
        print("SUMMARY: KPF fits (Teff, [Fe/H], vsini, vmac)")
        print("=" * 110)
        print(f"{'Star':<12s}  {'Teff':>6s}  {'[Fe/H]':>7s}  {'vsini':>7s}  {'vmac':>7s}  "
              f"{'chi2r':>6s}")
        print("-" * 55)
        for r in all_results:
            print(f"{r['id']:<12s}  {r['teff']:6.0f}  {r['feh']:+7.2f}  "
                  f"{r['vsini_best']:7.2f}  {r['vmac_best']:7.2f}  {r['chi2_red']:6.2f}")


if __name__ == "__main__":
    main()
