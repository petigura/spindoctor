"""
Fit the simulated solar spectrum using L-BFGS-B with numerical gradients.

Gradients are computed via centered finite differences of chi-squared.
Each L-BFGS-B iteration requires 1 + 2*N_params = 13 Korg synthesis calls.
After convergence, parameter uncertainties come from the Fisher matrix
F = J^T W J  (model Jacobian J, inverse-variance weights W).
"""

import matplotlib
matplotlib.use("Agg")
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from juliacall import Main as jl

jl.seval("using Korg")
jl.seval('include("../broadening.jl")')
Korg = jl.Korg
convolve_hirano = jl.convolve_hirano

WAVMIN, WAVMAX = 5160, 5210
PARAM_NAMES = ["teff", "logg", "feh", "vsini", "zeta", "vmic"]

# Step sizes for centered finite differences (gradient and Jacobian)
FD_STEP = np.array([10.0, 0.02, 0.02, 0.1, 0.1, 0.05])

BOUNDS = [
    (5000, 6500),   # teff  [K]
    (3.5, 5.0),     # logg  [dex]
    (-0.5, 0.5),    # feh   [dex]
    (0.5, 20.0),    # vsini [km/s]
    (0.5, 10.0),    # zeta  [km/s]
    (0.1, 3.0),     # vmic  [km/s]
]


_synth_count = 0

def synth_flux(theta, R):
    """Return (wav, flux) for parameter vector [teff, logg, feh, vsini, zeta, vmic]."""
    global _synth_count
    _synth_count += 1
    if _synth_count % 14 == 0:
        jl.seval("GC.gc(false)")

    teff, logg, feh, vsini, zeta, vmic = [float(v) for v in theta]
    wls, flux, _ = Korg.synth(
        Teff=teff, logg=logg, m_H=feh,
        vsini=0.0, vmic=vmic, R=R,
        wavelengths=(WAVMIN, WAVMAX),
    )
    wav = np.array(wls)
    flux = np.array(flux)
    flux = np.array(convolve_hirano(wav, flux, vsini * 1e3, zeta * 1e3))
    return wav, flux


def main():
    # --- Load data ---
    data = np.load("../output/solar_test_snr100_R100k.npz")
    wav_data = data["wav"]
    flux_data = data["flux_noisy"]
    flux_err = data["flux_err"]
    R = int(data["R"])
    inv_var = 1.0 / flux_err**2
    n_pix = len(wav_data)
    n_par = len(PARAM_NAMES)

    true_params = np.array([
        float(data["teff"]), float(data["logg"]), float(data["feh"]),
        float(data["vsini"]), float(data["zeta"]), float(data["vmic"]),
    ])

    print(f"Data: {n_pix} pixels, R = {R:,}")
    print(f"True:  {dict(zip(PARAM_NAMES, true_params))}")

    # Verify wavelength grid consistency
    wav_check, _ = synth_flux(true_params, R)
    assert np.allclose(wav_check, wav_data), "Wavelength grids don't match!"

    # --- Initial guess (perturbed from truth) ---
    theta0 = np.array([5877.0, 4.34, 0.05, 3.0, 3.0, 1.2])
    print(f"Start: {dict(zip(PARAM_NAMES, theta0))}")

    n_synth = [0]
    t0 = time.time()

    def chi2_and_grad(theta):
        theta = np.asarray(theta, dtype=float)

        _, flux0 = synth_flux(theta, R)
        chi2_val = float(np.sum((flux_data - flux0) ** 2 * inv_var))
        n_synth[0] += 1

        grad = np.zeros(n_par)
        for j in range(n_par):
            tp = theta.copy()
            tm = theta.copy()
            tp[j] += FD_STEP[j]
            tm[j] -= FD_STEP[j]
            tp[j] = min(tp[j], BOUNDS[j][1])
            tm[j] = max(tm[j], BOUNDS[j][0])
            _, fp = synth_flux(tp, R)
            _, fm = synth_flux(tm, R)
            c2p = float(np.sum((flux_data - fp) ** 2 * inv_var))
            c2m = float(np.sum((flux_data - fm) ** 2 * inv_var))
            grad[j] = (c2p - c2m) / (tp[j] - tm[j])
            n_synth[0] += 2

        elapsed = time.time() - t0
        print(
            f"  nsynth={n_synth[0]:4d}  chi2={chi2_val:10.1f}  "
            f"Teff={theta[0]:.0f}  logg={theta[1]:.3f}  feh={theta[2]:.3f}  "
            f"vsini={theta[3]:.2f}  zeta={theta[4]:.2f}  vmic={theta[5]:.3f}  "
            f"[{elapsed:.0f}s]"
        )
        return chi2_val, grad

    # --- L-BFGS-B ---
    print(f"\n--- L-BFGS-B optimization ({n_par} parameters, centered FD gradient) ---")
    result = minimize(
        chi2_and_grad, theta0, method="L-BFGS-B", jac=True, bounds=BOUNDS,
        options={"maxiter": 50, "ftol": 1e-12, "gtol": 1e-6, "disp": True},
    )

    elapsed = time.time() - t0
    theta_best = result.x
    chi2_min = result.fun
    chi2_red = chi2_min / (n_pix - n_par)

    print(f"\nDone in {elapsed:.1f}s  ({n_synth[0]} synth calls)")
    print(f"Converged: {result.success}  ({result.message})")
    print(f"chi2 = {chi2_min:.1f},  chi2_red = {chi2_red:.4f}")

    # --- Parameter uncertainties via Fisher matrix ---
    print("\nComputing model Jacobian for parameter uncertainties ...")
    _, flux_best = synth_flux(theta_best, R)
    J = np.zeros((n_pix, n_par))
    for j in range(n_par):
        tp = theta_best.copy()
        tm = theta_best.copy()
        tp[j] += FD_STEP[j]
        tm[j] -= FD_STEP[j]
        _, fp = synth_flux(tp, R)
        _, fm = synth_flux(tm, R)
        J[:, j] = (fp - fm) / (2 * FD_STEP[j])

    Fisher = J.T @ (J * inv_var[:, None])
    Cov = np.linalg.inv(Fisher)
    sigma = np.sqrt(np.diag(Cov))
    corr = Cov / np.outer(sigma, sigma)

    # --- Results table ---
    print(f"\n{'Parameter':<12} {'True':>10} {'Fitted':>10} {'σ':>10} {'Pull':>10}")
    print("-" * 56)
    for i, name in enumerate(PARAM_NAMES):
        pull = (theta_best[i] - true_params[i]) / sigma[i]
        print(
            f"{name:<12} {true_params[i]:10.4f} {theta_best[i]:10.4f} "
            f"{sigma[i]:10.4f} {pull:+10.2f}σ"
        )

    print("\nCorrelation matrix:")
    print("          " + "  ".join(f"{n:>8s}" for n in PARAM_NAMES))
    for i, name in enumerate(PARAM_NAMES):
        print(f"{name:<10s}" + "  ".join(f"{corr[i,j]:8.3f}" for j in range(n_par)))

    # --- Diagnostic plot ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    ax = axes[0]
    ax.plot(wav_data, flux_data, "k", lw=0.3, alpha=0.5, label="Data (noisy)")
    ax.plot(wav_data, flux_best, "C0", lw=0.8, label="Best fit")
    ax.plot(wav_data, synth_flux(true_params, R)[1], "C3", lw=0.8, ls="--",
            alpha=0.7, label="True model")
    ax.set_ylabel("Normalized flux")
    ax.legend(fontsize=9)
    ax.set_title(
        f"L-BFGS-B fit of simulated solar spectrum  "
        f"(S/N = {int(data['snr'])}, R = {R:,})"
    )

    tbl = []
    for i, name in enumerate(PARAM_NAMES):
        if name == "teff":
            tbl.append(f"{name:<6s} {true_params[i]:7.1f} → {theta_best[i]:7.1f}  (±{sigma[i]:.1f})")
        else:
            tbl.append(f"{name:<6s} {true_params[i]:7.3f} → {theta_best[i]:7.3f}  (±{sigma[i]:.3f})")
    tbl.append(f"χ²_red = {chi2_red:.4f}")
    ax.text(
        0.98, 0.02, "\n".join(tbl), transform=ax.transAxes, fontsize=7.5,
        fontfamily="monospace", va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", fc="wheat", alpha=0.85),
    )

    ax = axes[1]
    resid = flux_data - flux_best
    ax.plot(wav_data, resid, "k", lw=0.3)
    ax.fill_between(wav_data, -flux_err, flux_err, color="C0", alpha=0.3,
                    label=r"$\pm 1\sigma$")
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.set_ylabel("Residual (data − fit)")
    ax.legend(fontsize=9)

    ax = axes[2]
    chi_i = resid / flux_err
    ax.plot(wav_data, chi_i, "k", lw=0.3)
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    for v in [-1, 1]:
        ax.axhline(v, color="C3", ls=":", lw=0.5)
    ax.set_ylabel(r"Normalized residual ($\chi_i$)")
    ax.set_xlabel(r"Wavelength ($\AA$)")
    ax.text(0.98, 0.95, f"RMS = {np.std(chi_i):.3f}",
            transform=ax.transAxes, fontsize=9, va="top", ha="right")

    figname = "../output/fit_result_lbfgsb.png"
    fig.savefig(figname, dpi=150, bbox_inches="tight")
    print(f"\nSaved {figname}")
    plt.close(fig)

    np.savez(
        "../output/fit_result_lbfgsb.npz",
        theta_best=theta_best, true_params=true_params,
        sigma=sigma, covariance=Cov, correlation=corr,
        chi2=chi2_min, chi2_red=chi2_red, n_synth=n_synth[0],
        param_names=PARAM_NAMES,
        wav=wav_data, flux_data=flux_data, flux_err=flux_err, flux_best=flux_best,
    )
    print("Saved fit_result_lbfgsb.npz")


if __name__ == "__main__":
    main()
