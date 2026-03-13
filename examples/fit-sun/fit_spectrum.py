"""
Fit simulated solar spectrum using L-BFGS-B with ForwardDiff autodiff gradients.

Julia (via juliacall) computes model flux + full Jacobian in a single call.
Python assembles chi-squared and its gradient, then passes them to scipy's
L-BFGS-B optimizer.

A callback tracks parameter values, chi-squared, and gradient at each iteration.

Usage (run from examples/fit-sun/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u fit_spectrum.py --R 100000
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u fit_spectrum.py --R 200000
"""

import sys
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
from juliacall import Main as jl

# --- Julia setup ---
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline.jl")')
_flux_and_jacobian = jl.flux_and_jacobian

PARAM_NAMES = ["Teff", "logg", "M_H", "vmic", "vsini", "zeta"]

PARAM_LABELS = [
    r"$T_{\rm eff}$ [K]", r"$\log g$", r"[Fe/H]",
    r"$v_{\rm mic}$ [km/s]", r"$v \sin i$ [km/s]",
    r"$\zeta_{\rm RT}$ [km/s]",
]

BOUNDS = [
    (5000, 6500),   # Teff  [K]
    (3.5, 5.0),     # logg  [dex]
    (-0.5, 0.5),    # M_H   [dex]
    (0.1, 3.0),     # vmic  [km/s]
    (0.5, 20.0),    # vsini [km/s]
    (0.5, 10.0),    # zeta  [km/s]
]


def flux_and_jacobian(theta, R):
    """Call Julia pipeline and return numpy arrays."""
    result_jl = _flux_and_jacobian(theta, R)
    return np.array(result_jl[0]), np.array(result_jl[1])


class OptCallback:
    """Track parameter values, chi-squared, and gradient at each L-BFGS-B iteration."""

    def __init__(self, param_names):
        self.param_names = param_names
        self.n_par = len(param_names)
        self.history = []
        self._current_chi2 = None
        self._current_grad = None
        self._current_chi2_red = None
        self._t0 = time.time()
        self._header_printed = False

    def store(self, chi2, chi2_red, grad):
        self._current_chi2 = chi2
        self._current_chi2_red = chi2_red
        self._current_grad = grad.copy()

    def __call__(self, xk):
        iteration = len(self.history) + 1
        elapsed = time.time() - self._t0

        self.history.append({
            "iter": iteration,
            "theta": xk.copy(),
            "chi2": self._current_chi2,
            "chi2_red": self._current_chi2_red,
            "grad": self._current_grad.copy(),
            "elapsed": elapsed,
        })

        if not self._header_printed:
            hdr_p = "  ".join(f"{n:>8s}" for n in self.param_names)
            hdr_g = "  ".join(f"{'d'+n:>10s}" for n in self.param_names)
            print(f"{'iter':>4s}  {'chi2':>12s}  {'chi2red':>9s}  "
                  f"{hdr_p}  |  {hdr_g}  {'dt[s]':>6s}")
            print("-" * 160)
            self._header_printed = True

        pstr = "  ".join(f"{xk[j]:8.3f}" for j in range(self.n_par))
        gstr = "  ".join(f"{self._current_grad[j]:10.2f}"
                         for j in range(self.n_par))
        print(f"{iteration:4d}  {self._current_chi2:12.1f}  "
              f"{self._current_chi2_red:9.4f}  "
              f"{pstr}  |  {gstr}  {elapsed:6.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--R", type=int, default=100_000,
                        help="Instrumental resolving power")
    args = parser.parse_args()
    R = args.R
    tag = f"R{R // 1000}k"

    # --- Load simulated data ---
    datafile = f"output/solar_test_snr100_{tag}.npz"
    data = np.load(datafile)
    wav_data = data["wav"]
    flux_data = data["flux_noisy"]
    flux_err = data["flux_err"]
    inv_var = 1.0 / flux_err**2
    n_pix = len(wav_data)
    n_par = len(PARAM_NAMES)

    true_params = np.array([
        float(data["teff"]), float(data["logg"]), float(data["feh"]),
        float(data["vmic"]), float(data["vsini"]), float(data["zeta"]),
    ])

    print(f"Data: {datafile}  ({n_pix} pixels, R = {R:,})")
    print(f"True:  {dict(zip(PARAM_NAMES, true_params))}")

    # --- Initial guess (perturbed from truth) ---
    theta0 = np.array([5877.0, 4.34, 0.05, 1.2, 3.0, 3.0])
    print(f"Start: {dict(zip(PARAM_NAMES, theta0))}")

    # --- Warm up Julia JIT ---
    print("\nWarming up Julia JIT (first flux_and_jacobian call) ...")
    t_warmup = time.time()
    flux0, J0 = flux_and_jacobian(theta0, R)
    print(f"  Warmup done in {time.time() - t_warmup:.1f}s")
    print(f"  flux shape: {flux0.shape}, J shape: {J0.shape}")

    # --- Set up callback tracker ---
    tracker = OptCallback(PARAM_NAMES)
    n_eval = [0]

    def chi2_and_grad(theta):
        theta = np.asarray(theta, dtype=np.float64)
        flux, J = flux_and_jacobian(theta, R)

        resid = flux_data - flux
        chi2_val = float(np.sum(resid**2 * inv_var))
        grad = -2.0 * (J.T @ (inv_var * resid))
        chi2_red = chi2_val / (n_pix - n_par)

        n_eval[0] += 1
        tracker.store(chi2_val, chi2_red, grad)
        return chi2_val, grad

    # --- L-BFGS-B ---
    print(f"\n--- L-BFGS-B + ForwardDiff ({n_par} params, exact gradient) ---\n")
    t0 = time.time()

    result = minimize(
        chi2_and_grad, theta0, method="L-BFGS-B", jac=True,
        bounds=BOUNDS, callback=tracker,
        options={"maxiter": 60, "ftol": 1e-6, "gtol": 1e-6},
    )

    elapsed = time.time() - t0
    theta_best = result.x
    chi2_min = result.fun
    chi2_red = chi2_min / (n_pix - n_par)

    print(f"\nOptimization finished in {elapsed:.1f}s  "
          f"({n_eval[0]} function+Jacobian evaluations)")
    print(f"Converged: {result.success}  ({result.message})")
    print(f"chi2 = {chi2_min:.1f},  chi2_red = {chi2_red:.4f}")

    # --- Fisher matrix at best fit ---
    print("\nComputing Fisher matrix at best-fit point ...")
    flux_best, J_best = flux_and_jacobian(theta_best, R)

    Fisher = J_best.T @ (J_best * inv_var[:, None])
    Cov = np.linalg.inv(Fisher)
    sigma = np.sqrt(np.diag(Cov))
    corr = Cov / np.outer(sigma, sigma)

    print(f"\n{'Parameter':<12} {'True':>10} {'Fitted':>10} "
          f"{'sigma':>10} {'Pull':>10}")
    print("-" * 56)
    for i, name in enumerate(PARAM_NAMES):
        pull = (theta_best[i] - true_params[i]) / sigma[i]
        print(f"{name:<12} {true_params[i]:10.4f} {theta_best[i]:10.4f} "
              f"{sigma[i]:10.4f} {pull:+10.2f}sig")

    print("\nCorrelation matrix:")
    print("          " + "  ".join(f"{n:>8s}" for n in PARAM_NAMES))
    for i, name in enumerate(PARAM_NAMES):
        print(f"{name:<10s}" + "  ".join(
            f"{corr[i, j]:8.3f}" for j in range(n_par)))

    # --- Diagnostic plot ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    ax = axes[0]
    ax.plot(wav_data, flux_data, "k", lw=0.3, alpha=0.5, label="Data (noisy)")
    ax.plot(wav_data, flux_best, "C0", lw=0.8, label="Best fit")
    ax.set_ylabel("Normalized flux")
    ax.legend(fontsize=9)
    ax.set_title(f"L-BFGS-B + ForwardDiff  "
                 f"(S/N = {int(data['snr'])}, R = {R:,})")

    tbl = []
    for i, name in enumerate(PARAM_NAMES):
        if name == "Teff":
            tbl.append(f"{name:<6s} {true_params[i]:7.1f} -> "
                       f"{theta_best[i]:7.1f}  (+-{sigma[i]:.1f})")
        else:
            tbl.append(f"{name:<6s} {true_params[i]:7.3f} -> "
                       f"{theta_best[i]:7.3f}  (+-{sigma[i]:.3f})")
    tbl.append(f"chi2_red = {chi2_red:.4f}")
    ax.text(0.98, 0.02, "\n".join(tbl), transform=ax.transAxes, fontsize=7.5,
            fontfamily="monospace", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="wheat", alpha=0.85))

    ax = axes[1]
    resid = flux_data - flux_best
    ax.plot(wav_data, resid, "k", lw=0.3)
    ax.fill_between(wav_data, -flux_err, flux_err, color="C0", alpha=0.3,
                    label=r"$\pm 1\sigma$")
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.set_ylabel("Residual (data - fit)")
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

    figname = f"output/fit_result_{tag}.png"
    fig.savefig(figname, dpi=150, bbox_inches="tight")
    print(f"\nSaved {figname}")
    plt.close(fig)

    # --- Corner plot from Fisher covariance ---
    import corner

    rng = np.random.default_rng(0)
    samples = rng.multivariate_normal(theta_best, Cov, size=50_000)

    fig_corner = corner.corner(
        samples, labels=PARAM_LABELS,
        truths=true_params,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True, title_kwargs={"fontsize": 10},
    )
    fig_corner.suptitle(
        f"Fisher covariance at best fit  "
        r"($\chi^2_{\rm red}$" + f" = {chi2_red:.4f}, R = {R:,})",
        fontsize=13, y=1.02,
    )

    corner_figname = f"output/fit_corner_{tag}.png"
    fig_corner.savefig(corner_figname, dpi=150, bbox_inches="tight")
    print(f"Saved {corner_figname}")
    plt.close(fig_corner)

    # --- Save results ---
    history_theta = np.array([h["theta"] for h in tracker.history])
    history_chi2 = np.array([h["chi2"] for h in tracker.history])
    history_grad = np.array([h["grad"] for h in tracker.history])
    history_elapsed = np.array([h["elapsed"] for h in tracker.history])

    npzname = f"output/fit_result_{tag}.npz"
    np.savez(
        npzname,
        theta_best=theta_best, true_params=true_params,
        sigma=sigma, covariance=Cov, correlation=corr,
        chi2=chi2_min, chi2_red=chi2_red, n_eval=n_eval[0],
        param_names=PARAM_NAMES, R=R,
        wav=wav_data, flux_data=flux_data, flux_err=flux_err,
        flux_best=flux_best,
        history_theta=history_theta,
        history_chi2=history_chi2,
        history_grad=history_grad,
        history_elapsed=history_elapsed,
    )
    print(f"Saved {npzname}")


if __name__ == "__main__":
    main()
