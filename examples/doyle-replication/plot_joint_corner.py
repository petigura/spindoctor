"""
Corner plots for the joint vsini + vmac fit results.

For each star, produces a 2D corner plot (vsini vs vmac) from the Fisher
covariance, with the true values marked.

Usage (run from examples/doyle-replication/):
    conda run --no-capture-output -n spindoctor python -u plot_joint_corner.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import corner

from doyle_tables import STARS

STAR_IDS = ["Sun", "KIC7970740", "KIC1435467"]
R = 100_000
PARAM_LABELS = [r"$v \sin i$ [km/s]", r"$\zeta_{\rm RT}$ [km/s]"]


def plot_corner_star(star_id):
    tag = f"R{R // 1000}k"
    fit = np.load(f"output/fit_vmac_vsini_joint_{star_id}_{tag}.npz")
    star = next(s for s in STARS if s["id"] == star_id)

    theta_best = np.array([float(fit["vsini_best"]), float(fit["vmac_best"])])
    Cov = fit["covariance"]
    true_vals = [float(fit["true_vsini"]), float(fit["true_vmac"])]
    sigma_vsini = np.sqrt(Cov[0, 0])
    sigma_vmac = np.sqrt(Cov[1, 1])
    corr = float(fit["correlation"])
    chi2_red = float(fit["chi2_red"])

    vsini_astero = star["vsini"]
    vsini_astero_err = star["vsini_err"]

    rng = np.random.default_rng(0)
    samples = rng.multivariate_normal(theta_best, Cov, size=50_000)

    fig = corner.corner(
        samples, labels=PARAM_LABELS,
        truths=true_vals,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True, title_kwargs={"fontsize": 11},
    )

    axes = np.array(fig.axes).reshape(2, 2)

    # Top-left: 1D vsini marginal -- add asteroseismic constraint
    ax_vsini = axes[0, 0]
    ylim = ax_vsini.get_ylim()
    ax_vsini.axvspan(vsini_astero - vsini_astero_err,
                     vsini_astero + vsini_astero_err,
                     color="C2", alpha=0.25, zorder=0)
    ax_vsini.axvline(vsini_astero, color="C2", ls="-", lw=1.5, zorder=1,
                     label=f"Asteroseismic ±{vsini_astero_err}")
    ax_vsini.set_ylim(ylim)
    ax_vsini.legend(fontsize=7, loc="upper right")

    # Bottom-left: 2D vsini vs vmac -- add asteroseismic band
    ax_2d = axes[1, 0]
    ylim_2d = ax_2d.get_ylim()
    ax_2d.axvspan(vsini_astero - vsini_astero_err,
                  vsini_astero + vsini_astero_err,
                  color="C2", alpha=0.15, zorder=0)
    ax_2d.axvline(vsini_astero, color="C2", ls="-", lw=1.0, alpha=0.7, zorder=1)
    ax_2d.set_ylim(ylim_2d)

    fig.suptitle(
        f"{star_id} — Joint vsini + vmac fit (R={R:,}, S/N=100)\n"
        f"$\\sigma_{{v\\sin i}}$ = {sigma_vsini:.3f} km/s, "
        f"$\\sigma_{{\\zeta_{{RT}}}}$ = {sigma_vmac:.3f} km/s, "
        f"corr = {corr:+.3f}, "
        r"$\chi^2_{\rm red}$" + f" = {chi2_red:.4f}",
        fontsize=12, y=1.05,
    )

    outfile = f"output/fit_corner_joint_{star_id}_{tag}.pdf"
    fig.savefig(outfile, bbox_inches="tight")
    print(f"Saved {outfile}")
    plt.close(fig)


def main():
    for star_id in STAR_IDS:
        plot_corner_star(star_id)
    print("Done.")


if __name__ == "__main__":
    main()
