"""
Per-line KPF fits: all 20 Doyle Table 1 windows, quadratic multiplicative continuum, Fisher corners.

Same physics as ``examples/fitting-independent-lines/``, but every Doyle chunk (indices 0–19)
is fit separately instead of only the four Fe I windows.

Microturbulence vmic is fixed using Bruntt et al. (2012, MNRAS 423, 122) equation (2)
as a function of literature Teff and log g (same prescription for every star).

Each line segment is fit separately with free parameters:
  feh, vsini, vmac, dw, c0, c1, c2
(vsini and vmac are bounded and plotted on [0, 6] km/s; see VSINI_VMAC_LIM_KMS.)
Initial guess: [Fe/H] and v sin i start at literature + small offsets (INIT_DFEH_DEX,
INIT_DVSINI_KMS); dw, c0, c1, c2 use INIT_* constants.

Continuum: q(λ) = (1 + c0) + c1*(λ - λ0) + c2*(λ - λ0)^2 with λ0 the vacuum line center;
  c0 is the fractional offset of the multiplicative factor at line center (bounded ±0.1);
  model flux = q * f_synth(interpolated at λ - dw).

Run from this directory:
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \\
        python -u fit_independent_lines.py --stars KIC7970740

Fit a subset of Doyle line indices only (e.g. a few segments for testing):
    ... fit_independent_lines.py --stars KIC6933899 --line-indices 6 10

All asteroseismic targets with KPF data, in parallel (see ``run_parallel_doyle_sample.sh``):
    ./run_parallel_doyle_sample.sh lit

Gaussian prior on v sin i from literature (``lit_vsini``, ``lit_vsini_err`` in velocimeter
``sample.csv``, merged into ``STAR_PARAMS``):
    ... fit_independent_lines.py --vsini-prior lit --stars KIC7970740

    MAP objective: χ²_data + (v sin i − μ)²/(2σ²) with μ, σ from literature; Fisher uses
    JᵀWJ + diag(1/σ²) on v sin i.
    Outputs use suffix ``_lit_prior`` on npz/png/corner filenames so uniform fits are preserved.
"""

import os
import sys

os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools

print = functools.partial(print, flush=True)

import argparse
import math
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from juliacall import Main as jl
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from doyle_tables import DOYLE_LINES, STARS, vmic_bruntt2012

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARAM_NAMES = ["teff", "logg", "feh", "vmic", "vsini", "vmac"]
PARAM_INDEX = {name: i for i, name in enumerate(PARAM_NAMES)}

N_DOYLE_LINES = len(DOYLE_LINES)
FE_LINE_INDICES = list(range(N_DOYLE_LINES))
# vmic fixed via Bruntt et al. (2012) eq. (2); not in FREE_PARAMS
FREE_PARAMS = ["feh", "vsini", "vmac", "dw", "c0", "c1", "c2"]
R_KPF = 92_000
HALF_WIDTH = 0.5
LINELIST_NAME = "doyle"

# vsini / vmac: same window for L-BFGS-B and plot axes (km/s); non-negative
VSINI_VMAC_LIM_KMS = (0.0, 6.0)

PARAM_BOUNDS = {
    "feh": (-2.0, 0.5),
    "vsini": VSINI_VMAC_LIM_KMS,
    "vmac": VSINI_VMAC_LIM_KMS,
    "dw": (-0.04, 0.04),
    "c0": (-0.1, 0.1),
    "c1": (-0.1, 0.1),
    "c2": (-0.1, 0.1),
}

# L-BFGS-B initial guess: small offset from literature [Fe/H] and v sin i; small continuum.
INIT_DFEH_DEX = 0.01
INIT_DVSINI_KMS = 0.1
INIT_DW = 0.001
INIT_C0 = 0.001
INIT_C1 = 0.0
INIT_C2 = 0.0

STAR_PARAMS = {s["id"]: s for s in STARS}
STAR_PARAMS["KIC8006161"] = {
    "id": "KIC8006161",
    "teff": 5488,
    "logg": 4.50,
    "vsini": 0.5,
    "vsini_err": 0.5,
    "lit_vsini": 0.5,
    "lit_vsini_err": 0.5,
    "vmac": 2.0,
    "feh": 0.34,
}


def _apply_bruntt_vmic_star_params():
    """Set ``vmic`` from Bruntt et al. (2012) eq. (2) for every entry in ``STAR_PARAMS``."""
    for row in STAR_PARAMS.values():
        row["vmic"] = vmic_bruntt2012(float(row["teff"]), float(row["logg"]))


_apply_bruntt_vmic_star_params()

KPF_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "doyle-kpf", "output")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def air_to_vacuum(wave_air):
    s2 = (1e4 / wave_air) ** 2
    n = (
        1.0
        + 0.0000834254
        + 0.02406147 / (130.0 - s2)
        + 0.00015998 / (38.9 - s2)
    )
    return wave_air * n


DOYLE_CENTERS_VAC = np.array([air_to_vacuum(wl) for wl, _, _, _ in DOYLE_LINES])


def _line_colors(n):
    """Distinct colors for overlaid line fits (tab20, cycles if n > 20)."""
    return [plt.cm.tab20((i % 20) / 20.0) for i in range(n)]


# ---------------------------------------------------------------------------
# Julia
# ---------------------------------------------------------------------------
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline.jl")')
flux_and_jacobian_chunk = jl.flux_and_jacobian_chunk
flux_stages_chunk = jl.flux_stages_chunk


def make_p_full(theta, free_params, fixed_p):
    p = fixed_p.copy()
    for i, name in enumerate(free_params):
        if name in PARAM_INDEX:
            p[PARAM_INDEX[name]] = theta[i]
    return p


def continuum_q(dx, c0, c1, c2):
    """Multiplicative continuum; c0 is offset from unity at dx=0 (see module docstring)."""
    return (1.0 + c0) + c1 * dx + c2 * dx**2


def get_c_from_theta(theta, free_params):
    d = dict(zip(free_params, theta))
    return (
        float(d.get("c0", 0.0)),
        float(d.get("c1", 0.0)),
        float(d.get("c2", 0.0)),
    )


def _format_theta_iterate(theta, free_params):
    d = dict(zip(free_params, theta))
    parts = []
    for k in free_params:
        if k in ("c1", "c2"):
            parts.append(f"{k}={d[k]:.6e}")
        else:
            parts.append(f"{k}={d[k]:8.3f}")
    return "  ".join(parts)


def get_dw_from_theta(theta, free_params):
    d = dict(zip(free_params, theta))
    return d.get("dw", 0.0)


def fisher_covariance(J, inv_var, prior_diag=None):
    """
    Fisher/Gauss–Newton matrix F = Jᵀ W J; optional Gaussian priors add diagonal precision:
    for a Gaussian prior term (θᵢ−μ)²/(2σ²), add 1/σ² to Fᵢᵢ.
    """
    W = inv_var
    Fisher = J.T @ (J * W[:, None])
    if prior_diag is not None:
        Fisher = Fisher + np.diag(prior_diag)
    cond = np.linalg.cond(Fisher)
    if cond > 1e12:
        print(f"    WARNING: Fisher cond ~ {cond:.2e}, using pinv for Cov")
        Cov = np.linalg.pinv(Fisher)
    else:
        try:
            Cov = np.linalg.inv(Fisher)
        except np.linalg.LinAlgError:
            Cov = np.linalg.pinv(Fisher)
    return Fisher, Cov, cond


def pair_correlation(Cov, free_params, a, b):
    ia = free_params.index(a)
    ib = free_params.index(b)
    sa = math.sqrt(max(Cov[ia, ia], 0.0))
    sb = math.sqrt(max(Cov[ib, ib], 0.0))
    if sa < 1e-20 or sb < 1e-20:
        return float("nan")
    return Cov[ia, ib] / (sa * sb)


def _lit_vsini_prior(starname):
    """Gaussian N(μ, σ²) from literature v sin i (lit_vsini, lit_vsini_err)."""
    s = STAR_PARAMS[starname]
    mu = float(s.get("lit_vsini", s["vsini"]))
    sigma = float(s.get("lit_vsini_err", s.get("vsini_err", 0.2)))
    sigma = max(sigma, 1e-6)
    return {"mu": mu, "sigma": sigma}


def fit_one_line(starname, li, file_tag="", vsini_prior=None):
    """Fit a single Doyle chunk index li (0-based).

    vsini_prior: None (uniform within bounds) or dict with mu, sigma (km/s) for MAP:
      minimize χ²_data + (v−μ)²/(2σ²)  (i.e. −log N(μ, σ²) up to a constant).
    file_tag: suffix for output filenames (e.g. '_lit_prior').
    """
    star = STAR_PARAMS[starname]
    datafile = os.path.join(KPF_DATA_DIR, f"{starname}_kpf.npz")
    data = np.load(datafile)

    wav_data_all = data["wav"]
    flux_data_all = data["flux_cn"]
    flux_err_all = data["flux_err_cn"]
    chunk_slices_all = data["chunk_slices"]

    logg = star["logg"]
    fixed_p = np.array(
        [
            float(star["teff"]),
            logg,
            float(star["feh"]),
            float(star["vmic"]),
            float(star["vsini"]),
            float(star["vmac"]),
        ]
    )

    s0, s1 = chunk_slices_all[li]
    wd_full = wav_data_all[s0:s1]
    fd_full = flux_data_all[s0:s1]
    fe_full = flux_err_all[s0:s1]

    center_vac = DOYLE_CENTERS_VAC[li]
    trim = np.abs(wd_full - center_vac) <= HALF_WIDTH
    wd = wd_full[trim]
    fd = fd_full[trim]
    fe = fe_full[trim]
    iv = 1.0 / fe**2

    x0 = center_vac
    dx = wd - x0

    free_params = FREE_PARAMS
    n_free = len(free_params)
    n_pix = len(wd)
    dof = n_pix - n_free
    ftol = 0.001 / max(dof, 1)

    theta0 = np.zeros(n_free)
    feh_lit = float(star["feh"])
    vsini_lit = (
        float(vsini_prior["mu"])
        if vsini_prior is not None
        else float(star["vsini"])
    )
    theta0[free_params.index("feh")] = float(
        np.clip(
            feh_lit + INIT_DFEH_DEX,
            PARAM_BOUNDS["feh"][0],
            PARAM_BOUNDS["feh"][1],
        )
    )
    theta0[free_params.index("vsini")] = float(
        np.clip(
            vsini_lit + INIT_DVSINI_KMS,
            PARAM_BOUNDS["vsini"][0],
            PARAM_BOUNDS["vsini"][1],
        )
    )
    theta0[free_params.index("vmac")] = float(
        np.clip(
            float(star["vmac"]),
            PARAM_BOUNDS["vmac"][0],
            PARAM_BOUNDS["vmac"][1],
        )
    )
    theta0[free_params.index("dw")] = INIT_DW
    theta0[free_params.index("c0")] = INIT_C0
    theta0[free_params.index("c1")] = INIT_C1
    theta0[free_params.index("c2")] = INIT_C2

    bounds = [PARAM_BOUNDS[name] for name in free_params]

    def compute_model_and_jacobian(theta):
        p_full = make_p_full(theta, free_params, fixed_p)
        p_arr = np.array(p_full, dtype=float)
        dw_i = get_dw_from_theta(theta, free_params)
        c0, c1, c2 = get_c_from_theta(theta, free_params)
        q = continuum_q(dx, c0, c1, c2)

        wls_jl, flux_jl, J_jl = flux_and_jacobian_chunk(
            li + 1, p_arr, R_KPF, LINELIST_NAME, HALF_WIDTH,
        )
        wav_korg = np.atleast_1d(np.asarray(wls_jl, dtype=float)).flatten()
        flux_korg = np.atleast_1d(np.asarray(flux_jl, dtype=float)).ravel()
        J_full = np.asarray(J_jl, dtype=float)
        if J_full.ndim == 1:
            J_full = J_full.reshape(-1, 6)
        if J_full.shape[0] != len(wav_korg):
            J_full = J_full.T

        wd_shifted = wd - dw_i
        spl_flux = CubicSpline(wav_korg, flux_korg)
        flux_interp = spl_flux(wd_shifted)
        d_flux_dw = -spl_flux.derivative()(wd_shifted)

        J_interp = np.zeros((n_pix, n_free))
        for j, name in enumerate(free_params):
            if name == "feh":
                J_interp[:, j] = CubicSpline(wav_korg, J_full[:, 2])(wd_shifted)
            elif name == "vsini":
                J_interp[:, j] = CubicSpline(wav_korg, J_full[:, 4])(wd_shifted)
            elif name == "vmac":
                J_interp[:, j] = CubicSpline(wav_korg, J_full[:, 5])(wd_shifted)
            elif name == "dw":
                J_interp[:, j] = d_flux_dw
            elif name == "c0":
                J_interp[:, j] = flux_interp
            elif name == "c1":
                J_interp[:, j] = dx * flux_interp
            elif name == "c2":
                J_interp[:, j] = (dx**2) * flux_interp

        for j, name in enumerate(free_params):
            if name in ("c0", "c1", "c2"):
                continue
            J_interp[:, j] *= q

        flux_model = q * flux_interp
        return flux_model, J_interp

    iter_log = {"n": 0}
    i_vsini = free_params.index("vsini")

    def chi2_and_grad(theta):
        flux_model, J_interp = compute_model_and_jacobian(theta)
        resid = fd - flux_model
        chi2_val = float(np.sum(resid**2 * iv))
        grad = -2.0 * (J_interp.T @ (iv * resid))
        if vsini_prior is not None:
            v = float(theta[i_vsini])
            mu = vsini_prior["mu"]
            sig = vsini_prior["sigma"]
            prior_neg_log = 0.5 * ((v - mu) / sig) ** 2
            chi2_val += prior_neg_log
            grad[i_vsini] += (v - mu) / (sig**2)
        chi2r = chi2_val / max(dof, 1)
        iter_log["n"] += 1
        parts = _format_theta_iterate(theta, free_params)
        print(
            f"    iter {iter_log['n']:3d}  {parts}  "
            f"chi2={chi2_val:10.1f} chi2r={chi2r:8.2f}  |grad|={np.linalg.norm(grad):.2e}"
        )
        return chi2_val, grad

    print(
        f"\n  Line li={li} ({DOYLE_LINES[li][0]:.2f} {DOYLE_LINES[li][1]})  "
        f"n_pix={n_pix} dof={dof}"
    )
    print(
        f"  vmic fixed (Bruntt+2012 eq. 2): {float(star['vmic']):.3f} km/s"
    )
    if vsini_prior is not None:
        print(
            f"  v sin i prior: N({vsini_prior['mu']:.3f}, {vsini_prior['sigma']:.3f}²) km/s "
            "(literature lit_vsini)"
        )
    print(f"  Initial: {_format_theta_iterate(theta0, free_params)}")

    t0 = time.time()
    result = minimize(
        chi2_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 200, "ftol": ftol, "gtol": 1e-9},
    )
    elapsed = time.time() - t0
    theta_best = result.x
    flux_m, J_best = compute_model_and_jacobian(theta_best)
    chi2_data = float(np.sum((fd - flux_m) ** 2 * iv))
    chi2_red_data = chi2_data / max(dof, 1)
    prior_penalty = 0.0
    if vsini_prior is not None:
        v = float(theta_best[i_vsini])
        prior_penalty = 0.5 * ((v - vsini_prior["mu"]) / vsini_prior["sigma"]) ** 2
    map_total = result.fun
    chi2_red_map_total = map_total / max(dof, 1)

    print(f"  Converged: {result.success}  ({result.message})")
    print(
        f"  χ²_data={chi2_data:.1f} χ²_red(data)={chi2_red_data:.4f}"
        + (f"  prior_term={prior_penalty:.4f}" if vsini_prior else "")
        + f"  MAP_total={map_total:.1f}  {elapsed:.1f}s"
    )
    prior_diag = None
    if vsini_prior is not None:
        prior_diag = np.zeros(n_free)
        prior_diag[i_vsini] = 1.0 / (vsini_prior["sigma"] ** 2)
    Fisher, Cov, fcond = fisher_covariance(J_best, iv, prior_diag=prior_diag)
    sigmas = np.sqrt(np.maximum(np.diag(Cov), 0.0))

    rho_vs_vm = pair_correlation(Cov, free_params, "vsini", "vmac")
    print(f"  Fisher cond ~ {fcond:.2e}  rho(vsini,vmac)={rho_vs_vm:.3f}")

    p_best_full = make_p_full(theta_best, free_params, fixed_p)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    outfile = os.path.join(OUTPUT_DIR, f"fit_{starname}_line{li}{file_tag}.npz")
    np.savez(
        outfile,
        star_id=starname,
        line_index=li,
        free_params=np.array(free_params, dtype=object),
        theta_best=theta_best,
        sigmas=sigmas,
        p_full_best=p_best_full,
        covariance=Cov,
        fisher=Fisher,
        chi2=map_total,
        chi2_data=chi2_data,
        chi2_red=chi2_red_data,
        chi2_red_data=chi2_red_data,
        chi2_red_map_total=chi2_red_map_total,
        prior_penalty=prior_penalty,
        dof=dof,
        rho_vsini_vmac=rho_vs_vm,
        vmic_fixed=float(star["vmic"]),
        fisher_cond=fcond,
        vsini_prior_mu=(vsini_prior["mu"] if vsini_prior else np.nan),
        vsini_prior_sigma=(vsini_prior["sigma"] if vsini_prior else np.nan),
    )
    print(f"  Saved {outfile}")

    plot_line_spectrum(
        starname,
        li,
        wd,
        fd,
        fe,
        p_best_full,
        theta_best,
        free_params,
        chi2_red_data,
        file_tag=file_tag,
        vsini_prior=vsini_prior,
    )

    return {
        "line_index": li,
        "theta_best": theta_best,
        "Cov": Cov,
        "Fisher": Fisher,
        "sigmas": sigmas,
        "free_params": free_params,
        "chi2_red": chi2_red_data,
        "chi2_red_map_total": chi2_red_map_total,
        "chi2_data": chi2_data,
        "chi2_map_total": map_total,
        "prior_penalty": prior_penalty,
        "chi2": map_total,
        "rho_vsini_vmac": rho_vs_vm,
        "p_full_best": p_best_full,
        "success": result.success,
        "vsini_prior": vsini_prior,
    }


def plot_line_spectrum(
    starname,
    li,
    wd,
    fd,
    fe,
    p_full,
    theta_best,
    free_params,
    chi2_red,
    file_tag="",
    vsini_prior=None,
):
    dw_i = get_dw_from_theta(theta_best, free_params)
    c0, c1, c2 = get_c_from_theta(theta_best, free_params)
    dx = wd - DOYLE_CENTERS_VAC[li]
    q = continuum_q(dx, c0, c1, c2)

    p_arr = np.array(p_full, dtype=float)
    stages_jl = flux_stages_chunk(li + 1, p_arr, R_KPF, LINELIST_NAME, HALF_WIDTH)
    wav_korg = np.atleast_1d(np.asarray(stages_jl[0], dtype=float)).flatten()
    wd_interp = wd - dw_i

    stage_labels = [
        "1. vmic only (R=inf)",
        "2. + instrumental",
        "3. + vmac",
        "4. + vsini (full)",
    ]
    stage_colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    stage_lw = [0.6, 0.6, 0.6, 0.8]

    fig, (ax, ax_res) = plt.subplots(
        2,
        1,
        figsize=(5.2, 4.6),
        height_ratios=[3.1, 1.0],
        sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    ax.plot(wd, fd, "k-", lw=0.5, label="KPF data")

    for flux_jl, label, color, lw in zip(
        stages_jl[1:], stage_labels, stage_colors, stage_lw
    ):
        flux_s = np.atleast_1d(np.asarray(flux_jl, dtype=float)).ravel()
        spl = CubicSpline(wav_korg, flux_s)
        flux_i = spl(wd_interp)
        ax.plot(wd, q * flux_i, "-", color=color, lw=lw, alpha=0.85, label=label)

    flux_s4 = np.atleast_1d(np.asarray(stages_jl[4], dtype=float)).ravel()
    model_final = q * CubicSpline(wav_korg, flux_s4)(wd_interp)
    resid = fd - model_final

    ax.plot(
        wd,
        q,
        color="#9467bd",
        ls="--",
        lw=1.05,
        alpha=0.9,
        label=r"continuum $q(\lambda)$",
    )

    line_wav_air = DOYLE_LINES[li][0]
    species = DOYLE_LINES[li][1]
    ax.axvline(DOYLE_CENTERS_VAC[li], color="green", ls="--", lw=0.7, alpha=0.7)
    ax.set_title(
        f"{line_wav_air:.1f} {species}  dw={dw_i:+.4f}  "
        f"c0={c0:.4f} c1={c1:.5f} c2={c2:.5f}",
        fontsize=8,
    )
    ax.set_ylim(-0.05, 1.15)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("flux (norm.)", fontsize=8)

    ax.legend(
        fontsize=6,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        framealpha=0.92,
    )

    ax_res.axhline(0.0, color="0.4", lw=0.4, ls="-", alpha=0.8)
    ax_res.fill_between(
        wd,
        -fe,
        fe,
        color="0.75",
        alpha=0.35,
        linewidth=0,
        label=r"$\pm 1\sigma$ flux unc.",
    )
    ax_res.plot(wd, resid, "k-", lw=0.45, label="residual")
    ymax = float(np.nanmax(np.abs(resid) + fe))
    ymax = max(ymax * 1.15, np.nanmedian(fe) * 4.0)
    ax_res.set_ylim(-ymax, ymax)
    ax_res.set_ylabel("residual", fontsize=8)
    ax_res.tick_params(labelsize=7)
    ax_res.set_xlabel(r"wavelength (vacuum Å)", fontsize=8)

    teff = p_full[0]
    feh = p_full[2]
    vmic = p_full[3]
    vsini = p_full[4]
    vmac = p_full[5]
    prior_note = ""
    if vsini_prior is not None:
        prior_note = (
            f"  MAP lit. v sin i: N({vsini_prior['mu']:.2f},{vsini_prior['sigma']:.2f})"
        )
    fig.suptitle(
        f"{starname} line {li}  Teff={teff:.0f} [Fe/H]={feh:.2f} "
        f"vmic={vmic:.2f} vsini={vsini:.2f} vmac={vmac:.2f} km/s  "
        f"chi2r(data)={chi2_red:.2f}{prior_note}",
        fontsize=9,
        y=0.98,
    )
    fig.subplots_adjust(left=0.1, right=0.78, top=0.91, bottom=0.12, hspace=0.14)
    png = os.path.join(OUTPUT_DIR, f"fit_{starname}_line{li}{file_tag}.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {png}")


def plot_corner_all_params(starname, results, file_tag=""):
    """
    One corner-style figure: all fitted Doyle line segments overlaid (same colors / style
    as vsini–vmac overlay). Diagonal: 1D Gaussian marginals. Off-diagonal:
    unfilled 68% / 95% contours from 2×2 Fisher blocks.
    """
    labels = [
        "[Fe/H]",
        r"$v\sin i$",
        r"$\zeta_{\rm RT}$",
        r"$\delta\lambda$",
        r"$c_0$",
        r"$c_1$",
        r"$c_2$",
    ]
    colors = _line_colors(len(results))
    levels_2d = [chi2.ppf(0.68, 2), chi2.ppf(0.95, 2)]
    n = len(labels)

    fig, axes = plt.subplots(n, n, figsize=(17, 17))

    for i in range(n):
        for j in range(n):
            if j > i:
                axes[i, j].axis("off")
                continue
            ax = axes[i, j]
            if i == j:
                for res, color in zip(results, colors):
                    mu = res["theta_best"].astype(float)
                    Cov = res["Cov"].astype(float)
                    Cov = 0.5 * (Cov + Cov.T)
                    sig = math.sqrt(max(Cov[i, i], 1e-20))
                    lo = mu[i] - 5.0 * sig
                    hi = mu[i] + 5.0 * sig
                    x = np.linspace(lo, hi, 200)
                    ax.plot(x, norm.pdf(x, mu[i], sig), color=color, lw=1.25, alpha=0.95)
                ax.set_yticks([])
                x_min = min(
                    res["theta_best"][i]
                    - 4.0 * math.sqrt(max(res["Cov"][i, i], 1e-20))
                    for res in results
                )
                x_max = max(
                    res["theta_best"][i]
                    + 4.0 * math.sqrt(max(res["Cov"][i, i], 1e-20))
                    for res in results
                )
                ax.set_xlim(x_min, x_max)
                if i in (1, 2):
                    ax.set_xlim(*VSINI_VMAC_LIM_KMS)
            else:
                for res, color in zip(results, colors):
                    mu = res["theta_best"].astype(float)
                    Cov = res["Cov"].astype(float)
                    Cov = 0.5 * (Cov + Cov.T)
                    idx = [j, i]
                    mu2 = mu[idx]
                    Cov2 = Cov[np.ix_(idx, idx)]
                    try:
                        invC = np.linalg.inv(Cov2)
                    except np.linalg.LinAlgError:
                        invC = np.linalg.pinv(Cov2)
                    pad_x = max(3.0 * math.sqrt(max(Cov2[0, 0], 1e-20)), 1e-6)
                    pad_y = max(3.0 * math.sqrt(max(Cov2[1, 1], 1e-20)), 1e-6)
                    gx = np.linspace(mu2[0] - pad_x, mu2[0] + pad_x, 120)
                    gy = np.linspace(mu2[1] - pad_y, mu2[1] + pad_y, 120)
                    X, Y = np.meshgrid(gx, gy)
                    dx = X - mu2[0]
                    dy = Y - mu2[1]
                    maha2 = (
                        invC[0, 0] * dx**2
                        + 2.0 * invC[0, 1] * dx * dy
                        + invC[1, 1] * dy**2
                    )
                    ax.contour(
                        X,
                        Y,
                        maha2,
                        levels=levels_2d,
                        colors=[color],
                        linewidths=[1.4, 1.0],
                        linestyles=["solid", "dashed"],
                    )
                    ax.scatter(
                        [mu2[0]],
                        [mu2[1]],
                        c=color,
                        s=22,
                        zorder=5,
                        marker="o",
                        edgecolors="k",
                        linewidths=0.35,
                    )

                xlims = []
                ylims = []
                for res in results:
                    mu = res["theta_best"].astype(float)
                    Cov = res["Cov"].astype(float)
                    Cov = 0.5 * (Cov + Cov.T)
                    Cov2 = Cov[np.ix_([j, i], [j, i])]
                    pad_x = max(3.0 * math.sqrt(max(Cov2[0, 0], 1e-20)), 1e-6)
                    pad_y = max(3.0 * math.sqrt(max(Cov2[1, 1], 1e-20)), 1e-6)
                    mu2 = mu[[j, i]]
                    xlims.append((mu2[0] - pad_x, mu2[0] + pad_x))
                    ylims.append((mu2[1] - pad_y, mu2[1] + pad_y))
                ax.set_xlim(min(a for a, _ in xlims), max(b for _, b in xlims))
                ax.set_ylim(min(a for a, _ in ylims), max(b for _, b in ylims))
                if j in (1, 2):
                    ax.set_xlim(*VSINI_VMAC_LIM_KMS)
                if i in (1, 2):
                    ax.set_ylim(*VSINI_VMAC_LIM_KMS)
                ax.grid(True, alpha=0.2)

            if i < n - 1:
                ax.set_xticklabels([])
            if j > 0:
                ax.set_yticklabels([])

    for j in range(n):
        axes[n - 1, j].set_xlabel(labels[j], fontsize=9)
    for i in range(n):
        axes[i, 0].set_ylabel(labels[i], fontsize=9)

    vmic = STAR_PARAMS[starname]["vmic"]
    prior = results[0].get("vsini_prior")
    prior_line = ""
    if prior is not None:
        prior_line = (
            f"Gaussian prior on $v\\sin i$: "
            f"$\\mathcal{{N}}({prior['mu']:.2f}, {prior['sigma']:.2f}^2)$ km/s (lit. $v\\sin i$); "
        )
    legend_handles = [
        Line2D([0], [0], color=c, lw=2, label=f"{DOYLE_LINES[r['line_index']][0]:.0f} Å")
        for r, c in zip(results, colors)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=6,
        ncol=2,
        framealpha=0.92,
    )
    fig.suptitle(
        f"{starname}  Fisher/Gaussian corners ({len(results)} Doyle lines overlaid); "
        f"{prior_line}"
        f"vmic = {vmic:.2f} km/s fixed (Bruntt+2012 eq. 2)\n"
        r"2D: 68% (solid) / 95% (dashed); diagonal: marginal PDFs",
        fontsize=12,
        y=1.01,
    )
    plt.subplots_adjust(left=0.09, bottom=0.09, right=0.98, top=0.92, wspace=0.08, hspace=0.08)

    out = os.path.join(OUTPUT_DIR, f"corner_fisher_{starname}_all_params{file_tag}.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def plot_overlay_vsini_vmac(starname, results, file_tag=""):
    """
    Single axes: vsini–vmac Fisher marginals for all fitted Doyle lines, unfilled contours
    at 68% and 95% (chi-square, 2 dof) so overlap between segments is visible.
    """
    free_params = list(results[0]["free_params"])
    i_vs = free_params.index("vsini")
    i_vm = free_params.index("vmac")

    levels = [chi2.ppf(0.68, 2), chi2.ppf(0.95, 2)]
    colors = _line_colors(len(results))

    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    vs_min, vs_max = VSINI_VMAC_LIM_KMS
    vm_min, vm_max = VSINI_VMAC_LIM_KMS

    n = 180
    vs_grid = np.linspace(vs_min, vs_max, n)
    vm_grid = np.linspace(vm_min, vm_max, n)
    VS, VM = np.meshgrid(vs_grid, vm_grid)

    for res, color, li in zip(results, colors, [r["line_index"] for r in results]):
        mu = res["theta_best"].astype(float)[[i_vs, i_vm]]
        Cov2 = res["Cov"].astype(float)[np.ix_([i_vs, i_vm], [i_vs, i_vm])]
        Cov2 = 0.5 * (Cov2 + Cov2.T)
        try:
            invC = np.linalg.inv(Cov2)
        except np.linalg.LinAlgError:
            invC = np.linalg.pinv(Cov2)
        dvs = VS - mu[0]
        dvm = VM - mu[1]
        maha2 = (
            invC[0, 0] * dvs**2
            + 2.0 * invC[0, 1] * dvs * dvm
            + invC[1, 1] * dvm**2
        )
        ax.contour(
            VS,
            VM,
            maha2,
            levels=levels,
            colors=[color],
            linewidths=[1.5, 1.0],
            linestyles=["solid", "dashed"],
        )
        ax.scatter(
            [mu[0]],
            [mu[1]],
            c=color,
            s=36,
            zorder=5,
            marker="o",
            edgecolors="k",
            linewidths=0.4,
        )
        ax.plot([], [], color=color, lw=2, label=f"{DOYLE_LINES[li][0]:.0f} Å (idx {li})")

    ax.set_xlabel(r"$v\sin i$ (km/s)", fontsize=12)
    ax.set_ylabel(r"$v_{\rm mac}$ (km/s)", fontsize=12)
    vmic = STAR_PARAMS[starname]["vmic"]
    prior = results[0].get("vsini_prior")
    prior_sub = ""
    if prior is not None:
        prior_sub = (
            f"$v\\sin i$ prior $\\mathcal{{N}}({prior['mu']:.2f},{prior['sigma']:.2f})$ km/s (lit.); "
        )
    ax.set_title(
        f"{starname}  ({prior_sub}vmic = {vmic:.2f} km/s fixed, Bruntt+2012 eq. 2)\n"
        r"Fisher marginals: 68% (solid) and 95% (dashed) contours"
    )
    ax.legend(loc="upper left", fontsize=5, ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(*VSINI_VMAC_LIM_KMS)
    ax.set_ylim(*VSINI_VMAC_LIM_KMS)

    out = os.path.join(OUTPUT_DIR, f"corner_fisher_{starname}_vsini_vmac_overlay{file_tag}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def print_summary_table(starname, results):
    print("\n" + "=" * 100)
    print(f"SUMMARY  {starname}  (independent lines)")
    prior = results[0].get("vsini_prior") if results else None
    if prior is not None:
        print(
            f"  v sin i prior: N({prior['mu']:.3f}, {prior['sigma']:.3f}²) km/s (literature lit_vsini); "
            "chi2r = data-only reduced χ²"
        )
    print("=" * 100)
    vmic_fix = float(STAR_PARAMS[starname]["vmic"])
    hdr = (
        f"{'li':>4} {'lam':>8} {'feh':>7} {'vmic':>6} {'vsini':>6} {'vmac':>6} "
        f"{'chi2r':>7} {'dw':>8} {'rho_vs_vm':>9}"
    )
    print(f"  vmic fixed (Bruntt+2012 eq. 2): {vmic_fix:.3f} km/s")
    print(hdr)
    print("-" * len(hdr))
    for res in results:
        li = res["line_index"]
        th = res["theta_best"]
        fp = res["free_params"]
        d = dict(zip(fp, th))
        lam = DOYLE_LINES[li][0]
        print(
            f"{li:4d} {lam:8.2f} {d['feh']:7.3f} {vmic_fix:6.2f} {d['vsini']:6.2f} "
            f"{d['vmac']:6.2f} {res['chi2_red']:7.2f} {d['dw']:8.4f} "
            f"{res['rho_vsini_vmac']:9.3f}"
        )
    print("=" * 100 + "\n")


def run_star(starname, file_tag="", vsini_prior=None, line_indices=None):
    indices = line_indices if line_indices is not None else FE_LINE_INDICES
    results = []
    for li in indices:
        results.append(
            fit_one_line(starname, li, file_tag=file_tag, vsini_prior=vsini_prior)
        )
    print_summary_table(starname, results)
    plot_corner_all_params(starname, results, file_tag=file_tag)
    plot_overlay_vsini_vmac(starname, results, file_tag=file_tag)
    return results


def main():
    parser = argparse.ArgumentParser(description="Per-line KPF fits + Fisher corners")
    parser.add_argument("--stars", nargs="*", default=None)
    parser.add_argument(
        "--stars-from-kpf-sample",
        choices=["doyle", "astero"],
        default=None,
        help=(
            "Fit every KIC in this velocimeter sample.csv subset with KPF L1+L2 on disk "
            "(doyle: in_Doyle; astero: sample=ASTERO). See doyle_kpf_discover.discover_kpf_targets. "
            "Ignores default --stars."
        ),
    )
    parser.add_argument(
        "--stars-from-doyle-kpf",
        action="store_true",
        help="Shortcut for --stars-from-kpf-sample doyle (backward compatibility).",
    )
    parser.add_argument(
        "--vsini-prior",
        choices=["none", "lit"],
        default="none",
        help=(
            "none: least-squares in bounds. lit: MAP with Gaussian prior on v sin i "
            "using lit_vsini and lit_vsini_err (sample.csv / STAR_PARAMS). "
            "Outputs get filename suffix _lit_prior."
        ),
    )
    parser.add_argument(
        "--line-indices",
        type=int,
        nargs="*",
        default=None,
        metavar="LI",
        help=(
            "Doyle line indices (0-based) to fit; default: all 20 Doyle lines "
            f"(indices 0–{N_DOYLE_LINES - 1}). Example: --line-indices 6 10"
        ),
    )
    args = parser.parse_args()

    # Velocimeter sample.csv fills STAR_PARAMS for Doyle KICs not in doyle_tables.STARS
    # (needed for run_parallel_doyle_sample.sh, which passes --stars one KIC at a time).
    _dk = os.path.join(os.path.dirname(__file__), "..", "doyle-kpf")
    if _dk not in sys.path:
        sys.path.insert(0, _dk)
    from doyle_kpf_discover import discover_kpf_targets, load_star_params_map_from_sample

    for _sid, _p in load_star_params_map_from_sample(subset="astero").items():
        STAR_PARAMS.setdefault(_sid, _p)

    _apply_bruntt_vmic_star_params()

    if args.stars_from_doyle_kpf and args.stars_from_kpf_sample is not None:
        parser.error("use either --stars-from-doyle-kpf or --stars-from-kpf-sample, not both")
    discover_subset = None
    if args.stars_from_doyle_kpf:
        discover_subset = "doyle"
    elif args.stars_from_kpf_sample is not None:
        discover_subset = args.stars_from_kpf_sample

    if discover_subset is not None:
        stars = discover_kpf_targets(subset=discover_subset)
        print(f"--stars-from-kpf-sample {discover_subset}: {stars}")
    elif args.stars:
        stars = args.stars
    else:
        stars = ["KIC7970740", "KIC4914923"]
    for sid in stars:
        if sid not in STAR_PARAMS:
            print(f"WARNING: {sid} not in STAR_PARAMS, skip")
            continue
        datafile = os.path.join(KPF_DATA_DIR, f"{sid}_kpf.npz")
        if not os.path.exists(datafile):
            print(f"WARNING: no data {datafile}, skip")
            continue
        print(f"\n########## {sid} ##########")
        vsini_prior = None
        file_tag = ""
        if args.vsini_prior == "lit":
            vsini_prior = _lit_vsini_prior(sid)
            file_tag = "_lit_prior"
            print(
                f"Mode: MAP with literature v sin i prior (lit_vsini): "
                f"mu={vsini_prior['mu']:.3f} sigma={vsini_prior['sigma']:.3f} km/s"
            )
        bad = [
            li
            for li in (args.line_indices or [])
            if li < 0 or li >= len(DOYLE_LINES)
        ]
        if bad:
            parser.error(f"--line-indices out of range [0, {len(DOYLE_LINES)-1}]: {bad}")
        line_indices = args.line_indices if args.line_indices else None
        run_star(
            sid,
            file_tag=file_tag,
            vsini_prior=vsini_prior,
            line_indices=line_indices,
        )


if __name__ == "__main__":
    main()
