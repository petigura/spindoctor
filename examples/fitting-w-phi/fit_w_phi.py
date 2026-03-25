"""
Per-line KPF fits with W–φ broadening reparameterization (Doyle Fe I windows).

Broadening is parameterized by total width W and mix angle φ (first quadrant):

  v sin i = W sin φ,   v_mac = W cos φ,   W = √(v sin i² + v_mac²),

with φ ∈ [ε, π/2 − ε] (see PHI_EPS) so the Jacobian stays finite at the axes.
Both components are nonnegative; vmic is fixed to Doyle et al. (2014) Table 3.

Free parameters per segment: feh, W, φ, dw, c0, c1, c2.
The Julia pipeline still differentiates w.r.t. (vsini, vmac); the chain rule combines
columns for ∂f/∂W and ∂f/∂φ.

Fisher covariance is accumulated in (W, φ); for comparison with (v sin i, v_mac)
plots, the script applies the delta-method Jacobian at the best fit to push the
2×2 block to (v sin i, v_mac).

Run from this directory:
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \\
        python -u fit_w_phi.py --stars KIC7970740

Optional extra filename suffix (after any ``_doyle_prior``):
    --output-suffix run1

Gaussian prior on v sin i (Doyle Table 3):
    fit_w_phi.py --vsini-prior doyle --stars KIC7970740

Prior gradient uses ∂(v sin i)/∂W and ∂(v sin i)/∂φ; Fisher adds a rank-one
Gauss–Newton term on (W, φ). Outputs use suffix ``_doyle_prior`` when enabled.
"""

import os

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

from doyle_tables import DOYLE_LINES, STARS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARAM_NAMES = ["teff", "logg", "feh", "vmic", "vsini", "vmac"]
PARAM_INDEX = {name: i for i, name in enumerate(PARAM_NAMES)}

FE_LINE_INDICES = [6, 10, 11, 18]
FREE_PARAMS = ["feh", "W", "phi", "dw", "c0", "c1", "c2"]
R_KPF = 92_000
HALF_WIDTH = 0.5
LINELIST_NAME = "doyle"

# First-quadrant (nonnegative) vsini/vmac consistent with a [0, 6] km/s box per component
VSINI_VMAC_LIM_KMS = (-6.0, 6.0)  # overlay axes (same as independent-lines plots)
PHI_EPS = 1e-4
W_MAX = 6.0 * math.sqrt(2.0)  # corner (6, 6) in the nonnegative quadrant
CORNER_W_LIM = (0.0, W_MAX)
CORNER_PHI_LIM = (PHI_EPS, 0.5 * math.pi - PHI_EPS)

PARAM_BOUNDS = {
    "feh": (-0.5, 0.5),
    "W": (1e-8, W_MAX),
    "phi": (PHI_EPS, 0.5 * math.pi - PHI_EPS),
    "dw": (-0.04, 0.04),
    "c0": (0.75, 1.25),
    "c1": (-5.0, 5.0),
    "c2": (-80.0, 80.0),
}

STAR_PARAMS = {s["id"]: s for s in STARS}
STAR_PARAMS["KIC8006161"] = {
    "id": "KIC8006161",
    "teff": 5488,
    "logg": 4.50,
    "vmic": 0.90,
    "vsini": 0.5,
    "vsini_err": 0.5,
    "vmac": 2.0,
    "feh": 0.34,
}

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


def w_phi_to_vsini_vmac(W, phi):
    """vsini = W sin φ, vmac = W cos φ (km/s)."""
    return W * math.sin(phi), W * math.cos(phi)


def jacobian_wphi_to_vs_vm(W, phi):
    """2×2 ∂(vsini, vmac) / ∂(W, phi)."""
    s, c = math.sin(phi), math.cos(phi)
    return np.array([[s, W * c], [c, -W * s]], dtype=float)


def cov_vsini_vmac_from_w_phi(Cov, theta, free_params):
    """Delta-method 2×2 covariance in (vsini, vmac) from (W, φ) block."""
    iW = free_params.index("W")
    ip = free_params.index("phi")
    W, phi = float(theta[iW]), float(theta[ip])
    J = jacobian_wphi_to_vs_vm(W, phi)
    idx = [iW, ip]
    Cwp = Cov[np.ix_(idx, idx)]
    return J @ Cwp @ J.T


def mean_vsini_vmac_from_theta(theta, free_params):
    d = dict(zip(free_params, theta))
    W, phi = float(d["W"]), float(d["phi"])
    return w_phi_to_vsini_vmac(W, phi)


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
    d = dict(zip(free_params, theta))
    if "feh" in d:
        p[PARAM_INDEX["feh"]] = d["feh"]
    if "W" in d and "phi" in d:
        vs, vm = w_phi_to_vsini_vmac(float(d["W"]), float(d["phi"]))
        p[PARAM_INDEX["vsini"]] = vs
        p[PARAM_INDEX["vmac"]] = vm
    return p


def continuum_q(dx, c0, c1, c2):
    return c0 + c1 * dx + c2 * dx**2


def get_c_from_theta(theta, free_params):
    d = dict(zip(free_params, theta))
    return d.get("c0", 1.0), d.get("c1", 0.0), d.get("c2", 0.0)


def get_dw_from_theta(theta, free_params):
    d = dict(zip(free_params, theta))
    return d.get("dw", 0.0)


def fisher_covariance(J, inv_var, prior_diag=None, prior_outer=None):
    """
    Fisher/Gauss–Newton F = Jᵀ W J; optional diagonal priors; optional rank-one
    prior_outer = (sigma, indices, g) with F[np.ix_(ix,ix)] += (1/σ²) g gᵀ.
    """
    W = inv_var
    Fisher = J.T @ (J * W[:, None])
    if prior_diag is not None:
        Fisher = Fisher + np.diag(prior_diag)
    if prior_outer is not None:
        sigma, ix, g = prior_outer
        g = np.asarray(g, dtype=float).ravel()
        Fisher[np.ix_(ix, ix)] += (1.0 / (sigma**2)) * np.outer(g, g)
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


def rho_from_2x2(C2):
    s0 = math.sqrt(max(C2[0, 0], 0.0))
    s1 = math.sqrt(max(C2[1, 1], 0.0))
    if s0 < 1e-20 or s1 < 1e-20:
        return float("nan")
    return C2[0, 1] / (s0 * s1)


def _doyle_vsini_prior(starname):
    s = STAR_PARAMS[starname]
    mu = float(s["vsini"])
    sigma = float(s.get("vsini_err", 0.1))
    sigma = max(sigma, 1e-6)
    return {"mu": mu, "sigma": sigma}


def fit_one_line(starname, li, file_tag="", vsini_prior=None):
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

    vs0 = abs(float(fixed_p[PARAM_INDEX["vsini"]]))
    vm0 = abs(float(fixed_p[PARAM_INDEX["vmac"]]))
    W0 = math.hypot(vs0, vm0)
    if W0 < 1e-12:
        phi0 = 0.25 * math.pi
    else:
        phi0 = math.atan2(vs0, vm0)
    phi0 = float(np.clip(phi0, PHI_EPS + 1e-6, 0.5 * math.pi - PHI_EPS - 1e-6))

    theta0 = np.array(
        [
            fixed_p[PARAM_INDEX[name]] if name in PARAM_INDEX else 0.0
            for name in free_params
        ]
    )
    theta0[free_params.index("feh")] = float(fixed_p[PARAM_INDEX["feh"]])
    theta0[free_params.index("W")] = W0
    theta0[free_params.index("phi")] = phi0
    theta0[free_params.index("c0")] = 1.0
    theta0[free_params.index("c1")] = 0.0
    theta0[free_params.index("c2")] = 0.0
    theta0[free_params.index("dw")] = 0.0

    bounds = [PARAM_BOUNDS[name] for name in free_params]
    i_W = free_params.index("W")
    i_phi = free_params.index("phi")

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

        J_vs = CubicSpline(wav_korg, J_full[:, 4])(wd_shifted)
        J_vm = CubicSpline(wav_korg, J_full[:, 5])(wd_shifted)
        W_i, phi_i = float(theta[i_W]), float(theta[i_phi])
        s, c = math.sin(phi_i), math.cos(phi_i)
        dvs_dW, dvs_dphi = s, W_i * c
        dvm_dW, dvm_dphi = c, -W_i * s
        J_W = J_vs * dvs_dW + J_vm * dvm_dW
        J_phi = J_vs * dvs_dphi + J_vm * dvm_dphi

        J_interp = np.zeros((n_pix, n_free))
        for j, name in enumerate(free_params):
            if name == "feh":
                J_interp[:, j] = CubicSpline(wav_korg, J_full[:, 2])(wd_shifted)
            elif name == "W":
                J_interp[:, j] = J_W
            elif name == "phi":
                J_interp[:, j] = J_phi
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

    def chi2_and_grad(theta):
        flux_model, J_interp = compute_model_and_jacobian(theta)
        resid = fd - flux_model
        chi2_val = float(np.sum(resid**2 * iv))
        grad = -2.0 * (J_interp.T @ (iv * resid))
        if vsini_prior is not None:
            W_i, phi_i = float(theta[i_W]), float(theta[i_phi])
            v = W_i * math.sin(phi_i)
            mu = vsini_prior["mu"]
            sig = vsini_prior["sigma"]
            prior_neg_log = 0.5 * ((v - mu) / sig) ** 2
            chi2_val += prior_neg_log
            dv_dW = math.sin(phi_i)
            dv_dphi = W_i * math.cos(phi_i)
            fac = (v - mu) / (sig**2)
            grad[i_W] += fac * dv_dW
            grad[i_phi] += fac * dv_dphi
        chi2r = chi2_val / max(dof, 1)
        iter_log["n"] += 1
        vals = dict(zip(free_params, theta))
        vs_d, vm_d = w_phi_to_vsini_vmac(vals["W"], vals["phi"])
        parts = (
            f"feh={vals['feh']:8.3f}  W={vals['W']:8.3f}  phi={vals['phi']:8.4f}  "
            f"vs={vs_d:6.3f} vm={vm_d:6.3f}  "
            f"dw={vals['dw']:8.4f}  c0={vals['c0']:6.3f}  c1={vals['c1']:6.2f}  c2={vals['c2']:6.1f}"
        )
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
        f"  vmic fixed (Doyle Table 3): {float(star['vmic']):.3f} km/s"
    )
    if vsini_prior is not None:
        print(
            f"  v sin i prior: N({vsini_prior['mu']:.3f}, {vsini_prior['sigma']:.3f}²) km/s "
            "(Doyle Table 3)"
        )
    print(f"  Initial: {dict(zip(free_params, theta0))}")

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
        W_i, phi_i = float(theta_best[i_W]), float(theta_best[i_phi])
        v = W_i * math.sin(phi_i)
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
    prior_outer = None
    if vsini_prior is not None:
        W_i, phi_i = float(theta_best[i_W]), float(theta_best[i_phi])
        g = np.array(
            [math.sin(phi_i), W_i * math.cos(phi_i)],
            dtype=float,
        )
        prior_outer = (vsini_prior["sigma"], [i_W, i_phi], g)

    Fisher, Cov, fcond = fisher_covariance(
        J_best, iv, prior_diag=prior_diag, prior_outer=prior_outer
    )
    sigmas = np.sqrt(np.maximum(np.diag(Cov), 0.0))

    rho_W_phi = pair_correlation(Cov, free_params, "W", "phi")
    Cov_vm = cov_vsini_vmac_from_w_phi(Cov, theta_best, free_params)
    rho_vs_vm = rho_from_2x2(Cov_vm)
    print(
        f"  Fisher cond ~ {fcond:.2e}  rho(W,phi)={rho_W_phi:.3f}  "
        f"rho(vsini,vmac)|delta={rho_vs_vm:.3f}"
    )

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
        covariance_vsini_vmac=Cov_vm,
        fisher=Fisher,
        chi2=map_total,
        chi2_data=chi2_data,
        chi2_red=chi2_red_data,
        chi2_red_data=chi2_red_data,
        chi2_red_map_total=chi2_red_map_total,
        prior_penalty=prior_penalty,
        dof=dof,
        rho_W_phi=rho_W_phi,
        rho_vsini_vmac=rho_vs_vm,
        vmic_fixed=float(star["vmic"]),
        fisher_cond=fcond,
        vsini_prior_mu=(vsini_prior["mu"] if vsini_prior else np.nan),
        vsini_prior_sigma=(vsini_prior["sigma"] if vsini_prior else np.nan),
        phi_eps=PHI_EPS,
    )
    print(f"  Saved {outfile}")

    plot_line_spectrum(
        starname,
        li,
        wd,
        fd,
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
        "Cov_vsini_vmac": Cov_vm,
        "Fisher": Fisher,
        "sigmas": sigmas,
        "free_params": free_params,
        "chi2_red": chi2_red_data,
        "chi2_red_map_total": chi2_red_map_total,
        "chi2_data": chi2_data,
        "chi2_map_total": map_total,
        "prior_penalty": prior_penalty,
        "chi2": map_total,
        "rho_W_phi": rho_W_phi,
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

    fig, ax = plt.subplots(figsize=(5, 3.5))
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
    ax.plot(wd, resid + 0.1, "b-", lw=0.3, alpha=0.5)
    ax.axhline(0.1, color="b", ls=":", lw=0.3, alpha=0.3)

    line_wav_air = DOYLE_LINES[li][0]
    species = DOYLE_LINES[li][1]
    ax.axvline(DOYLE_CENTERS_VAC[li], color="green", ls="--", lw=0.7, alpha=0.7)
    ax.set_title(
        f"{line_wav_air:.1f} {species}  dw={dw_i:+.4f}  "
        f"c0={c0:.3f} c1={c1:.2f} c2={c2:.1f}",
        fontsize=8,
    )
    ax.set_ylim(-0.05, 1.15)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc="lower left")

    teff = p_full[0]
    feh = p_full[2]
    vmic = p_full[3]
    vsini = p_full[4]
    vmac = p_full[5]
    prior_note = ""
    if vsini_prior is not None:
        prior_note = (
            f"  MAP prior v sin i: N({vsini_prior['mu']:.2f},{vsini_prior['sigma']:.2f})"
        )
    fig.suptitle(
        f"{starname} line {li}  Teff={teff:.0f} [Fe/H]={feh:.2f} "
        f"vmic={vmic:.2f} vsini={vsini:.2f} vmac={vmac:.2f} km/s  "
        f"chi2r(data)={chi2_red:.2f}{prior_note}",
        fontsize=9,
    )
    fig.tight_layout()
    png = os.path.join(OUTPUT_DIR, f"fit_{starname}_line{li}{file_tag}.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {png}")


def plot_corner_all_params(starname, results, file_tag=""):
    labels = [
        "[Fe/H]",
        r"$W$ (km/s)",
        r"$\phi$ (rad)",
        r"$\delta\lambda$",
        r"$c_0$",
        r"$c_1$",
        r"$c_2$",
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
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
                if i == 1:
                    ax.set_xlim(*CORNER_W_LIM)
                elif i == 2:
                    ax.set_xlim(*CORNER_PHI_LIM)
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
                    dx_ = X - mu2[0]
                    dy_ = Y - mu2[1]
                    maha2 = (
                        invC[0, 0] * dx_**2
                        + 2.0 * invC[0, 1] * dx_ * dy_
                        + invC[1, 1] * dy_**2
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
                if j == 1:
                    ax.set_xlim(*CORNER_W_LIM)
                if i == 1:
                    ax.set_ylim(*CORNER_W_LIM)
                if j == 2:
                    ax.set_xlim(*CORNER_PHI_LIM)
                if i == 2:
                    ax.set_ylim(*CORNER_PHI_LIM)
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
            f"$\\mathcal{{N}}({prior['mu']:.2f}, {prior['sigma']:.2f}^2)$ km/s (Doyle Table 3); "
        )
    legend_handles = [
        Line2D([0], [0], color=c, lw=2, label=f"{DOYLE_LINES[r['line_index']][0]:.0f} Å")
        for r, c in zip(results, colors)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=9,
        framealpha=0.92,
    )
    fig.suptitle(
        f"{starname}  Fisher/Gaussian corners (W–φ reparam; four segments overlaid); "
        f"{prior_line}"
        f"vmic = {vmic:.2f} km/s fixed (Doyle Table 3)\n"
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
    vsini–vmac plane using delta-method covariance from (W, φ) at each best fit.
    """
    levels = [chi2.ppf(0.68, 2), chi2.ppf(0.95, 2)]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    vs_min, vs_max = VSINI_VMAC_LIM_KMS
    vm_min, vm_max = VSINI_VMAC_LIM_KMS

    n = 180
    vs_grid = np.linspace(vs_min, vs_max, n)
    vm_grid = np.linspace(vm_min, vm_max, n)
    VS, VM = np.meshgrid(vs_grid, vm_grid)

    for res, color, li in zip(results, colors, [r["line_index"] for r in results]):
        p_full = res["p_full_best"]
        mu = np.array([p_full[PARAM_INDEX["vsini"]], p_full[PARAM_INDEX["vmac"]]], dtype=float)
        Cov2 = res["Cov_vsini_vmac"].astype(float)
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
            f"$v\\sin i$ prior $\\mathcal{{N}}({prior['mu']:.2f},{prior['sigma']:.2f})$ km/s; "
        )
    ax.set_title(
        f"{starname}  ({prior_sub}vmic = {vmic:.2f} km/s fixed, Doyle Table 3)\n"
        r"Delta-method Fisher in $(v\sin i, v_{\rm mac})$ from $(W,\phi)$: "
        r"68% (solid) and 95% (dashed)"
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(*VSINI_VMAC_LIM_KMS)
    ax.set_ylim(*VSINI_VMAC_LIM_KMS)

    out = os.path.join(OUTPUT_DIR, f"corner_fisher_{starname}_vsini_vmac_overlay{file_tag}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def print_summary_table(starname, results):
    print("\n" + "=" * 110)
    print(f"SUMMARY  {starname}  (W–φ reparameterization, independent lines)")
    prior = results[0].get("vsini_prior") if results else None
    if prior is not None:
        print(
            f"  v sin i prior: N({prior['mu']:.3f}, {prior['sigma']:.3f}²) km/s (Doyle Table 3); "
            "chi2r = data-only reduced χ²"
        )
    print("=" * 110)
    vmic_fix = float(STAR_PARAMS[starname]["vmic"])
    hdr = (
        f"{'li':>4} {'lam':>8} {'feh':>7} {'W':>6} {'phi':>8} {'vsini':>6} {'vmac':>6} "
        f"{'chi2r':>7} {'dw':>8} {'rho_Wphi':>8} {'rho_vsvm':>8}"
    )
    print(f"  vmic fixed (Doyle T3): {vmic_fix:.3f} km/s")
    print(hdr)
    print("-" * len(hdr))
    for res in results:
        li = res["line_index"]
        th = res["theta_best"]
        fp = res["free_params"]
        d = dict(zip(fp, th))
        lam = DOYLE_LINES[li][0]
        vs, vm = mean_vsini_vmac_from_theta(th, fp)
        print(
            f"{li:4d} {lam:8.2f} {d['feh']:7.3f} {d['W']:6.2f} {d['phi']:8.4f} "
            f"{vs:6.2f} {vm:6.2f} {res['chi2_red']:7.2f} {d['dw']:8.4f} "
            f"{res['rho_W_phi']:8.3f} {res['rho_vsini_vmac']:8.3f}"
        )
    print("=" * 110 + "\n")


def run_star(starname, file_tag="", vsini_prior=None):
    results = []
    for li in FE_LINE_INDICES:
        results.append(
            fit_one_line(starname, li, file_tag=file_tag, vsini_prior=vsini_prior)
        )
    print_summary_table(starname, results)
    plot_corner_all_params(starname, results, file_tag=file_tag)
    plot_overlay_vsini_vmac(starname, results, file_tag=file_tag)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Per-line KPF fits with W–φ broadening + Fisher corners"
    )
    parser.add_argument("--stars", nargs="*", default=None)
    parser.add_argument(
        "--vsini-prior",
        choices=["none", "doyle"],
        default="none",
        help=(
            "none: least-squares in bounds. doyle: MAP with Gaussian prior on v sin i "
            "using Doyle et al. (2014) Table 3 (vsini, vsini_err). "
            "Outputs get filename suffix _doyle_prior."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Extra suffix for npz/png/corner filenames (e.g. run1). Leading/trailing underscores optional.",
    )
    args = parser.parse_args()

    extra_tag = args.output_suffix.strip().strip("_")
    if extra_tag:
        extra_tag = "_" + extra_tag

    stars = args.stars or ["KIC7970740", "KIC4914923"]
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
        if args.vsini_prior == "doyle":
            vsini_prior = _doyle_vsini_prior(sid)
            file_tag = "_doyle_prior"
            print(
                f"Mode: MAP with Doyle Table 3 prior on v sin i: "
                f"mu={vsini_prior['mu']:.3f} sigma={vsini_prior['sigma']:.3f} km/s"
            )
        file_tag = file_tag + extra_tag
        run_star(sid, file_tag=file_tag, vsini_prior=vsini_prior)


if __name__ == "__main__":
    main()
