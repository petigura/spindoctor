"""
Mode-based vsini/vmac fitting of KPF spectra with configurable linelists.

Supports three modes controlling linelist, window width, line selection, and
free parameters:

  vald      -- Full VALD linelist, ±3.0 Å, 20 lines, free: Teff, [Fe/H], vsini, vmac
  doyle     -- Doyle Table 1 only, ±0.5 Å, 20 lines, free: Teff, [Fe/H], vsini, vmac
  doyle_fe  -- Doyle Table 1 only, ±0.5 Å, 4 Fe I lines, free: [Fe/H], vsini, vmac, dw0-dw3 (±0.04 Å)

Usage (run from examples/compare-linelists/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
        python -u fit_kpf.py --mode doyle --stars KIC7970740
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import argparse
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d, CubicSpline
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# ---------------------------------------------------------------------------
# Parameter mapping
# ---------------------------------------------------------------------------
PARAM_NAMES = ["teff", "logg", "feh", "vmic", "vsini", "vmac"]
PARAM_INDEX = {name: i for i, name in enumerate(PARAM_NAMES)}

PARAM_BOUNDS = {
    "teff": (4800, 6500),
    "feh": (-0.5, 0.5),
    "vsini": (0.1, 30.0),
    "vmac": (0.5, 15.0),
    "dw0": (-0.04, 0.04),
    "dw1": (-0.04, 0.04),
    "dw2": (-0.04, 0.04),
    "dw3": (-0.04, 0.04),
}


def make_p_full(theta, free_params, fixed_p):
    """Insert free-parameter values into a full 6-element parameter vector."""
    p = fixed_p.copy()
    for i, name in enumerate(free_params):
        if name in PARAM_INDEX:
            p[PARAM_INDEX[name]] = theta[i]
    return p


def get_dw_from_theta(theta, free_params):
    """Extract dw0, dw1, dw2, dw3 from theta for doyle_fe mode."""
    return [theta[i] for i, name in enumerate(free_params) if name.startswith("dw")]


def get_j_cols(free_params):
    """Jacobian column indices corresponding to free parameters (6-param pipeline)."""
    return [PARAM_INDEX[name] for name in free_params if name in PARAM_INDEX]


def air_to_vacuum(wave_air):
    s2 = (1e4 / wave_air) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wave_air * n


# Vacuum line centers for all 20 Doyle lines
DOYLE_CENTERS_VAC = np.array([air_to_vacuum(wl) for wl, _, _, _ in DOYLE_LINES])

# ---------------------------------------------------------------------------
# Mode configurations
# ---------------------------------------------------------------------------
MODE_CONFIGS = {
    "vald": {
        "linelist_name": "vald",
        "half_width": 3.0,
        "line_indices": list(range(20)),
        "free_params": ["teff", "feh", "vsini", "vmac"],
    },
    "doyle": {
        "linelist_name": "doyle",
        "half_width": 0.5,
        "line_indices": list(range(20)),
        "free_params": ["teff", "feh", "vsini", "vmac"],
    },
    "doyle_fe": {
        "linelist_name": "doyle",
        "half_width": 0.5,
        "line_indices": [6, 10, 11, 18],
        "free_params": ["feh", "vsini", "vmac", "dw0", "dw1", "dw2", "dw3"],
    },
}

# ---------------------------------------------------------------------------
# Julia setup
# ---------------------------------------------------------------------------
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline.jl")')
flux_and_jacobian_chunk = jl.flux_and_jacobian_chunk
flux_stages_chunk = jl.flux_stages_chunk

R_KPF = 92_000

STAR_PARAMS = {s["id"]: s for s in STARS}
STAR_PARAMS["KIC8006161"] = {
    "id": "KIC8006161", "teff": 5488, "logg": 4.50,
    "vmic": 0.90, "vsini": 0.5, "vsini_err": 0.5, "vmac": 2.0, "feh": 0.34,
}

KPF_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "doyle-kpf", "output")


# ---------------------------------------------------------------------------
# Fitter
# ---------------------------------------------------------------------------
def fit_star(starname, mode_name):
    cfg = MODE_CONFIGS[mode_name]
    free_params = cfg["free_params"]
    line_indices = cfg["line_indices"]
    linelist_name = cfg["linelist_name"]
    half_width = cfg["half_width"]
    j_cols = get_j_cols(free_params)
    n_free = len(free_params)

    star = STAR_PARAMS[starname]
    datafile = os.path.join(KPF_DATA_DIR, f"{starname}_kpf.npz")
    data = np.load(datafile)

    wav_data_all = data["wav"]
    flux_data_all = data["flux_cn"]
    flux_err_all = data["flux_err_cn"]
    chunk_slices_all = data["chunk_slices"]

    logg = star["logg"]
    vmic = star["vmic"]

    fixed_p = np.array([
        float(star["teff"]), logg, float(star["feh"]),
        vmic, float(star["vsini"]), float(star["vmac"]),
    ])

    data_chunks = []
    err_chunks = []
    inv_var_chunks = []
    wav_data_chunks = []

    for li in line_indices:
        s0, s1 = chunk_slices_all[li]
        wd = wav_data_all[s0:s1]
        fd = flux_data_all[s0:s1]
        fe = flux_err_all[s0:s1]

        center_vac = DOYLE_CENTERS_VAC[li]
        trim = np.abs(wd - center_vac) <= half_width
        wav_data_chunks.append(wd[trim])
        data_chunks.append(fd[trim])
        err_chunks.append(fe[trim])
        inv_var_chunks.append(1.0 / fe[trim]**2)

    n_chunks = len(line_indices)
    use_wl_shift = mode_name == "doyle_fe"

    def compute_model_and_jacobian(theta):
        p_full = make_p_full(theta, free_params, fixed_p)
        p_arr = np.array(p_full, dtype=float)
        dw_list = get_dw_from_theta(theta, free_params) if use_wl_shift else []

        model_chunks_out = []
        J_chunks_out = []
        scale_factors = []

        for ci, li in enumerate(line_indices):
            wls_jl, flux_jl, J_jl = flux_and_jacobian_chunk(
                li + 1, p_arr, R_KPF, linelist_name, half_width,
            )
            wav_korg = np.atleast_1d(np.asarray(wls_jl, dtype=float)).flatten()
            flux_korg = np.atleast_1d(np.asarray(flux_jl, dtype=float)).ravel()
            J_full = np.asarray(J_jl, dtype=float)
            if J_full.ndim == 1:
                J_full = J_full.reshape(-1, 6)
            if J_full.shape[0] != len(wav_korg):
                J_full = J_full.T

            wd = wav_data_chunks[ci]
            dw_i = dw_list[ci] if use_wl_shift else 0.0
            wd_shifted = wd - dw_i  # interpolate model at shifted wavelengths

            if use_wl_shift:
                spl_flux = CubicSpline(wav_korg, flux_korg)
                flux_model = spl_flux(wd_shifted)
                # d(flux)/d(dw) = -d(flux)/d(w) at w=wd_shifted
                d_flux_dw = -spl_flux.derivative()(wd_shifted)
            else:
                f_interp = interp1d(wav_korg, flux_korg, kind="cubic",
                                    bounds_error=False, fill_value=1.0)
                flux_model = f_interp(wd_shifted)

            J_interp = np.zeros((len(wd), n_free))
            if use_wl_shift:
                for j, jcol in enumerate([2, 4, 5]):  # feh, vsini, vmac
                    spl_j = CubicSpline(wav_korg, J_full[:, jcol])
                    J_interp[:, j] = spl_j(wd_shifted)
                J_interp[:, 3 + ci] = d_flux_dw  # dw_i column
            else:
                for j, col in enumerate(j_cols):
                    ji = interp1d(wav_korg, J_full[:, col], kind="cubic",
                                  bounds_error=False, fill_value=0.0)
                    J_interp[:, j] = ji(wd_shifted)

            iv = inv_var_chunks[ci]
            fd = data_chunks[ci]
            scale = np.sum(fd * flux_model * iv) / np.sum(flux_model**2 * iv)
            scale = np.clip(scale, 0.8, 1.2)

            model_chunks_out.append(scale * flux_model)
            J_chunks_out.append(scale * J_interp)
            scale_factors.append(scale)

        return model_chunks_out, J_chunks_out, scale_factors

    def chi2_and_grad(theta):
        model_chunks_out, J_chunks_out, scales = compute_model_and_jacobian(theta)
        chi2_val = 0.0
        grad = np.zeros(n_free)
        for ci in range(n_chunks):
            resid = data_chunks[ci] - model_chunks_out[ci]
            iv = inv_var_chunks[ci]
            chi2_val += float(np.sum(resid**2 * iv))
            grad -= 2.0 * (J_chunks_out[ci].T @ (iv * resid))

        n_pix = sum(len(d) for d in data_chunks)
        chi2r = chi2_val / (n_pix - n_free - n_chunks)
        iter_log["n"] += 1

        vals = {name: theta[i] for i, name in enumerate(free_params)}
        parts = "  ".join(f"{name}={vals[name]:8.3f}" for name in free_params)
        print(f"    iter {iter_log['n']:3d}  {parts}  "
              f"chi2={chi2_val:10.1f} chi2r={chi2r:8.2f}  |grad|={np.linalg.norm(grad):.2e}  "
              f"scales={np.min(scales):.3f}-{np.max(scales):.3f}")
        return chi2_val, grad

    iter_log = {"n": 0}

    theta0 = np.array([
        fixed_p[PARAM_INDEX[name]] if name in PARAM_INDEX else 0.0
        for name in free_params
    ])
    bounds = [PARAM_BOUNDS[name] for name in free_params]

    n_pix_total = sum(len(d) for d in data_chunks)
    dof = n_pix_total - n_free - n_chunks
    ftol = 0.01 / dof  # stop when delta_chi2 << 1 (ftol * chi2 ~ 0.01)

    print(f"\nFitting {starname} mode={mode_name} (logg={logg:.2f}, vmic={vmic:.2f} fixed)")
    print(f"  Free params: {free_params}")
    print(f"  Linelist: {linelist_name}, half_width: {half_width} A, "
          f"{n_chunks} chunks")
    print(f"  Lines: {[DOYLE_LINES[i][0] for i in line_indices]}")
    print(f"  Initial: {dict(zip(free_params, theta0))}")
    print(f"  dof={dof}, ftol={ftol:.2e}")

    t0 = time.time()
    result = minimize(
        chi2_and_grad, theta0, method="L-BFGS-B", jac=True,
        bounds=bounds, options={"maxiter": 150, "ftol": ftol, "gtol": 1e-8},
    )
    elapsed = time.time() - t0
    theta_best = result.x

    chi2_red = result.fun / dof

    print(f"\n  Converged: {result.success}  ({result.message})")
    print(f"  Best: {dict(zip(free_params, theta_best))}")
    print(f"  chi2={result.fun:.1f} chi2_red={chi2_red:.4f}, {elapsed:.1f}s, {iter_log['n']} evals")

    _, J_best_chunks, scales_best = compute_model_and_jacobian(theta_best)
    W = np.concatenate(inv_var_chunks)
    J_cat = np.concatenate(J_best_chunks, axis=0)
    Fisher = J_cat.T @ (J_cat * W[:, None])
    Cov = np.linalg.inv(Fisher)
    sigmas = np.sqrt(np.diag(Cov))

    print(f"\n  {'Param':<8s}  {'Best':>10s}  {'Sigma':>8s}")
    print(f"  {'-'*30}")
    for i, name in enumerate(free_params):
        print(f"  {name:<8s}  {theta_best[i]:10.4f}  {sigmas[i]:8.4f}")

    p_best_full = make_p_full(theta_best, free_params, fixed_p)

    outfile = f"output/fit_{starname}_{mode_name}.npz"
    save_dict = dict(
        star_id=starname, mode=mode_name, R=R_KPF,
        free_params=free_params,
        theta_best=theta_best, sigmas=sigmas,
        p_full_best=p_best_full,
        covariance=Cov, fisher=Fisher,
        chi2=result.fun, chi2_red=chi2_red,
        scale_factors=np.array(scales_best),
        line_indices=np.array(line_indices),
    )
    if mode_name == "doyle_fe":
        save_dict["wl_shifts"] = np.array(get_dw_from_theta(theta_best, free_params))
    np.savez(outfile, **save_dict)
    print(f"  Saved: {outfile}")

    plot_fit(starname, mode_name, star, line_indices,
             wav_data_chunks, data_chunks, scales_best,
             p_best_full, chi2_red, half_width, linelist_name,
             theta_best=theta_best, free_params=free_params)

    best_dict = {name: theta_best[i] for i, name in enumerate(free_params)}
    best_dict.update({"id": starname, "mode": mode_name, "chi2_red": chi2_red})
    return best_dict


def plot_fit(starname, mode_name, star, line_indices,
             wav_data_chunks, data_chunks, scale_factors,
             p_best_full, chi2_red, half_width, linelist_name,
             theta_best=None, free_params=None):
    n_chunks = len(line_indices)
    ncols = min(4, n_chunks)
    nrows = math.ceil(n_chunks / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    if n_chunks == 1:
        axes_flat = [axes]
    else:
        axes_flat = np.array(axes).ravel()

    dw_list = get_dw_from_theta(theta_best, free_params) if (mode_name == "doyle_fe" and theta_best is not None and free_params is not None) else [0.0] * len(line_indices)

    stage_labels = [
        "1. vmic only (R=∞)",
        "2. + instrumental",
        "3. + vmac",
        "4. + vsini (full)",
    ]
    stage_colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    stage_lw = [0.6, 0.6, 0.6, 0.8]

    for ci, li in enumerate(line_indices):
        ax = axes_flat[ci]
        wd = wav_data_chunks[ci]
        fd = data_chunks[ci]

        p_arr = np.array(p_best_full, dtype=float)
        stages_jl = flux_stages_chunk(li + 1, p_arr, R_KPF, linelist_name, half_width)
        wav_korg = np.atleast_1d(np.asarray(stages_jl[0], dtype=float)).flatten()
        dw_i = dw_list[ci] if mode_name == "doyle_fe" else 0.0
        wd_interp = wd - dw_i

        ax.plot(wd, fd, "k-", lw=0.5, label="KPF data")

        for si, (flux_jl, label, color, lw) in enumerate(
            zip(stages_jl[1:], stage_labels, stage_colors, stage_lw)
        ):
            flux_s = np.atleast_1d(np.asarray(flux_jl, dtype=float)).ravel()
            if mode_name == "doyle_fe":
                spl = CubicSpline(wav_korg, flux_s)
                flux_interp = spl(wd_interp)
            else:
                f_interp = interp1d(wav_korg, flux_s, kind="cubic",
                                    bounds_error=False, fill_value=1.0)
                flux_interp = f_interp(wd_interp)
            ax.plot(wd, scale_factors[ci] * flux_interp, "-", color=color, lw=lw,
                    alpha=0.85, label=label)

        flux_s4 = np.atleast_1d(np.asarray(stages_jl[4], dtype=float)).ravel()
        flux_model = scale_factors[ci] * (
            CubicSpline(wav_korg, flux_s4)(wd_interp)
            if mode_name == "doyle_fe"
            else interp1d(wav_korg, flux_s4, kind="cubic",
                         bounds_error=False, fill_value=1.0)(wd_interp)
        )
        resid = fd - flux_model
        ax.plot(wd, resid + 0.1, "b-", lw=0.3, alpha=0.5)
        ax.axhline(0.1, color="b", ls=":", lw=0.3, alpha=0.3)

        line_wav_air, species = DOYLE_LINES[li][0], DOYLE_LINES[li][1]
        center_vac = DOYLE_CENTERS_VAC[li] + dw_list[ci]
        ax.axvline(center_vac, color="green", ls="--", lw=0.7, alpha=0.7)
        dw_str = f" dw={dw_list[ci]:+.3f}" if abs(dw_list[ci]) > 1e-6 else ""
        ax.set_title(f"{line_wav_air:.1f} {species}  s={scale_factors[ci]:.3f}{dw_str}",
                     fontsize=8)
        ax.set_ylim(-0.05, 1.15)
        ax.tick_params(labelsize=6)

    for ci in range(n_chunks, len(axes_flat)):
        axes_flat[ci].set_visible(False)

    axes_flat[0].legend(fontsize=7, loc="lower left")

    teff = p_best_full[0]
    feh = p_best_full[2]
    vsini = p_best_full[4]
    vmac = p_best_full[5]
    fig.suptitle(
        f"{starname} [{mode_name}] Teff={teff:.0f}, [Fe/H]={feh:.2f}, "
        f"vsini={vsini:.2f}, vmac={vmac:.2f} km/s  "
        f"chi2r={chi2_red:.1f}",
        fontsize=11,
    )
    fig.tight_layout()
    outfile = f"output/fit_{starname}_{mode_name}.png"
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot: {outfile}")


def main():
    parser = argparse.ArgumentParser(
        description="Mode-based vsini/vmac fitting of KPF spectra",
    )
    parser.add_argument("--mode", default="doyle",
                        choices=list(MODE_CONFIGS.keys()),
                        help="Linelist/fitting mode")
    parser.add_argument("--stars", nargs="*", default=None)
    args = parser.parse_args()
    mode_name = args.mode

    available = []
    for sid in (args.stars or ["KIC7970740", "KIC4914923"]):
        if sid not in STAR_PARAMS:
            print(f"WARNING: {sid} has no stellar parameters, skipping")
            continue
        datafile = os.path.join(KPF_DATA_DIR, f"{sid}_kpf.npz")
        if not os.path.exists(datafile):
            print(f"WARNING: {sid} has no KPF data at {datafile}, skipping")
            continue
        available.append(sid)

    all_results = []
    for starname in available:
        t0 = time.time()
        res = fit_star(starname, mode_name)
        elapsed = time.time() - t0
        print(f"  [{starname} done in {elapsed:.1f}s]\n")
        all_results.append(res)

    if all_results:
        print("=" * 80)
        print(f"SUMMARY: mode={mode_name}")
        print("=" * 80)
        for r in all_results:
            parts = "  ".join(f"{k}={v:.3f}" for k, v in r.items()
                              if isinstance(v, float))
            print(f"  {r['id']:<14s}  {parts}")


if __name__ == "__main__":
    main()
