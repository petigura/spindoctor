"""
Plot MAP macroturbulence (vmac) vs Teff and vs ν_max from prior-constrained fits (--vsini-prior doyle).

Shows every independent segment (Fe line indices 6, 10, 11, 18) with distinct colors/markers,
Fisher y-error on vmac, and literature x-errors. Teff errors: Doyle Table 3 use Bruntt et al.\
(2012) ±60 K; sample.csv uses ``e_lit_teff`` or asymmetric columns. ν_max from sample.csv
``compt_numax`` / ``e_compt_numax``.

The Teff panel uses an inverted x-axis (hot stars left). The ν_max panel uses increasing ν_max
to the right.

Run from this directory:
    conda run --no-capture-output -n spindoctor python plot_vmac_vs_teff.py
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS, "..", "doyle-kpf"))

from doyle_kpf_discover import load_star_params_map_from_sample
from doyle_tables import DOYLE_LINES, STARS

FE_LINE_INDICES = [6, 10, 11, 18]
LINE_STYLE = {
    6: {"color": "#1b9e77", "marker": "o"},
    10: {"color": "#d95f02", "marker": "^"},
    11: {"color": "#7570b3", "marker": "s"},
    18: {"color": "#e7298a", "marker": "D"},
}

OUTPUT_DIR = os.path.join(_THIS, "output")


def _line_legend_label(li: int) -> str:
    w, spec, _, _ = DOYLE_LINES[li]
    return rf"line {li} ({w:.2f} {spec})"


def _star_params():
    smp = load_star_params_map_from_sample(subset="astero")
    sp = {s["id"]: dict(s) for s in STARS}
    sp["KIC8006161"] = {
        "id": "KIC8006161",
        "teff": 5488,
        "teff_err": float(smp.get("KIC8006161", {}).get("teff_err", 60.0)),
        "logg": 4.50,
        "vmic": 0.90,
        "vsini": 0.5,
        "vsini_err": 0.5,
        "vmac": 2.0,
        "feh": 0.34,
    }
    for sid, p in smp.items():
        if sid not in sp:
            sp[sid] = dict(p)
        else:
            sp[sid].setdefault("teff_err", p.get("teff_err", 60.0))
            if "numax" in p and p["numax"] is not None:
                sp[sid]["numax"] = float(p["numax"])
            if "numax_err" in p and p["numax_err"] is not None:
                sp[sid]["numax_err"] = float(p["numax_err"])
    for sid in sp:
        sp[sid].setdefault("teff_err", 60.0)
    return sp


def _x_from_row(
    teff: float,
    teff_err: float,
    numax: float | None,
    numax_err: float | None,
    mode: str,
) -> tuple[float, float] | None:
    """Return (x, xerr) for abscissa; None if ν_max mode but ν_max missing."""
    if mode == "teff":
        return float(teff), float(teff_err)
    if numax is None or (isinstance(numax, float) and math.isnan(numax)):
        return None
    xe = (
        float(numax_err)
        if numax_err is not None and not (isinstance(numax_err, float) and math.isnan(numax_err))
        else 0.0
    )
    return float(numax), xe


def load_vmac_data(output_dir: str, file_tag: str = "_doyle_prior"):
    """
    segments / means tuples include numax, numax_err from stellar tables (sample.csv).
    Tuple: (star, teff, teff_err, numax, numax_err, li, vmac, sigma_vmac)
    Mean: (star, teff, teff_err, numax, numax_err, vmac_mean, vmac_se)
    """
    sp = _star_params()
    pattern = os.path.join(output_dir, f"fit_KIC*_line*{file_tag}.npz")
    files = glob.glob(pattern)
    by_star_li: dict[tuple[str, int], tuple[float, float]] = {}
    for path in files:
        base = os.path.basename(path)
        m = re.match(r"fit_(KIC\d+)_line(\d+)", base)
        if not m or file_tag.replace(".npz", "") not in base.replace(".npz", ""):
            continue
        star, li_s = m.group(1), int(m.group(2))
        if li_s not in FE_LINE_INDICES:
            continue
        z = np.load(path, allow_pickle=True)
        free = list(z["free_params"])
        if "vmac" not in free:
            continue
        iv = free.index("vmac")
        vmac = float(z["theta_best"][iv])
        sig = float(z["sigmas"][iv])
        by_star_li[(star, li_s)] = (vmac, sig)

    segments = []
    for (star, li_s), (vmac, sig) in sorted(by_star_li.items()):
        if star not in sp:
            print(f"skip {star} line {li_s}: no stellar table row")
            continue
        row = sp[star]
        teff = float(row["teff"])
        teff_err = float(row["teff_err"])
        numax = row.get("numax")
        numax_err = row.get("numax_err")
        if numax is not None:
            numax = float(numax)
        if numax_err is not None:
            numax_err = float(numax_err)
        segments.append((star, teff, teff_err, numax, numax_err, li_s, vmac, sig))

    by_star: dict[str, list[tuple[int, float, float]]] = {}
    for star, teff, teff_err, numax, numax_err, li_s, vmac, sig in segments:
        by_star.setdefault(star, []).append((li_s, vmac, sig))

    means = []
    for star in sorted(by_star.keys()):
        rows = by_star[star]
        lis = {r[0] for r in rows}
        if lis != set(FE_LINE_INDICES):
            continue
        vm = np.array([r[1] for r in rows])
        se = np.array([r[2] for r in rows])
        vmac_mean = float(np.mean(vm))
        vmac_se = float(np.sqrt(np.mean(se**2)))
        row = sp[star]
        teff = float(row["teff"])
        teff_err = float(row["teff_err"])
        numax = row.get("numax")
        numax_err = row.get("numax_err")
        if numax is not None:
            numax = float(numax)
        if numax_err is not None:
            numax_err = float(numax_err)
        means.append((star, teff, teff_err, numax, numax_err, vmac_mean, vmac_se))

    return segments, means


def plot_vmac_panel(
    segments,
    means,
    *,
    mode: str,
    invert_x: bool,
    xlabel: str,
    title: str,
    skip_if_no_x: bool,
):
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)

    for li in FE_LINE_INDICES:
        st = LINE_STYLE[li]
        xs, ys, xes, yes = [], [], [], []
        for seg in segments:
            if seg[5] != li:
                continue
            xv = _x_from_row(seg[1], seg[2], seg[3], seg[4], mode)
            if xv is None:
                if skip_if_no_x:
                    continue
                raise RuntimeError("unexpected: x unavailable")
            x, xe = xv
            xs.append(x)
            ys.append(seg[6])
            xes.append(xe)
            yes.append(seg[7])
        if not xs:
            continue
        ax.errorbar(
            xs,
            ys,
            xerr=xes,
            yerr=yes,
            fmt="none",
            ecolor=st["color"],
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.9,
            zorder=2,
        )
        ax.scatter(
            xs,
            ys,
            s=36,
            color=st["color"],
            marker=st["marker"],
            edgecolors="0.15",
            linewidths=0.6,
            zorder=3,
            label=_line_legend_label(li),
        )

    if means:
        key = {"teff": 1, "numax": 3}[mode]
        means_sorted = sorted(
            means, key=lambda t: (t[key] if t[key] is not None else -np.inf)
        )
        x_list, xe_list, vm_list, ym_list, lab = [], [], [], [], []
        for t in means_sorted:
            xv = _x_from_row(t[1], t[2], t[3], t[4], mode)
            if xv is None:
                continue
            x, xe = xv
            x_list.append(x)
            xe_list.append(xe)
            vm_list.append(t[5])
            ym_list.append(t[6])
            lab.append(t[0])
        if x_list:
            ax.errorbar(
                x_list,
                vm_list,
                xerr=xe_list,
                yerr=ym_list,
                fmt="s",
                capsize=3,
                markersize=8,
                color="0.15",
                ecolor="0.35",
                markerfacecolor="white",
                markeredgecolor="0.15",
                markeredgewidth=1.2,
                zorder=4,
                label=r"mean (4 lines)",
            )
            for i, s in enumerate(lab):
                ax.annotate(
                    s.replace("KIC", ""),
                    (x_list[i], vm_list[i]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=7,
                    color="0.2",
                    zorder=5,
                )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"macroturbulence $v_\mathrm{mac}$ (km/s)")
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=8, framealpha=0.92)
    if invert_x:
        ax.invert_xaxis()
    return fig


def main():
    p = argparse.ArgumentParser(description="Plot vmac vs Teff and vs numax from Doyle-prior fits")
    p.add_argument(
        "--output-teff",
        type=str,
        default=os.path.join(OUTPUT_DIR, "vmac_vs_teff_doyle_prior.png"),
        help="Output PNG for Teff panel",
    )
    p.add_argument(
        "--output-numax",
        type=str,
        default=os.path.join(OUTPUT_DIR, "vmac_vs_numax_doyle_prior.png"),
        help="Output PNG for nu_max panel",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory containing fit_*_line*_doyle_prior.npz",
    )
    args = p.parse_args()

    segments, means = load_vmac_data(args.output_dir)
    if not segments:
        print("No fit_*_line*_doyle_prior.npz files found.")
        raise SystemExit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_teff)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_numax)) or ".", exist_ok=True)

    fig_t = plot_vmac_panel(
        segments,
        means,
        mode="teff",
        invert_x=True,
        xlabel=r"$T_\mathrm{eff}$ (K) $\pm$ literature uncertainty",
        title=r"MAP $v_\mathrm{mac}$ vs $T_\mathrm{eff}$ (vsini prior): each segment + star mean",
        skip_if_no_x=False,
    )
    fig_t.savefig(args.output_teff, dpi=150)
    plt.close(fig_t)
    print(f"Saved {args.output_teff}")

    fig_n = plot_vmac_panel(
        segments,
        means,
        mode="numax",
        invert_x=False,
        xlabel=r"$\nu_{\max}$ (μHz) $\pm$ literature uncertainty",
        title=r"MAP $v_\mathrm{mac}$ vs $\nu_{\max}$ (vsini prior): each segment + star mean",
        skip_if_no_x=True,
    )
    fig_n.savefig(args.output_numax, dpi=150)
    plt.close(fig_n)
    print(f"Saved {args.output_numax}  (stars without sample ν_max omitted from this panel)")

    n_seg = len(segments)
    n_mean = len(means)
    print(f"  ({n_seg} segment fits, {n_mean} star means in tables)")


if __name__ == "__main__":
    main()
