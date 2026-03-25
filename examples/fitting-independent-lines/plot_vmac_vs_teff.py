"""
Plot MAP macroturbulence (vmac) vs Teff and vs ν_max from prior-constrained fits (--vsini-prior lit).

For each star with fits on Fe line indices 6, 10, 11, and 18, plots **one point**: the
**inverse-variance weighted mean** of the four line-wise MAP vmac values (weights ``1/σ²`` from
Fisher ``sigmas``). **Literature** abscissae come from velocimeter ``sample.csv`` (``lit_teff``,
``e_lit_teff`` / asymmetric columns; ``compt_numax`` / ``e_compt_numax``).

A small exclude list (``EXCLUDE_FROM_VMAC_PLOTS``) drops additional targets. By default, only
stars with median spectrum S/N ``> 60`` are kept (``snr_median_all`` from ``*_kpf.npz``; same
definition as ``snr_kpf_spectra.py``). Use ``--min-median-snr 0`` to turn that off.

By default, stars whose **median** data-only ``chi2_red`` over all ``FE_LINE_INDICES`` is **> 4**
are excluded (``--median-chi2-red-max``; use a negative value to disable).

The Teff panel uses an inverted x-axis (hot stars left). The ν_max panel uses increasing ν_max
to the right.

Also writes ``*_by_feh.png``, ``*_by_logg.png``, and ``*_by_vsini.png`` next to the default Teff
and ν_max outputs, with points color-coded by literature ``[Fe/H]``, ``log g``, and ``v\sin i``
(same ``sample.csv`` / Doyle table merge as the fits).

Run from this directory:
    conda run --no-capture-output -n spindoctor python plot_vmac_vs_teff.py
    conda run --no-capture-output -n spindoctor python plot_vmac_vs_teff.py --per-line-plots

``--per-line-plots`` writes ``vmac_vs_*_highlight_line{li}.png`` (Teff and ``\\nu_{\\max}``) with one
MAP ``v_{\\rm mac}`` per star from that Doyle line only, for each index in ``FE_LINE_INDICES``.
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
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS, "..", "doyle-kpf"))

from doyle_kpf_discover import load_star_params_map_from_sample
from doyle_tables import DOYLE_LINES, STARS, vmic_bruntt2012

from snr_kpf_spectra import snr_from_npz

FE_LINE_INDICES = [6, 10, 11, 18]

OUTPUT_DIR = os.path.join(_THIS, "output")
KPF_DATA_DIR = os.path.join(_THIS, "..", "doyle-kpf", "output")

# Stars omitted from summary vmac plots (e.g. low S/N)
EXCLUDE_FROM_VMAC_PLOTS = frozenset({"KIC8760414", "KIC9025370"})


def _stars_excluded_by_median_chi2_red(
    output_dir: str,
    file_tag: str,
    line_indices: list[int],
    max_median: float,
) -> frozenset[str]:
    """
    Stars whose median data-only ``chi2_red`` over **all** ``line_indices`` (each line required)
    is strictly greater than ``max_median``.
    """
    needed = set(line_indices)
    by_star: dict[str, dict[int, float]] = {}
    pattern = os.path.join(output_dir, f"fit_KIC*_line*{file_tag}.npz")
    for path in glob.glob(pattern):
        base = os.path.basename(path)
        m = re.match(r"fit_(KIC\d+)_line(\d+)", base)
        if not m or file_tag.replace(".npz", "") not in base.replace(".npz", ""):
            continue
        star, li_s = m.group(1), int(m.group(2))
        if li_s not in needed:
            continue
        z = np.load(path, allow_pickle=True)
        chi2r = (
            float(z["chi2_red_data"])
            if "chi2_red_data" in z.files
            else float(z["chi2_red"])
        )
        by_star.setdefault(star, {})[li_s] = chi2r

    bad: set[str] = set()
    for star, li_map in by_star.items():
        if set(li_map.keys()) != needed:
            continue
        vals = [li_map[li] for li in line_indices]
        if float(np.median(vals)) > max_median:
            bad.add(star)
    return frozenset(bad)


def _median_snr_by_star(kpf_dir: str) -> dict[str, float]:
    """``star_id`` -> ``snr_median_all`` from each ``*_kpf.npz`` (see ``snr_kpf_spectra``)."""
    out: dict[str, float] = {}
    for path in glob.glob(os.path.join(kpf_dir, "KIC*_kpf.npz")):
        base = os.path.basename(path)
        m = re.match(r"(KIC\d+)_kpf\.npz", base)
        if not m:
            continue
        z = np.load(path)
        out[m.group(1)] = float(snr_from_npz(z)["snr_median_all"])
    return out


def _star_params():
    """Doyle Table 3 defaults, then velocimeter literature (sample.csv) wins for every KIC in smp."""
    smp = load_star_params_map_from_sample(subset="astero")
    sp = {s["id"]: dict(s) for s in STARS}
    sp["KIC8006161"] = {
        "id": "KIC8006161",
        "teff": 5488,
        "teff_err": float(smp.get("KIC8006161", {}).get("teff_err", 60.0)),
        "logg": 4.50,
        "vsini": 0.5,
        "vsini_err": 0.5,
        "vmac": 2.0,
        "feh": 0.34,
    }
    for sid, p in smp.items():
        if sid not in sp:
            sp[sid] = dict(p)
            continue
        for k, v in p.items():
            if k == "id" or v is None:
                continue
            sp[sid][k] = v
    for sid in sp:
        sp[sid].setdefault("teff_err", 60.0)
    for sid in sp:
        row = sp[sid]
        row["vmic"] = vmic_bruntt2012(float(row["teff"]), float(row["logg"]))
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


def load_vmac_data(
    output_dir: str,
    file_tag: str = "_lit_prior",
    *,
    min_median_snr: float | None = 60.0,
    kpf_dir: str | None = None,
    exclude_stars: frozenset | None = None,
) -> list[tuple]:
    """
    Returns one row per star with all four Fe lines fitted.

    Tuple: ``(star, teff, teff_err, numax, numax_err, vmac_wmean, sigma_vmac_wmean, feh, logg, vsini)`` where
    ``vmac_wmean`` is the inverse-variance weighted mean of the four line MAP vmac values and
    ``sigma_vmac_wmean = (Σ_i 1/σ_i²)^(-1/2)``.

    If ``min_median_snr`` is set and > 0, drop stars whose ``snr_median_all`` is not ``>`` that
    value (computed from ``*_kpf.npz`` in ``kpf_dir``).
    """
    excl = EXCLUDE_FROM_VMAC_PLOTS if exclude_stars is None else exclude_stars
    sp = _star_params()
    kpf_root = kpf_dir if kpf_dir is not None else KPF_DATA_DIR
    snr_map = _median_snr_by_star(kpf_root) if min_median_snr and min_median_snr > 0 else {}
    pattern = os.path.join(output_dir, f"fit_KIC*_line*{file_tag}.npz")
    files = glob.glob(pattern)
    by_star_li: dict[tuple[str, int], tuple[float, float]] = {}
    for path in files:
        base = os.path.basename(path)
        m = re.match(r"fit_(KIC\d+)_line(\d+)", base)
        if not m or file_tag.replace(".npz", "") not in base.replace(".npz", ""):
            continue
        star, li_s = m.group(1), int(m.group(2))
        if star in excl:
            continue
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
        if snr_map:
            snr = snr_map.get(star)
            if snr is None or snr <= min_median_snr:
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
        inv_var = 1.0 / np.maximum(se**2, 1e-20)
        vmac_wmean = float(np.sum(inv_var * vm) / np.sum(inv_var))
        vmac_se = float(np.sqrt(1.0 / np.sum(inv_var)))
        row = sp[star]
        teff = float(row["teff"])
        teff_err = float(row["teff_err"])
        numax = row.get("numax")
        numax_err = row.get("numax_err")
        if numax is not None:
            numax = float(numax)
        if numax_err is not None:
            numax_err = float(numax_err)
        feh = float(row.get("feh", 0.0))
        logg = float(row.get("logg", 4.0))
        vsini = float(row.get("vsini", 0.0))
        means.append(
            (star, teff, teff_err, numax, numax_err, vmac_wmean, vmac_se, feh, logg, vsini)
        )

    if snr_map and min_median_snr and min_median_snr > 0:
        n_stars = len(means)
        print(
            f"  S/N filter: median S/N > {min_median_snr:g} "
            f"({n_stars} stars in plot, KPF dir {kpf_root})"
        )

    return means


def load_vmac_data_single_line(
    output_dir: str,
    file_tag: str,
    line_index: int,
    *,
    min_median_snr: float | None = 60.0,
    kpf_dir: str | None = None,
    exclude_stars: frozenset | None = None,
) -> list[tuple]:
    """
    One row per star: MAP ``vmac`` from **only** ``line_index`` (single Doyle chunk), with Fisher σ.
    Same tuple layout as ``load_vmac_data`` means rows: ``(..., vmac, sigma_vmac, feh, logg, vsini)``.
    """
    excl = EXCLUDE_FROM_VMAC_PLOTS if exclude_stars is None else exclude_stars
    sp = _star_params()
    kpf_root = kpf_dir if kpf_dir is not None else KPF_DATA_DIR
    snr_map = _median_snr_by_star(kpf_root) if min_median_snr and min_median_snr > 0 else {}
    pattern = os.path.join(output_dir, f"fit_KIC*_line*{file_tag}.npz")
    files = glob.glob(pattern)
    means: list[tuple] = []
    for path in files:
        base = os.path.basename(path)
        m = re.match(r"fit_(KIC\d+)_line(\d+)", base)
        if not m or file_tag.replace(".npz", "") not in base.replace(".npz", ""):
            continue
        star, li_s = m.group(1), int(m.group(2))
        if li_s != line_index:
            continue
        if star in excl:
            continue
        z = np.load(path, allow_pickle=True)
        free = list(z["free_params"])
        if "vmac" not in free:
            continue
        iv = free.index("vmac")
        vmac = float(z["theta_best"][iv])
        sig = float(z["sigmas"][iv])
        if star not in sp:
            print(f"skip {star} line {li_s}: no stellar table row")
            continue
        if snr_map:
            snr = snr_map.get(star)
            if snr is None or snr <= min_median_snr:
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
        feh = float(row.get("feh", 0.0))
        logg = float(row.get("logg", 4.0))
        vsini = float(row.get("vsini", 0.0))
        means.append(
            (star, teff, teff_err, numax, numax_err, vmac, sig, feh, logg, vsini)
        )

    means.sort(key=lambda t: t[0])
    return means


def plot_vmac_panel(
    means,
    *,
    mode: str,
    invert_x: bool,
    xlabel: str,
    title: str,
    skip_if_no_x: bool,
    color_by: str | None = None,
    legend_label: str | None = None,
):
    """One point per star: inverse-variance weighted mean of four line vmac fits.

    ``color_by``: ``None`` (monochrome), ``\"feh\"``, ``\"logg\"``, or ``\"vsini\"`` for scatter color scale.
    """
    fig, ax = plt.subplots(figsize=(9.0, 5.5), constrained_layout=True)

    if not means:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"macroturbulence $v_\mathrm{mac}$ (km/s)")
        ax.set_title(title)
        return fig

    key = {"teff": 1, "numax": 3}[mode]
    means_sorted = sorted(
        means, key=lambda t: (t[key] if t[key] is not None else -np.inf)
    )
    x_list, xe_list, vm_list, ym_list, lab = [], [], [], [], []
    c_list: list[float] = []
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
        if color_by == "feh" and len(t) >= 9:
            c_list.append(float(t[7]))
        elif color_by == "logg" and len(t) >= 9:
            c_list.append(float(t[8]))
        elif color_by == "vsini" and len(t) >= 10:
            c_list.append(float(t[9]))

    if not x_list:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"macroturbulence $v_\mathrm{mac}$ (km/s)")
        ax.set_title(title)
        return fig

    if color_by is None:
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
            label=(
                legend_label
                if legend_label is not None
                else f"inv.-var. weighted mean ({len(FE_LINE_INDICES)} lines)"
            ),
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
        ax.legend(loc="best", fontsize=8, framealpha=0.92)
    else:
        if color_by == "feh":
            cmap_name = "RdBu_r"
            cbar_label = r"[Fe/H] (dex)"
            c_arr = np.array(c_list, dtype=float)
            cmin, cmax = float(np.min(c_arr)), float(np.max(c_arr))
            if cmin < 0.0 < cmax:
                norm: Normalize = TwoSlopeNorm(vmin=cmin, vcenter=0.0, vmax=cmax)
            else:
                norm = Normalize(vmin=cmin, vmax=cmax)
        elif color_by == "logg":
            cmap_name = "viridis"
            cbar_label = r"$\log g$ (dex)"
            c_arr = np.array(c_list, dtype=float)
            norm = Normalize(vmin=float(np.min(c_arr)), vmax=float(np.max(c_arr)))
        elif color_by == "vsini":
            cmap_name = "plasma"
            cbar_label = r"$v\sin i$ (km/s)"
            c_arr = np.array(c_list, dtype=float)
            cmin, cmax = float(np.min(c_arr)), float(np.max(c_arr))
            if cmax <= cmin:
                cmax = cmin + 1e-6
            norm = Normalize(vmin=cmin, vmax=cmax)
        else:
            raise ValueError(
                f"color_by must be None, 'feh', 'logg', or 'vsini', got {color_by!r}"
            )

        cmap = plt.colormaps[cmap_name]
        for i in range(len(x_list)):
            c = cmap(norm(c_arr[i]))
            ax.errorbar(
                [x_list[i]],
                [vm_list[i]],
                xerr=[xe_list[i]],
                yerr=[ym_list[i]],
                fmt="none",
                ecolor=c,
                elinewidth=1.0,
                capsize=2.5,
                alpha=0.75,
                zorder=2,
            )
        sc = ax.scatter(
            x_list,
            vm_list,
            c=c_arr,
            cmap=cmap_name,
            norm=norm,
            s=52,
            edgecolors="0.2",
            linewidths=0.55,
            zorder=4,
        )
        fig.colorbar(sc, ax=ax, label=cbar_label, shrink=0.82)
        for i, s in enumerate(lab):
            ax.annotate(
                s.replace("KIC", ""),
                (x_list[i], vm_list[i]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7,
                color="0.25",
                zorder=5,
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"macroturbulence $v_\mathrm{mac}$ (km/s)")
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    if invert_x:
        ax.invert_xaxis()
    return fig


def main():
    p = argparse.ArgumentParser(description="Plot vmac vs Teff and vs numax from lit-vsini-prior fits")
    p.add_argument(
        "--output-teff",
        type=str,
        default=os.path.join(OUTPUT_DIR, "vmac_vs_teff_lit_prior.png"),
        help="Output PNG for Teff panel",
    )
    p.add_argument(
        "--output-numax",
        type=str,
        default=os.path.join(OUTPUT_DIR, "vmac_vs_numax_lit_prior.png"),
        help="Output PNG for nu_max panel",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory containing fit_*_line*_lit_prior.npz",
    )
    p.add_argument(
        "--file-tag",
        type=str,
        default="_lit_prior",
        help="Suffix on npz files (default _lit_prior)",
    )
    p.add_argument(
        "--min-median-snr",
        type=float,
        default=60.0,
        help=(
            "Keep only stars with median S/N (flux/flux_err, full KPF stack) above this. "
            "Use 0 to disable. Default: 60."
        ),
    )
    p.add_argument(
        "--kpf-dir",
        type=str,
        default=None,
        help=f"Directory with *_kpf.npz for S/N (default: {KPF_DATA_DIR})",
    )
    p.add_argument(
        "--per-line-plots",
        action="store_true",
        help=(
            "Write vmac_vs_*_highlight_line{li}.png for each line: one MAP v_mac per star from "
            "that line only (Teff and nu_max panels)."
        ),
    )
    p.add_argument(
        "--line-indices",
        type=int,
        nargs="*",
        default=None,
        metavar="LI",
        help=(
            "Doyle line indices for --per-line-plots (default: all FE_LINE_INDICES in this script)."
        ),
    )
    p.add_argument(
        "--median-chi2-red-max",
        type=float,
        default=4.0,
        help=(
            "Exclude stars whose median data-only chi2_red over all FE_LINE_INDICES exceeds this "
            "(requires an npz for every line). Default: 4. Use a negative value to disable."
        ),
    )
    args = p.parse_args()

    min_snr = args.min_median_snr if args.min_median_snr > 0 else None
    chi2_exclude = frozenset()
    if args.median_chi2_red_max >= 0:
        chi2_exclude = _stars_excluded_by_median_chi2_red(
            args.output_dir,
            args.file_tag,
            list(FE_LINE_INDICES),
            args.median_chi2_red_max,
        )
        if chi2_exclude:
            print(
                "Excluding stars with median chi2_red > "
                f"{args.median_chi2_red_max:g} over {len(FE_LINE_INDICES)} lines: "
                f"{', '.join(sorted(chi2_exclude))}"
            )
    exclude_stars = EXCLUDE_FROM_VMAC_PLOTS | chi2_exclude

    chi2_note = ""
    if chi2_exclude:
        chi2_note = f"\n(median $\\chi^2_\\mathrm{{red}}$ ≤ {args.median_chi2_red_max:g} over lines)"

    means = load_vmac_data(
        args.output_dir,
        file_tag=args.file_tag,
        min_median_snr=min_snr,
        kpf_dir=args.kpf_dir,
        exclude_stars=exclude_stars,
    )
    if not means:
        print(f"No complete fit_*_line*{args.file_tag}.npz sets found.")
        raise SystemExit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_teff)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_numax)) or ".", exist_ok=True)

    snr_note = (
        f"\n(median S/N > {min_snr:g})"
        if min_snr is not None
        else ""
    )
    n_lines = len(FE_LINE_INDICES)
    title_t = (
        r"MAP $v_\mathrm{mac}$ vs $T_\mathrm{eff}$ (lit. $v\sin i$ prior): "
        + f"inv.-var. weighted mean of {n_lines} lines"
        + snr_note
        + chi2_note
    )
    title_n = (
        r"MAP $v_\mathrm{mac}$ vs $\nu_{\max}$ (lit. $v\sin i$ prior): "
        + f"inv.-var. weighted mean of {n_lines} lines"
        + snr_note
        + chi2_note
    )

    fig_t = plot_vmac_panel(
        means,
        mode="teff",
        invert_x=True,
        xlabel=r"$T_\mathrm{eff}$ (K) $\pm$ literature uncertainty",
        title=title_t,
        skip_if_no_x=False,
    )
    fig_t.savefig(args.output_teff, dpi=150)
    plt.close(fig_t)
    print(f"Saved {args.output_teff}")

    fig_n = plot_vmac_panel(
        means,
        mode="numax",
        invert_x=False,
        xlabel=r"$\nu_{\max}$ (μHz) $\pm$ literature uncertainty",
        title=title_n,
        skip_if_no_x=True,
    )
    fig_n.savefig(args.output_numax, dpi=150)
    plt.close(fig_n)
    print(f"Saved {args.output_numax}  (stars without sample ν_max omitted from this panel)")

    teff_stem, teff_ext = os.path.splitext(args.output_teff)
    numax_stem, numax_ext = os.path.splitext(args.output_numax)
    if not teff_ext:
        teff_ext = ".png"
    if not numax_ext:
        numax_ext = ".png"

    for cb in ("feh", "logg", "vsini"):
        fig_tc = plot_vmac_panel(
            means,
            mode="teff",
            invert_x=True,
            xlabel=r"$T_\mathrm{eff}$ (K) $\pm$ literature uncertainty",
            title=title_t,
            skip_if_no_x=False,
            color_by=cb,
        )
        out_t = f"{teff_stem}_by_{cb}{teff_ext}"
        fig_tc.savefig(out_t, dpi=150)
        plt.close(fig_tc)
        print(f"Saved {out_t}")

        fig_nc = plot_vmac_panel(
            means,
            mode="numax",
            invert_x=False,
            xlabel=r"$\nu_{\max}$ (μHz) $\pm$ literature uncertainty",
            title=title_n,
            skip_if_no_x=True,
            color_by=cb,
        )
        out_n = f"{numax_stem}_by_{cb}{numax_ext}"
        fig_nc.savefig(out_n, dpi=150)
        plt.close(fig_nc)
        print(f"Saved {out_n}")

    n_mean = len(means)
    print(f"  ({n_mean} stars, inv.-var. weighted mean of {n_lines} lines)")

    if args.per_line_plots:
        line_loop = list(args.line_indices) if args.line_indices is not None else list(FE_LINE_INDICES)
        teff_stem, teff_ext = os.path.splitext(args.output_teff)
        numax_stem, numax_ext = os.path.splitext(args.output_numax)
        if not teff_ext:
            teff_ext = ".png"
        if not numax_ext:
            numax_ext = ".png"
        for li in line_loop:
            means_li = load_vmac_data_single_line(
                args.output_dir,
                file_tag=args.file_tag,
                line_index=li,
                min_median_snr=min_snr,
                kpf_dir=args.kpf_dir,
                exclude_stars=exclude_stars,
            )
            if not means_li:
                print(f"  per-line plots: skip line {li} (no stars)")
                continue
            w_air = DOYLE_LINES[li][0] if 0 <= li < len(DOYLE_LINES) else float("nan")
            sp_lab = DOYLE_LINES[li][1] if 0 <= li < len(DOYLE_LINES) else ""
            line_desc = f"line {li} ({w_air:.1f} Å {sp_lab})" if np.isfinite(w_air) else f"line {li}"
            leg = rf"MAP $v_\mathrm{{mac}}$ ({line_desc})"
            title_tl = (
                r"MAP $v_\mathrm{mac}$ vs $T_\mathrm{eff}$ (lit. $v\sin i$ prior): "
                + line_desc
                + snr_note
                + chi2_note
            )
            title_nl = (
                r"MAP $v_\mathrm{mac}$ vs $\nu_{\max}$ (lit. $v\sin i$ prior): "
                + line_desc
                + snr_note
                + chi2_note
            )
            out_t = f"{teff_stem}_highlight_line{li}{teff_ext}"
            out_n = f"{numax_stem}_highlight_line{li}{numax_ext}"
            fig_tl = plot_vmac_panel(
                means_li,
                mode="teff",
                invert_x=True,
                xlabel=r"$T_\mathrm{eff}$ (K) $\pm$ literature uncertainty",
                title=title_tl,
                skip_if_no_x=False,
                legend_label=leg,
            )
            fig_tl.savefig(out_t, dpi=150)
            plt.close(fig_tl)
            print(f"Saved {out_t}")

            fig_nl = plot_vmac_panel(
                means_li,
                mode="numax",
                invert_x=False,
                xlabel=r"$\nu_{\max}$ (μHz) $\pm$ literature uncertainty",
                title=title_nl,
                skip_if_no_x=True,
                legend_label=leg,
            )
            fig_nl.savefig(out_n, dpi=150)
            plt.close(fig_nl)
            print(f"Saved {out_n}  (stars without sample ν_max omitted from this panel)")
            print(f"  ({len(means_li)} stars, single-line MAP vmac, line {li})")


if __name__ == "__main__":
    main()
