"""
Heatmap of data-only reduced χ² (``chi2_red`` / ``chi2_red_data`` in each ``fit_*_line*.npz``)
for every star and every fitted line. Use this to spot lines or stars with poor fits.

Uniform fits: ``fit_{KIC}_line{li}.npz``. Literature-prior fits: ``fit_{KIC}_line{li}_lit_prior.npz``.

Run from this directory:
    conda run --no-capture-output -n spindoctor python plot_chi2_red_summary.py
    conda run --no-capture-output -n spindoctor python plot_chi2_red_summary.py \\
        --output-dir ../independent-lines-20/output --prior both
    conda run --no-capture-output -n spindoctor python plot_chi2_red_summary.py \\
        --exclude-lines 0 1 5 15 --output-dir ../independent-lines-20/output --prior both
"""

from __future__ import annotations

from typing import Optional

import argparse
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doyle_tables import DOYLE_LINES

_THIS = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUT = os.path.join(_THIS, "output")

# Filename: fit_KIC123_line6.npz or fit_KIC123_line6_lit_prior.npz
_RE_FIT = re.compile(
    r"^fit_(KIC\d+)_line(\d+)(?:_lit_prior)?\.npz$",
    re.IGNORECASE,
)


def _load_grid(
    output_dir: str,
    lit: bool,
    exclude_lines: frozenset[int],
) -> Optional[tuple[np.ndarray, list[str], list[int]]]:
    """
    Returns ``matrix`` (n_star × n_line), ``stars`` (row labels), ``line_indices`` (columns).
    Missing (star, line) cells are ``nan``.
    """
    pattern = os.path.join(output_dir, "fit_KIC*_line*.npz")
    paths = glob.glob(pattern)
    entries: dict[tuple[str, int], float] = {}
    stars_set: set[str] = set()
    lines_set: set[int] = set()

    for path in paths:
        base = os.path.basename(path)
        m = _RE_FIT.match(base)
        if not m:
            continue
        star, li = m.group(1), int(m.group(2))
        if li in exclude_lines:
            continue
        is_lit = "_lit_prior" in base
        if lit and not is_lit:
            continue
        if not lit and is_lit:
            continue

        z = np.load(path, allow_pickle=True)
        if "chi2_red_data" in z.files:
            chi2r = float(z["chi2_red_data"])
        elif "chi2_red" in z.files:
            chi2r = float(z["chi2_red"])
        else:
            continue

        entries[(star, li)] = chi2r
        stars_set.add(star)
        lines_set.add(li)

    if not entries:
        return None

    stars = sorted(stars_set)
    line_indices = sorted(lines_set)
    n_s, n_l = len(stars), len(line_indices)
    li_to_j = {li: j for j, li in enumerate(line_indices)}
    matrix = np.full((n_s, n_l), np.nan, dtype=float)
    for (star, li), val in entries.items():
        i = stars.index(star)
        j = li_to_j[li]
        matrix[i, j] = val

    return matrix, stars, line_indices


def _plot_one(
    matrix: np.ndarray,
    stars: list[str],
    line_indices: list[int],
    *,
    title: str,
    out_path: str,
    vmax: float,
    exclude_lines: frozenset[int],
) -> None:
    n_s, n_l = matrix.shape
    fig = plt.figure(figsize=(max(8.0, 0.35 * n_l), max(5.0, 0.22 * n_s + 2.0)))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 4.0],
        width_ratios=[30, 1],
        wspace=0.02,
        hspace=0.12,
    )
    ax_bar = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_bar)
    ax_cbar = fig.add_subplot(gs[1, 1])

    med = np.nanmedian(matrix, axis=0)
    ax_bar.bar(
        np.arange(n_l),
        med,
        color="0.35",
        width=0.85,
        label=r"median $\chi^2_{\rm red}$",
    )
    ax_bar.axhline(1.0, color="C0", ls="--", lw=0.9, alpha=0.85)
    ax_bar.set_ylabel(r"median $\chi^2_{\rm red}$", fontsize=9)
    ax_bar.legend(loc="upper right", fontsize=8)
    ax_bar.set_xlim(-0.5, n_l - 0.5)
    ax_bar.set_xticklabels([])
    ax_bar.grid(True, axis="y", alpha=0.25)

    im = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=vmax,
        extent=(-0.5, n_l - 0.5, n_s - 0.5, -0.5),
    )
    fig.colorbar(im, cax=ax_cbar, label=r"$\chi^2_{\rm red}$ (data)")

    ax.set_yticks(np.arange(n_s))
    ax.set_yticklabels(stars, fontsize=7)
    ax.set_xticks(np.arange(n_l))

    xlabs = []
    for li in line_indices:
        if 0 <= li < len(DOYLE_LINES):
            wav = DOYLE_LINES[li][0]
            xlabs.append(f"{li}\n{wav:.0f}")
        else:
            xlabs.append(str(li))
    ax.set_xticklabels(xlabs, fontsize=6, rotation=0)

    ax.set_xlabel("line index (Doyle air Å)", fontsize=9)
    ax.set_ylabel("star", fontsize=9)
    excl_note = ""
    if exclude_lines:
        excl_note = f"; excluded lines {sorted(exclude_lines)}"
    ax.set_title(title + f"  (color scale 0–{vmax:g}; green≈good, red≈poor){excl_note}")

    n_ok = int(np.sum(np.isfinite(matrix)))
    n_tot = n_s * n_l
    fig.suptitle(
        rf"Data-only reduced $\chi^2$: {n_ok} segments with fits / {n_tot} star×line cells",
        fontsize=10,
        y=1.02,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    print("\nMedian χ²_red per line (across stars):")
    for li, m in zip(line_indices, med):
        tag = "  ← high" if np.isfinite(m) and m > 2.0 else ""
        print(f"  line {li:2d}: {m:.3f}{tag}")
    print()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Heatmap of reduced χ² per star and per line from fit npz outputs."
    )
    p.add_argument(
        "--output-dir",
        default=_DEFAULT_OUT,
        help="Directory containing fit_KIC*_line*.npz (default: ./output)",
    )
    p.add_argument(
        "--prior",
        choices=["uniform", "lit", "both"],
        default="both",
        help="uniform: no _lit_prior files; lit: _lit_prior only; both: two figures",
    )
    p.add_argument(
        "--vmax",
        type=float,
        default=5.0,
        help="Color scale maximum for χ²_red (default: 5)",
    )
    p.add_argument(
        "--exclude-lines",
        type=int,
        nargs="*",
        default=[],
        metavar="LI",
        help="Doyle line indices (0-based) to omit from the heatmap (e.g. 0 1 5 15).",
    )
    args = p.parse_args()
    out_dir = os.path.abspath(args.output_dir)
    exclude = frozenset(args.exclude_lines)
    suffix = ""
    if exclude:
        suffix = "_excl_" + "_".join(str(i) for i in sorted(exclude))

    if args.prior in ("uniform", "both"):
        loaded = _load_grid(out_dir, lit=False, exclude_lines=exclude)
        if loaded is None:
            msg = f"No uniform fit npz files in {out_dir!r} (expected fit_*_line*.npz without _lit_prior)."
            if args.prior == "uniform":
                raise SystemExit(msg)
            print(msg, file=sys.stderr)
        else:
            matrix, stars, lines = loaded
            stem = os.path.join(out_dir, f"chi2_red_heatmap_uniform{suffix}.png")
            _plot_one(
                matrix,
                stars,
                lines,
                title="Uniform (bounds-only) fits",
                out_path=stem,
                vmax=args.vmax,
                exclude_lines=exclude,
            )

    if args.prior in ("lit", "both"):
        loaded = _load_grid(out_dir, lit=True, exclude_lines=exclude)
        if loaded is None:
            msg = f"No lit-prior fit npz files in {out_dir!r} (expected *_lit_prior.npz)."
            if args.prior == "lit":
                raise SystemExit(msg)
            print(msg, file=sys.stderr)
        else:
            matrix, stars, lines = loaded
            stem = os.path.join(out_dir, f"chi2_red_heatmap_lit_prior{suffix}.png")
            _plot_one(
                matrix,
                stars,
                lines,
                title="Literature v sin i prior (MAP)",
                out_path=stem,
                vmax=args.vmax,
                exclude_lines=exclude,
            )


if __name__ == "__main__":
    main()
