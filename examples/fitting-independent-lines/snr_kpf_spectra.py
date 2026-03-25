#!/usr/bin/env python3
"""
Median S/N per KPF spectrum from ``*_kpf.npz`` (continuum-normalized flux).

Uses the same definition as ``load_kpf_doyle.py`` diagnostics: median of
``flux_cn / flux_err_cn`` (propagated from raw variance on the normalized flux).

Reports:
  * ``snr_median_all`` — all pixels in the concatenated 20 Doyle windows
  * ``snr_line{6,10,11,18}_fit_window`` — same ±0.5 Å trim around each line center as
    ``fit_independent_lines.py`` (HALF_WIDTH = 0.5 Å)

Run from this directory:
    conda run --no-capture-output -n spindoctor python snr_kpf_spectra.py
    conda run --no-capture-output -n spindoctor python snr_kpf_spectra.py --stars KIC7970740 KIC6933899
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS, "..", "doyle-kpf"))

from doyle_kpf_discover import discover_astero_kpf_targets
from doyle_tables import DOYLE_LINES

KPF_DIR = os.path.join(_THIS, "..", "doyle-kpf", "output")
OUTPUT_DIR = os.path.join(_THIS, "output")

FE_LINE_INDICES = [6, 10, 11, 18]
HALF_WIDTH = 0.5  # Å, match fit_independent_lines


def air_to_vacuum(wave_air: float) -> float:
    s2 = (1e4 / wave_air) ** 2
    n = (
        1.0
        + 0.0000834254
        + 0.02406147 / (130.0 - s2)
        + 0.00015998 / (38.9 - s2)
    )
    return wave_air * n


DOYLE_CENTERS_VAC = np.array([air_to_vacuum(wl) for wl, _, _, _ in DOYLE_LINES])


def snr_median(flux: np.ndarray, err: np.ndarray) -> float:
    f = np.asarray(flux).ravel()
    e = np.asarray(err).ravel()
    m = e > 0
    if not np.any(m):
        return float("nan")
    return float(np.median(f[m] / e[m]))


def snr_from_npz(data: np.ndarray) -> dict[str, float]:
    """Return SNR metrics for one loaded ``*_kpf.npz`` dict-like."""
    wav = np.asarray(data["wav"])
    flux = np.asarray(data["flux_cn"])
    err = np.asarray(data["flux_err_cn"])
    sl = np.asarray(data["chunk_slices"])

    out: dict[str, float] = {"snr_median_all": snr_median(flux, err)}

    for li in FE_LINE_INDICES:
        s0, s1 = int(sl[li, 0]), int(sl[li, 1])
        wd = wav[s0:s1]
        fd = flux[s0:s1]
        fe = err[s0:s1]
        center = float(DOYLE_CENTERS_VAC[li])
        trim = np.abs(wd - center) <= HALF_WIDTH
        out[f"snr_line{li}_fit_window"] = snr_median(fd[trim], fe[trim])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Median S/N from KPF *_kpf.npz spectra")
    p.add_argument(
        "--stars",
        nargs="*",
        default=None,
        help="KIC ids (default: ASTERO targets with *_kpf.npz on disk)",
    )
    p.add_argument(
        "--csv",
        default=os.path.join(OUTPUT_DIR, "kpf_snr.csv"),
        help="Write table here",
    )
    p.add_argument(
        "--no-csv",
        action="store_true",
        help="Print only, do not write CSV",
    )
    args = p.parse_args()

    if args.stars:
        stars = list(args.stars)
    else:
        stars = sorted(discover_astero_kpf_targets())
        stars = [s for s in stars if os.path.isfile(os.path.join(KPF_DIR, f"{s}_kpf.npz"))]

    rows: list[dict[str, float | str]] = []
    for sid in stars:
        path = os.path.join(KPF_DIR, f"{sid}_kpf.npz")
        if not os.path.isfile(path):
            print(f"WARNING: missing {path}", file=sys.stderr)
            continue
        z = np.load(path)
        m = snr_from_npz(z)
        row = {"star_id": sid, **m}
        rows.append(row)

    if not rows:
        print("No spectra processed.", file=sys.stderr)
        raise SystemExit(1)

    fieldnames = ["star_id", "snr_median_all"] + [
        f"snr_line{li}_fit_window" for li in FE_LINE_INDICES
    ]
    header_disp = ["star_id", "median_all", "line6", "line10", "line11", "line18"]

    print("\nMedian S/N (flux_cn / flux_err_cn)\n")
    hdr = f"{header_disp[0]:<14}" + "".join(f"{h:>12}" for h in header_disp[1:])
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        print(
            f"{row['star_id']:<14}"
            + "".join(f"{row[k]:>12.1f}" for k in fieldnames[1:])
        )

    if not args.no_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
