#!/usr/bin/env python3
"""
Cross-match velocimeter Doyle subsample (``sample.csv``, column ``in_Doyle``) to KPF L1/L2 filenames.

Run from ``examples/doyle-kpf/``:
    conda run -n spindoctor python crossmatch_doyle_l1.py
    conda run -n spindoctor python crossmatch_doyle_l1.py --l1-dir /path/to/L1 --l2-dir /path/to/L2

Matching is **exact string** on the FITS stem: ``KIC7970740`` requires ``KIC7970740_L1.fits``.
Star list comes from ``VELOCIMETER_SAMPLE_CSV`` (default: velocimeter ``data/sample.csv``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from doyle_kpf_discover import (
    KPF_L1_DIR,
    KPF_L2_DIR,
    crossmatch_doyle_table_to_kpf,
    l1_star_stems,
    load_doyle_sample_rows,
)


def main():
    p = argparse.ArgumentParser(description="Cross-match velocimeter Doyle sample to KPF L1/L2 filenames")
    p.add_argument(
        "--l1-dir",
        type=Path,
        default=None,
        help=f"Directory containing *_L1.fits (default: {KPF_L1_DIR})",
    )
    p.add_argument(
        "--l2-dir",
        type=Path,
        default=None,
        help=f"Directory containing *_L2.fits (default: {KPF_L2_DIR})",
    )
    p.add_argument(
        "--sample-csv",
        type=Path,
        default=None,
        help="Velocimeter sample.csv (default: VELOCIMETER_SAMPLE_CSV or data/sample.csv next to L1)",
    )
    args = p.parse_args()
    l1_dir = args.l1_dir or KPF_L1_DIR
    l2_dir = args.l2_dir or KPF_L2_DIR
    sample_csv = args.sample_csv

    if not l1_dir.is_dir():
        print(f"ERROR: L1 directory does not exist or is not a directory: {l1_dir}")
        print("  Set --l1-dir, or export KPF_L1_DIR to your velocimeter KPF L1 folder.")
        raise SystemExit(1)

    rows = crossmatch_doyle_table_to_kpf(
        l1_dir=l1_dir, l2_dir=l2_dir, sample_csv=sample_csv
    )
    stems = l1_star_stems(l1_dir)
    doyle_kic_ids = {r["id"] for r in load_doyle_sample_rows(sample_csv=sample_csv)}

    print("Velocimeter Doyle subsample (sample.csv, in_Doyle) vs KPF files")
    print(f"  L1 dir: {l1_dir}  ({len(stems)} *_L1.fits)")
    print(f"  L2 dir: {l2_dir}")
    print()
    print(f"{'id':<14} {'Teff':>6}  {'L1':>4}  {'L2':>4}  note")
    print("-" * 72)
    for r in rows:
        l1 = "yes" if r["has_l1"] else "no"
        l2 = "yes" if r["has_l2"] else "no"
        note = r.get("note") or ""
        teff = r["teff"]
        teff_s = f"{teff:>6.0f}" if teff is not None else "   NaN"
        print(f"{r['id']:<14} {teff_s}  {l1:>4}  {l2:>4}  {note}")

    print()
    fit_ready = [r["id"] for r in rows if r["id"].startswith("KIC") and r["has_l1"] and r["has_l2"]]
    print(f"Doyle KIC stars ready for load_kpf_doyle / fitting (L1+L2): {len(fit_ready)}")
    print(f"  {fit_ready}")

    kic_on_disk = {s for s in stems if s.startswith("KIC")}
    only_disk = sorted(kic_on_disk - doyle_kic_ids)
    print()
    print(
        f"Other KIC*_L1.fits on disk (not in velocimeter Doyle sample): {len(only_disk)} "
        f"(many KPF targets; Doyle list is from sample.csv in_Doyle.)"
    )
    if only_disk:
        print(f"  e.g. {', '.join(only_disk[:12])}{' ...' if len(only_disk) > 12 else ''}")


if __name__ == "__main__":
    main()
