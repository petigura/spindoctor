"""
Discover velocimeter KIC targets that have KPF L1 (and optionally L2) FITS on disk.

Star lists come from the velocimeter ``sample.csv`` (not ``doyle_tables.STARS``):

- **Doyle subsample**: rows with ``in_Doyle`` true (used for Doyle-focused workflows).
- **ASTERO subsample**: rows with ``sample`` = ``ASTERO`` (full asteroseismology KPF set).

Override path with env ``VELOCIMETER_SAMPLE_CSV``.

Paths match ``load_kpf_doyle.py`` / the velocimeter KPF layout.
Override L1/L2 with env ``KPF_L1_DIR`` / ``KPF_L2_DIR`` if your tree is elsewhere.

Matching is **exact** on the FITS stem: ``{id}_L1.fits`` must match ``starname`` in the CSV
(e.g. ``KIC7970740``).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Optional

import sys

_FIL_LINES = Path(__file__).resolve().parent.parent / "fitting-independent-lines"
if str(_FIL_LINES) not in sys.path:
    sys.path.insert(0, str(_FIL_LINES))
from doyle_tables import vmic_bruntt2012  # noqa: E402

_DEFAULT_L1 = "/Users/petigura/code/velocimeter/data/L1"
_DEFAULT_L2 = "/Users/petigura/code/velocimeter/data/L2"
_DEFAULT_SAMPLE_CSV = "/Users/petigura/code/velocimeter/data/sample.csv"
KPF_L1_DIR = Path(os.environ.get("KPF_L1_DIR", _DEFAULT_L1))
KPF_L2_DIR = Path(os.environ.get("KPF_L2_DIR", _DEFAULT_L2))


def _sample_csv_path(explicit: Optional[Path] = None) -> Path:
    return Path(explicit or os.environ.get("VELOCIMETER_SAMPLE_CSV", _DEFAULT_SAMPLE_CSV))


def _parse_bool(s: str | None) -> bool:
    return str(s or "").strip().upper() in ("TRUE", "1", "YES")


def _row_in_sample_subset(row: dict[str, Any], subset: str) -> bool:
    subset = subset.lower()
    if subset == "doyle":
        return _parse_bool(row.get("in_Doyle"))
    if subset == "astero":
        return (row.get("sample") or "").strip().upper() == "ASTERO"
    raise ValueError(f"subset must be 'doyle' or 'astero', got {subset!r}")


def load_sample_subset_rows(
    sample_csv: Optional[Path] = None, subset: str = "doyle"
) -> list[dict[str, Any]]:
    """
    Stars in a velocimeter subsample: ``sample.csv`` rows matching ``subset`` (``doyle`` or
    ``astero``) and ``starname`` starting with ``KIC``.

    Each row dict has at least: ``id``, ``teff`` (float or None from ``lit_teff``),
    ``spectra_exists`` (bool from ``spectra_exists``).
    """
    subset = subset.lower()
    if subset not in ("doyle", "astero"):
        raise ValueError("subset must be 'doyle' or 'astero'")
    path = _sample_csv_path(sample_csv)
    if not path.is_file():
        raise FileNotFoundError(
            f"Velocimeter sample.csv not found: {path}\n"
            "  Set VELOCIMETER_SAMPLE_CSV or pass sample_csv= to load_sample_subset_rows."
        )
    out: dict[str, dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not _row_in_sample_subset(row, subset):
                continue
            sid = (row.get("starname") or "").strip()
            if not sid.startswith("KIC"):
                continue
            teff: float | None
            raw_t = (row.get("lit_teff") or "").strip()
            if raw_t:
                try:
                    teff = float(raw_t)
                except ValueError:
                    teff = None
            else:
                teff = None
            out[sid] = {
                "id": sid,
                "teff": teff,
                "spectra_exists": _parse_bool(row.get("spectra_exists")),
            }
    return sorted(out.values(), key=lambda r: r["id"])


def load_doyle_sample_rows(sample_csv: Optional[Path] = None) -> list[dict[str, Any]]:
    """Velocimeter Doyle subsample: ``in_Doyle`` rows (see ``load_sample_subset_rows``)."""
    return load_sample_subset_rows(sample_csv, "doyle")


def load_astero_sample_rows(sample_csv: Optional[Path] = None) -> list[dict[str, Any]]:
    """Velocimeter ASTERO subsample: ``sample`` = ``ASTERO`` (see ``load_sample_subset_rows``)."""
    return load_sample_subset_rows(sample_csv, "astero")


def _float_cell(row: dict[str, Any], key: str, default: Optional[float] = None) -> Optional[float]:
    raw = (row.get(key) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def build_star_params_from_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    """
    Map one velocimeter ``sample.csv`` row to the ``STAR_PARAMS`` dict shape used in
    ``fitting-independent-lines`` (teff, logg, vmic, vsini, vsini_err, vmac, feh).

    ``vmic`` is not in the CSV; we set it from Bruntt et al. (2012) eq. (2) using
    ``lit_teff`` and the adopted ``log g``. ``vsini`` / ``vsini_err`` follow
    ``use_vsini`` (``doyle_vsini`` vs ``lit_vsini``) and ``e_use_vsini_*`` column indirection.
    """
    sid = (row.get("starname") or "").strip()
    teff_v = _float_cell(row, "lit_teff")
    teff_i = int(round(teff_v)) if teff_v is not None else 5777

    e_lit = _float_cell(row, "e_lit_teff")
    if e_lit is not None and e_lit > 0:
        teff_err = float(e_lit)
    else:
        e_up = _float_cell(row, "e_lit_teff_up")
        e_dn = _float_cell(row, "e_lit_teff_dn")
        if e_up is not None and e_dn is not None:
            teff_err = 0.5 * (e_up + e_dn)
        elif e_up is not None:
            teff_err = float(e_up)
        elif e_dn is not None:
            teff_err = float(e_dn)
        else:
            teff_err = 60.0

    ug = (row.get("use_logg") or "lit_logg").strip()
    logg_v = _float_cell(row, ug)
    if logg_v is None and ug != "lit_logg":
        logg_v = _float_cell(row, "lit_logg")
    if logg_v is None:
        logg_v = 4.4

    feh_v = _float_cell(row, "lit_feh", 0.0)
    if feh_v is None:
        feh_v = 0.0

    vmac_v = _float_cell(row, "doyle_vmac_val")
    if vmac_v is None:
        vmac_v = 3.0

    mode = (row.get("use_vsini") or "").strip()
    if mode == "doyle_vsini":
        vs = _float_cell(row, "doyle_vsini")
        ek = (row.get("e_use_vsini_up") or "e_doyle_vsini").strip()
        err = _float_cell(row, ek, 0.2)
    elif mode == "lit_vsini":
        vs = _float_cell(row, "lit_vsini")
        ek = (row.get("e_use_vsini_up") or "e_lit_vsini_up").strip()
        err = _float_cell(row, ek, 0.2)
    else:
        vs = _float_cell(row, "doyle_vsini") or _float_cell(row, "lit_vsini")
        err = 0.5
    if vs is None:
        vs = 2.0
    if err is None or err <= 0:
        err = 0.2

    # Literature v sin i (for MAP prior): always from lit_vsini / e_lit_vsini_* in sample.csv
    lit_vs = _float_cell(row, "lit_vsini")
    le_up = _float_cell(row, "e_lit_vsini_up")
    le_dn = _float_cell(row, "e_lit_vsini_dn")
    if le_up is not None and le_dn is not None and le_up > 0 and le_dn > 0:
        lit_vsini_err = 0.5 * (le_up + le_dn)
    elif le_up is not None and le_up > 0:
        lit_vsini_err = float(le_up)
    elif le_dn is not None and le_dn > 0:
        lit_vsini_err = float(le_dn)
    else:
        lit_vsini_err = 0.2
    if lit_vs is None:
        lit_vs = float(vs)

    numax_v = _float_cell(row, "compt_numax")
    numax_err_v = _float_cell(row, "e_compt_numax")

    teff_for_vmic = float(teff_v) if teff_v is not None else float(teff_i)
    vmic_val = vmic_bruntt2012(teff_for_vmic, float(logg_v))

    out: dict[str, Any] = {
        "id": sid,
        "teff": teff_i,
        "teff_err": float(teff_err),
        "logg": float(logg_v),
        "vmic": float(vmic_val),
        "vsini": float(vs),
        "vsini_err": float(err),
        "vmac": float(vmac_v),
        "feh": float(feh_v),
        "lit_vsini": float(lit_vs),
        "lit_vsini_err": float(lit_vsini_err),
    }
    if numax_v is not None:
        out["numax"] = float(numax_v)
    if numax_err_v is not None:
        out["numax_err"] = float(numax_err_v)
    return out


def load_star_params_map_from_sample(
    sample_csv: Optional[Path] = None, subset: str = "astero"
) -> dict[str, dict[str, Any]]:
    """
    ``starname`` -> parameter dict for every KIC in the chosen ``sample.csv`` subset.

    ``subset`` is ``doyle`` (``in_Doyle``) or ``astero`` (``sample`` = ``ASTERO``).
    Default ``astero`` matches the full ASTERO KPF subsample used by
    ``discover_kpf_targets(..., subset='astero')``.
    """
    subset = subset.lower()
    if subset not in ("doyle", "astero"):
        raise ValueError("subset must be 'doyle' or 'astero'")
    path = _sample_csv_path(sample_csv)
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not _row_in_sample_subset(row, subset):
                continue
            sid = (row.get("starname") or "").strip()
            if not sid.startswith("KIC"):
                continue
            out[sid] = build_star_params_from_sample_row(row)
    return out


def l1_star_stems(l1_dir: Optional[Path] = None) -> set[str]:
    """Set of star name stems for every ``*_L1.fits`` in ``l1_dir`` (filename without ``_L1.fits``)."""
    root = l1_dir if l1_dir is not None else KPF_L1_DIR
    if not root.is_dir():
        return set()
    return {p.stem.replace("_L1", "") for p in root.glob("*_L1.fits")}


def crossmatch_doyle_table_to_kpf(
    l1_dir: Optional[Path] = None,
    l2_dir: Optional[Path] = None,
    sample_csv: Optional[Path] = None,
):
    """
    Cross-match velocimeter Doyle subsample (``sample.csv``, ``in_Doyle``) to KPF L1/L2 files.

    Returns a list of dicts with keys: ``id``, ``teff``, ``has_l1``, ``has_l2``, ``note``.
    """
    l1 = l1_dir if l1_dir is not None else KPF_L1_DIR
    l2 = l2_dir if l2_dir is not None else KPF_L2_DIR
    stems = l1_star_stems(l1)
    rows = []
    for s in load_doyle_sample_rows(sample_csv=sample_csv):
        sid = s["id"]
        note = ""
        has_l1 = sid in stems
        has_l2 = (l2 / f"{sid}_L2.fits").is_file()
        if not has_l1:
            note = f"no {sid}_L1.fits under {l1}"
        elif not has_l2:
            note = f"no {sid}_L2.fits under {l2}"
        rows.append(
            {
                "id": sid,
                "teff": s["teff"],
                "has_l1": has_l1,
                "has_l2": has_l2,
                "note": note,
            }
        )
    return rows


def discover_kpf_targets(
    require_l2: bool = True,
    sample_csv: Optional[Path] = None,
    subset: str = "astero",
):
    """
    Return sorted KIC ids in velocimeter ``sample.csv`` for ``subset`` (``doyle`` or ``astero``)
    that have ``{id}_L1.fits`` under ``KPF_L1_DIR``. If ``require_l2`` (default), also require
    ``{id}_L2.fits`` under ``KPF_L2_DIR`` (needed for extraction).
    """
    subset = subset.lower()
    if subset not in ("doyle", "astero"):
        raise ValueError("subset must be 'doyle' or 'astero'")
    stems = l1_star_stems(KPF_L1_DIR)
    found = []
    for s in load_sample_subset_rows(sample_csv=sample_csv, subset=subset):
        sid = s["id"]
        if sid not in stems:
            continue
        if require_l2 and not (KPF_L2_DIR / f"{sid}_L2.fits").is_file():
            continue
        found.append(sid)
    return found


def discover_doyle_kpf_targets(require_l2: bool = True, sample_csv: Optional[Path] = None):
    """Same as ``discover_kpf_targets(..., subset='doyle')``."""
    return discover_kpf_targets(
        require_l2=require_l2, sample_csv=sample_csv, subset="doyle"
    )


def discover_astero_kpf_targets(require_l2: bool = True, sample_csv: Optional[Path] = None):
    """Same as ``discover_kpf_targets(..., subset='astero')``."""
    return discover_kpf_targets(
        require_l2=require_l2, sample_csv=sample_csv, subset="astero"
    )
