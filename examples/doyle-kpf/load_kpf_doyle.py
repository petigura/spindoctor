"""
Extract Doyle line windows from KPF L1 FITS files.

For each target star, reads the KPF L1 file, extracts ±3 Å windows around
each of the 20 Doyle lines, applies barycentric + systemic velocity correction
(CCFRV from L2 + BARYVEL from L1), and saves continuum-normalized flux.

Usage (run from examples/doyle-kpf/):
    conda run -n velo python load_kpf_doyle.py
"""

import argparse
import numpy as np
from pathlib import Path
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from doyle_tables import DOYLE_LINES, LINE_WINDOW_HALF_WIDTH
from doyle_kpf_discover import KPF_L1_DIR, KPF_L2_DIR, discover_kpf_targets

# --- Configuration ---
TRACE = 2  # main science fiber
HALF_WIDTH = LINE_WINDOW_HALF_WIDTH  # 3.0 Å
C_KMS = 299792.458


def air_to_vacuum(wave_air):
    """Convert air wavelengths to vacuum (Morton 2000 IAU standard)."""
    s2 = (1e4 / wave_air) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wave_air * n


# Precompute vacuum wavelengths for Doyle line centers
DOYLE_LINES_VAC = [(air_to_vacuum(wl), sp, chi, loggf)
                   for wl, sp, chi, loggf in DOYLE_LINES]


def find_best_order(line_wav_air, chip_wav, half_width):
    """Find the order with best margin around a ±half_width window."""
    best_order = None
    best_margin = -np.inf
    for o in range(chip_wav.shape[0]):
        wmin, wmax = chip_wav[o].min(), chip_wav[o].max()
        if wmin == 0 and wmax == 0:
            continue
        margin = min((line_wav_air - half_width) - wmin,
                     wmax - (line_wav_air + half_width))
        if margin > best_margin:
            best_margin = margin
            best_order = o
    return best_order, best_margin


def read_velocities(starname):
    """Read CCFRV (systemic, km/s) from L2 and BARYVEL (m/s) from L1."""
    l2_path = KPF_L2_DIR / f"{starname}_L2.fits"
    l1_path = KPF_L1_DIR / f"{starname}_L1.fits"

    with fits.open(l2_path) as hdul:
        ccfrv_kms = hdul["PRIMARY"].header["CCFRV"]

    with fits.open(l1_path) as hdul:
        baryvel_ms = hdul["BARY_CORR"].data["BARYVEL"][0]

    return ccfrv_kms, baryvel_ms / 1000.0


def extract_doyle_chunks(starname, verbose=True):
    """
    Extract ±3 Å windows around all 20 Doyle lines from a KPF L1 file.
    Reads systemic velocity from L2 CCFRV and barycentric velocity from L1.
    """
    ccfrv_kms, baryvel_kms = read_velocities(starname)

    # The observed wavelength is shifted by the star's motion and Earth's motion.
    # CCFRV = barycentric stellar RV; BARYVEL = observer velocity toward star.
    # Observed shift: v_obs = CCFRV - BARYVEL  (BARYVEL corrects obs->bary)
    # To undo: lambda_rest = lambda_obs / doppler(v_obs)
    v_obs_kms = ccfrv_kms - baryvel_kms
    doppler_factor = np.sqrt((1 + v_obs_kms / C_KMS) / (1 - v_obs_kms / C_KMS))

    if verbose:
        print(f"  CCFRV (systemic): {ccfrv_kms:+.3f} km/s")
        print(f"  BARYVEL:          {baryvel_kms:+.3f} km/s")
        print(f"  v_obs = CCFRV - BARYVEL: {v_obs_kms:+.3f} km/s")

    fitsfile = KPF_L1_DIR / f"{starname}_L1.fits"
    hdul = fits.open(fitsfile)

    wav_green = hdul["GREEN_SCI_WAVE2"].data
    wav_red = hdul["RED_SCI_WAVE2"].data

    all_wav = []
    all_flux_cn = []
    all_flux_err_cn = []
    chunk_slices = []
    chunk_info = []
    offset = 0

    # KPF L1 wavelengths are in vacuum (vacuum-enclosed spectrograph with
    # vacuum wavelength calibration), so use vacuum Doyle line centers for
    # order selection and window extraction.
    for (line_wav_air, species, chi, loggf), (line_wav_vac, _, _, _) in zip(
            DOYLE_LINES, DOYLE_LINES_VAC):
        best_green_order, margin_green = find_best_order(line_wav_vac, wav_green, HALF_WIDTH)
        best_red_order, margin_red = find_best_order(line_wav_vac, wav_red, HALF_WIDTH)

        if margin_green >= margin_red:
            chip, order = "GREEN", best_green_order
            margin = margin_green
        else:
            chip, order = "RED", best_red_order
            margin = margin_red

        if margin < 0:
            print(f"  WARNING: line {line_wav_air:.3f} Å ({species}) margin {margin:.1f} Å < 0")

        wav_raw = hdul[f"{chip}_SCI_WAVE2"].data[order][::-1]
        flux_cn = hdul[f"SCI{TRACE}_{chip}_FLUX_CONT_NORM"].data[order][::-1]
        flux_raw = hdul[f"{chip}_SCI_FLUX{TRACE}"].data[order][::-1]
        flux_var = hdul[f"{chip}_SCI_VAR{TRACE}"].data[order][::-1]

        wav_rest = wav_raw / doppler_factor

        mask = (wav_rest >= line_wav_vac - HALF_WIDTH) & (wav_rest <= line_wav_vac + HALF_WIDTH)
        wav_sel = wav_rest[mask]
        flux_cn_sel = flux_cn[mask]
        flux_raw_sel = flux_raw[mask]
        flux_var_sel = np.abs(flux_var[mask])

        safe_flux = np.where(flux_raw_sel > 0, flux_raw_sel, 1.0)
        flux_err_cn = np.sqrt(flux_var_sel) * np.abs(flux_cn_sel) / safe_flux

        n_pix = len(wav_sel)
        chunk_slices.append((offset, offset + n_pix))
        offset += n_pix

        # L1 wavelengths are already in vacuum — no conversion needed
        all_wav.append(wav_sel)
        all_flux_cn.append(flux_cn_sel)
        all_flux_err_cn.append(flux_err_cn)
        chunk_info.append({
            "line_wav_air": line_wav_air, "line_wav_vac": line_wav_vac,
            "species": species,
            "chip": chip, "order": order, "n_pix": n_pix, "margin": margin,
        })

        if verbose:
            snr = np.median(flux_cn_sel / flux_err_cn) if np.all(flux_err_cn > 0) else 0
            print(f"  {line_wav_air:8.3f} Å {species:6s}  {chip:5s} ord {order:2d}  "
                  f"{n_pix:4d} px  margin {margin:5.1f} Å  SNR~{snr:.0f}")

    hdul.close()

    return {
        "wav": np.concatenate(all_wav),
        "flux_cn": np.concatenate(all_flux_cn),
        "flux_err_cn": np.concatenate(all_flux_err_cn),
        "chunk_slices": np.array(chunk_slices),
        "chunk_info": chunk_info,
        "ccfrv_kms": ccfrv_kms,
        "baryvel_kms": baryvel_kms,
        "v_obs_kms": v_obs_kms,
    }


def plot_extraction(starname, result, outfile):
    """Diagnostic plot: all 20 Doyle line windows from KPF data."""
    fig, axes = plt.subplots(5, 4, figsize=(16, 12))
    axes = axes.ravel()

    for i, info in enumerate(result["chunk_info"]):
        ax = axes[i]
        s0, s1 = result["chunk_slices"][i]
        wav = result["wav"][s0:s1]
        flux = result["flux_cn"][s0:s1]
        err = result["flux_err_cn"][s0:s1]

        ax.plot(wav, flux, "k-", lw=0.5)
        ax.fill_between(wav, flux - err, flux + err, alpha=0.2, color="gray")
        ax.axvline(info["line_wav_vac"], color="r", ls="--", lw=0.5, alpha=0.7)
        ax.set_ylim(0.0, 1.15)
        ax.set_title(f"{info['line_wav_air']:.1f} {info['species']}  "
                     f"({info['chip'][0]}{info['order']})", fontsize=8)
        ax.tick_params(labelsize=6)

    v = result["v_obs_kms"]
    fig.suptitle(f"{starname} — KPF Doyle lines (vacuum λ, v_obs={v:+.1f} km/s)", fontsize=12)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="Extract Doyle line windows from KPF L1 data")
    parser.add_argument("--stars", nargs="*", default=None,
                        help="Star IDs to process (default: see --subset)")
    parser.add_argument(
        "--subset",
        choices=["doyle", "astero"],
        default="astero",
        help=(
            "Velocimeter sample.csv subset when --stars is omitted: "
            "doyle (in_Doyle) or astero (sample=ASTERO). Default: astero."
        ),
    )
    args = parser.parse_args()

    stars_to_process = (
        args.stars if args.stars else discover_kpf_targets(subset=args.subset)
    )
    print(f"KIC targets ({args.subset}) with L1+L2: {stars_to_process}")

    for starname in stars_to_process:
        l1 = KPF_L1_DIR / f"{starname}_L1.fits"
        l2 = KPF_L2_DIR / f"{starname}_L2.fits"
        if not l1.exists() or not l2.exists():
            print(f"WARNING: missing L1 or L2 for {starname}, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"Extracting {starname}")
        print(f"{'='*60}")

        result = extract_doyle_chunks(starname)

        n_pix = len(result["wav"])
        n_chunks = len(result["chunk_info"])
        print(f"  Total: {n_pix} pixels across {n_chunks} chunks")

        outfile = f"output/{starname}_kpf.npz"
        np.savez(
            outfile,
            wav=result["wav"],
            flux_cn=result["flux_cn"],
            flux_err_cn=result["flux_err_cn"],
            chunk_slices=result["chunk_slices"],
            star_id=starname,
            ccfrv_kms=result["ccfrv_kms"],
            baryvel_kms=result["baryvel_kms"],
            v_obs_kms=result["v_obs_kms"],
        )
        print(f"  Saved: {outfile}")

        plot_extraction(starname, result, f"output/{starname}_kpf_extraction.png")


if __name__ == "__main__":
    main()
