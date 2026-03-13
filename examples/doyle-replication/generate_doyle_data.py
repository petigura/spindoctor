"""
Generate synthetic spectra for all Doyle stars at R=80k and R=100k.

For each star and resolution, synthesizes all 20 Doyle line windows,
applies broadening, adds Poisson noise (S/N=100), and saves to .npz.

Usage (run from examples/doyle-replication/):
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor python -u generate_doyle_data.py
"""

import os
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use("Agg")
import time
import numpy as np
from juliacall import Main as jl

from doyle_tables import DOYLE_LINES, STARS

# --- Julia setup ---
print("Loading Julia pipeline ...")
jl.seval("using Korg, ForwardDiff")
jl.seval('include("flux_pipeline_chunks.jl")')

precompute_all_chunks = jl.precompute_all_chunks
apply_broadening_single = jl.apply_broadening_single

SNR = 100
RESOLUTIONS = [100_000]
SEED = 42

STAR_IDS = {"Sun", "KIC7970740", "KIC1435467"}


def add_poisson_noise(flux, snr, rng):
    flux_clipped = np.clip(flux, 1e-6, None)
    flux_err = np.sqrt(flux_clipped) / snr
    flux_noisy = flux + rng.normal(0, flux_err)
    return flux_noisy, flux_err


def generate_star(star, R, rng):
    """Generate synthetic noisy spectra for one star at one resolution."""
    wav_chunks_jl, flux_lsf_chunks_jl = precompute_all_chunks(
        float(star["teff"]), star["logg"], star["feh"], star["vmic"], R,
    )

    all_wav = []
    all_flux_true = []
    all_flux_noisy = []
    all_flux_err = []
    chunk_slices = []
    offset = 0

    for i in range(len(DOYLE_LINES)):
        wav_i = np.array(wav_chunks_jl[i])
        flux_broad_i = np.array(apply_broadening_single(
            wav_chunks_jl[i], flux_lsf_chunks_jl[i],
            star["vsini"], star["vmac"],
        ))
        flux_noisy_i, flux_err_i = add_poisson_noise(flux_broad_i, SNR, rng)

        n = len(wav_i)
        chunk_slices.append((offset, offset + n))
        offset += n

        all_wav.append(wav_i)
        all_flux_true.append(flux_broad_i)
        all_flux_noisy.append(flux_noisy_i)
        all_flux_err.append(flux_err_i)

    return {
        "wav": np.concatenate(all_wav),
        "flux_true": np.concatenate(all_flux_true),
        "flux_noisy": np.concatenate(all_flux_noisy),
        "flux_err": np.concatenate(all_flux_err),
        "chunk_slices": np.array(chunk_slices),
        "teff": star["teff"],
        "logg": star["logg"],
        "feh": star["feh"],
        "vmic": star["vmic"],
        "vsini": star["vsini"],
        "vmac": star["vmac"],
        "R": R,
        "snr": SNR,
        "star_id": star["id"],
    }


def main():
    rng = np.random.default_rng(seed=SEED)

    for star in [s for s in STARS if s["id"] in STAR_IDS]:
        for R in RESOLUTIONS:
            tag = f"R{R // 1000}k"
            print(f"\n--- {star['id']} at {tag} ---")
            t0 = time.time()

            result = generate_star(star, R, rng)

            outfile = f"output/{star['id']}_{tag}.npz"
            np.savez(outfile, **result)
            elapsed = time.time() - t0
            n_pix = len(result["wav"])
            print(f"  {n_pix} pixels, {elapsed:.1f}s  -> {outfile}")

    print("\nDone generating all synthetic data.")


if __name__ == "__main__":
    main()
