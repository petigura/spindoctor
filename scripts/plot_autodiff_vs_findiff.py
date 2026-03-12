"""
Side-by-side comparison of autodiff vs finite-difference spectral derivatives.

Left column: autodiff (blue) and finite-diff (red dashed) overlaid.
Right column: residual (autodiff − finite-diff).
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

# --- Configuration ---
TEFF0 = 5777
LOGG0 = 4.44
FEH0 = 0.0
VMIC0 = 1.0
VSINI0 = 2.0
ZETA0 = 4.0
R = 100_000

# --- Load both ---
ad = np.load("../output/derivatives_autodiff.npz")
fd = np.load("../output/derivatives_findiff.npz")
wav = ad["wav"]

keys = ["dfdTeff", "dfdlogg", "dfdMH", "dfdvmic", "dfdvsini", "dfdzeta"]
scales = [100, 0.1, 0.01, 0.1, 1.0, 1.0]
labels = [
    r"$\Delta f$ per 100 K ($T_{\rm eff}$)",
    r"$\Delta f$ per 0.1 dex ($\log g$)",
    r"$\Delta f$ per 0.01 dex ([Fe/H])",
    r"$\Delta f$ per 0.1 km/s ($\xi$)",
    r"$\Delta f$ per 1 km/s ($v\sin i$)",
    r"$\Delta f$ per 1 km/s ($\zeta_{\rm RT}$)",
]

nparams = len(keys)
fig, axes = plt.subplots(nparams, 2, figsize=(16, 2.4 * nparams),
                         sharex="col", gridspec_kw={"width_ratios": [3, 1],
                                                     "wspace": 0.25,
                                                     "hspace": 0.08})

fig.suptitle(
    f"Autodiff vs Finite Difference (R={R:,}):  "
    f"$T_{{\\rm eff}}$={TEFF0} K,  log g={LOGG0},  [Fe/H]={FEH0},  "
    f"$v\\sin i$={VSINI0},  $\\zeta_{{\\rm RT}}$={ZETA0},  $\\xi$={VMIC0} km/s",
    fontsize=11, y=0.995,
)

zoom = (wav >= 5188) & (wav <= 5198)

for i, (key, scale, label) in enumerate(zip(keys, scales, labels)):
    d_ad = ad[key] * scale
    d_fd = fd[key] * scale
    residual = d_ad - d_fd

    ax_over = axes[i, 0]
    ax_resid = axes[i, 1]

    ax_over.plot(wav, d_ad, "C0", lw=0.8, label="autodiff")
    ax_over.plot(wav, d_fd, "C3", lw=0.8, ls="--", label="finite diff")
    ax_over.axhline(0, color="gray", ls="--", lw=0.4)
    ax_over.set_ylabel(label, fontsize=8)

    ax_resid.plot(wav[zoom], residual[zoom], "C4", lw=0.7)
    ax_resid.axhline(0, color="gray", ls="--", lw=0.4)

    max_resid = np.max(np.abs(residual))
    max_deriv = np.max(np.abs(d_ad))
    frac = max_resid / max_deriv if max_deriv > 0 else 0
    ax_resid.set_ylabel(f"residual\n(max {frac:.1e})", fontsize=7)

    if i == 0:
        ax_over.legend(fontsize=8, loc="upper right")
        ax_resid.set_title(r"Zoom: 5188–5198 $\AA$" "\n(autodiff $-$ finite diff)",
                           fontsize=9)

axes[-1, 0].set_xlabel(r"Wavelength ($\AA$)")
axes[-1, 1].set_xlabel(r"Wavelength ($\AA$)")

fig.savefig("../output/autodiff_vs_findiff.png", dpi=150, bbox_inches="tight")
print("Saved autodiff_vs_findiff.png")
plt.close(fig)
