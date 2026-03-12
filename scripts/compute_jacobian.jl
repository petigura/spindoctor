"""
Compute the full Jacobian of the Korg+Hirano synthesis pipeline via ForwardDiff.

All 6 parameters [Teff, logg, M_H, vmic, vsini, zeta_RT] are differentiated
via autodiff in a single pass.

Saves results to derivatives_autodiff.npz for Python plotting.
"""

using Korg, ForwardDiff, NPZ
include("../broadening.jl")

# --- Configuration ---
const WAVMIN = 5160.0
const WAVMAX = 5210.0
const R_INST = 100_000

const TEFF0  = 5777.0
const LOGG0  = 4.44
const FEH0   = 0.0
const VMIC0  = 1.0    # km/s
const VSINI0 = 2.0    # km/s
const ZETA0  = 4.0    # km/s

const linelist = Korg.get_VALD_solar_linelist()

"""
Full synthesis pipeline as a function of p = [Teff, logg, M_H, vmic, vsini_kms, zeta_kms].
Korg handles atmosphere + radiative transfer + LSF.
Hirano kernel handles combined rotation + macroturbulence.
"""
function flux_pipeline(p)
    Teff, logg, M_H, vmic, vsini_kms, zeta_kms = p

    A_X = Korg.format_A_X(M_H)
    atm = Korg.interpolate_marcs(Teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, linelist, A_X, (WAVMIN, WAVMAX);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)

    flux_rect = sol.flux ./ sol.cntm
    wls = collect(sol.wavelengths)
    flux_lsf = Korg.apply_LSF(flux_rect, wls, R_INST)

    # Hirano kernel (m/s) — ys may be Dual from Korg autodiff
    flux_broad = convolve_hirano(wls, flux_lsf,
                                 vsini_kms * 1e3, zeta_kms * 1e3)
    return flux_broad
end

# --- Get wavelength grid ---
println("Getting wavelength grid...")
WAV = let
    A_X = Korg.format_A_X(FEH0)
    atm = Korg.interpolate_marcs(TEFF0, LOGG0, A_X)
    sol = Korg.synthesize(atm, linelist, A_X, (WAVMIN, WAVMAX); vmic=VMIC0)
    collect(sol.wavelengths)
end
println("  $(length(WAV)) pixels")

# --- Compute fiducial spectrum ---
p0 = [TEFF0, LOGG0, FEH0, VMIC0, VSINI0, ZETA0]
println("\nComputing fiducial spectrum...")
f0 = flux_pipeline(p0)

# --- Compute full Jacobian ---
println("Computing Jacobian via ForwardDiff (6 parameters, all autodiff)...")
t0 = time()
J = ForwardDiff.jacobian(flux_pipeline, p0)
dt = time() - t0
println("  Jacobian shape: $(size(J)), computed in $(round(dt; digits=1)) s")

param_names = ["Teff", "logg", "M_H", "vmic", "vsini", "zeta"]
for (i, name) in enumerate(param_names)
    println("  Max |df/d$name|:  $(maximum(abs.(J[:, i])))")
end

# --- Save ---
println("\nSaving to derivatives_autodiff.npz...")
npzwrite("../output/derivatives_autodiff.npz", Dict(
    "wav"       => WAV,
    "flux"      => collect(f0),
    "dfdTeff"   => J[:, 1],
    "dfdlogg"   => J[:, 2],
    "dfdMH"     => J[:, 3],
    "dfdvmic"   => J[:, 4],
    "dfdvsini"  => J[:, 5],
    "dfdzeta"   => J[:, 6],
    "params"    => p0,
))
println("Done.")
