# Compute the Jacobian via centered finite differences for comparison
# with the ForwardDiff autodiff Jacobian.

using Korg, NPZ
include("../broadening.jl")

# --- Configuration (must match compute_jacobian.jl) ---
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
N = length(WAV)
println("  $N pixels")

# --- Fiducial ---
p0 = [TEFF0, LOGG0, FEH0, VMIC0, VSINI0, ZETA0]
println("\nComputing fiducial spectrum...")
f0 = flux_pipeline(p0)

# --- Centered finite differences ---
param_names = ["Teff", "logg", "M_H", "vmic", "vsini", "zeta"]
# Step sizes chosen to be small but numerically stable
h = [1.0, 0.01, 0.01, 0.01, 0.01, 0.01]

J = zeros(N, 6)
println("\nComputing Jacobian via centered finite differences...")
t_start = time()
for i in 1:6
    p_plus  = copy(p0); p_plus[i]  += h[i]
    p_minus = copy(p0); p_minus[i] -= h[i]
    f_plus  = flux_pipeline(p_plus)
    f_minus = flux_pipeline(p_minus)
    J[:, i] = (f_plus .- f_minus) ./ (2 * h[i])
    println("  df/d$(param_names[i]):  max |deriv| = $(maximum(abs.(J[:, i])))")
end
dt = time() - t_start
println("  Computed in $(round(dt; digits=1)) s")

# --- Save ---
println("\nSaving to derivatives_findiff.npz...")
npzwrite("../output/derivatives_findiff.npz", Dict(
    "wav"       => WAV,
    "flux"      => collect(f0),
    "dfdTeff"   => J[:, 1],
    "dfdlogg"   => J[:, 2],
    "dfdMH"     => J[:, 3],
    "dfdvmic"   => J[:, 4],
    "dfdvsini"  => J[:, 5],
    "dfdzeta"   => J[:, 6],
    "params"    => p0,
    "stepsizes" => h,
))
println("Done.")
