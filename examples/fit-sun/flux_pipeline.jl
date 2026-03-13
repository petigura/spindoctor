"""
Spectral synthesis pipeline for use with ForwardDiff autodiff.

Defines `flux_pipeline(p, R_inst)` and `flux_and_jacobian(p, R_inst)` for
parameter vector p = [Teff, logg, M_H, vmic, vsini_kms, zeta_kms].

Intended to be `include`d from Python via juliacall or from other Julia scripts.
"""

using Korg, ForwardDiff
include("../../broadening.jl")

const WAVMIN = 5160.0
const WAVMAX = 5210.0

const linelist = Korg.get_VALD_solar_linelist()

"""
Full synthesis pipeline as a function of p = [Teff, logg, M_H, vmic, vsini_kms, zeta_kms].
R_inst is the instrumental resolving power.
"""
function flux_pipeline(p, R_inst)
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
    flux_lsf = Korg.apply_LSF(flux_rect, wls, R_inst)

    flux_broad = convolve_hirano(wls, flux_lsf,
                                 vsini_kms * 1e3, zeta_kms * 1e3)
    return flux_broad
end

"""
    flux_and_jacobian(p, R_inst) -> (flux, J)

Compute the broadened model spectrum and its Jacobian with respect to all
6 parameters via ForwardDiff.  R_inst is NOT differentiated (held fixed).
Returns plain Array{Float64} suitable for conversion to numpy arrays.
"""
function flux_and_jacobian(p, R_inst)
    pipeline = p -> flux_pipeline(p, R_inst)
    f = pipeline(p)
    J = ForwardDiff.jacobian(pipeline, p)
    return (collect(Float64.(f)), collect(J))
end
