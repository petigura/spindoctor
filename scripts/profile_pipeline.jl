# Profile each step of the flux pipeline

using Korg, ForwardDiff
include("../broadening.jl")

const WAVMIN = 5160.0
const WAVMAX = 5210.0
const R_INST = 100_000
const linelist = Korg.get_VALD_solar_linelist()

p0 = [5777.0, 4.44, 0.0, 1.0, 2.0, 4.0]
Teff, logg, M_H, vmic, vsini_kms, zeta_kms = p0

# Warmup
A_X = Korg.format_A_X(M_H)
atm = Korg.interpolate_marcs(Teff, logg, A_X; clamp_abundances=true, perturb_at_grid_values=true)
sol = Korg.synthesize(atm, linelist, A_X, (WAVMIN, WAVMAX); vmic=vmic, electron_number_density_warn_threshold=Inf)
flux_rect = sol.flux ./ sol.cntm
wls = collect(sol.wavelengths)
flux_lsf = Korg.apply_LSF(flux_rect, wls, R_INST)
convolve_hirano(wls, flux_lsf, vsini_kms * 1e3, zeta_kms * 1e3)

NTRIALS = 5

println("=== Float64 (model eval) ===")
for trial in 1:NTRIALS
    t1 = time(); A_X = Korg.format_A_X(M_H); dt1 = time() - t1
    t2 = time(); atm = Korg.interpolate_marcs(Teff, logg, A_X; clamp_abundances=true, perturb_at_grid_values=true); dt2 = time() - t2
    t3 = time(); sol = Korg.synthesize(atm, linelist, A_X, (WAVMIN, WAVMAX); vmic=vmic, electron_number_density_warn_threshold=Inf); dt3 = time() - t3
    t4 = time(); flux_rect = sol.flux ./ sol.cntm; dt4 = time() - t4
    t5 = time(); flux_lsf = Korg.apply_LSF(flux_rect, wls, R_INST); dt5 = time() - t5
    t6 = time(); flux_broad = convolve_hirano(wls, Float64.(flux_lsf), vsini_kms * 1e3, zeta_kms * 1e3); dt6 = time() - t6
    total = dt1 + dt2 + dt3 + dt4 + dt5 + dt6
    if trial == NTRIALS
        println("  format_A_X:          $(round(dt1*1e3; digits=1)) ms")
        println("  interpolate_marcs:   $(round(dt2*1e3; digits=1)) ms")
        println("  synthesize:          $(round(dt3*1e3; digits=1)) ms")
        println("  flux/cntm:           $(round(dt4*1e3; digits=1)) ms")
        println("  apply_LSF:           $(round(dt5*1e3; digits=1)) ms")
        println("  convolve_hirano:     $(round(dt6*1e3; digits=1)) ms")
        println("  TOTAL:               $(round(total*1e3; digits=1)) ms")
    end
end

println("\n=== ForwardDiff Dual (Jacobian-like, single pass) ===")
cfg = ForwardDiff.JacobianConfig(nothing, p0)
dp0 = cfg.duals

function flux_pipeline_profiled(p)
    t1 = time(); A_X = Korg.format_A_X(p[3]); dt1 = time() - t1
    t2 = time(); atm = Korg.interpolate_marcs(p[1], p[2], A_X; clamp_abundances=true, perturb_at_grid_values=true); dt2 = time() - t2
    t3 = time(); sol = Korg.synthesize(atm, linelist, A_X, (WAVMIN, WAVMAX); vmic=p[4], electron_number_density_warn_threshold=Inf); dt3 = time() - t3
    t4 = time(); flux_rect = sol.flux ./ sol.cntm; dt4 = time() - t4
    wls = collect(sol.wavelengths)
    t5 = time(); flux_lsf = Korg.apply_LSF(flux_rect, wls, R_INST); dt5 = time() - t5
    t6 = time(); flux_broad = convolve_hirano(wls, flux_lsf, p[5] * 1e3, p[6] * 1e3); dt6 = time() - t6
    total = dt1 + dt2 + dt3 + dt4 + dt5 + dt6
    println("  format_A_X:          $(round(dt1*1e3; digits=1)) ms")
    println("  interpolate_marcs:   $(round(dt2*1e3; digits=1)) ms")
    println("  synthesize:          $(round(dt3*1e3; digits=1)) ms")
    println("  flux/cntm:           $(round(dt4*1e3; digits=1)) ms")
    println("  apply_LSF:           $(round(dt5*1e3; digits=1)) ms")
    println("  convolve_hirano:     $(round(dt6*1e3; digits=1)) ms")
    println("  TOTAL:               $(round(total*1e3; digits=1)) ms")
    return flux_broad
end

# Warmup the profiled version with autodiff
ForwardDiff.jacobian(flux_pipeline_profiled, p0)
println("--- Final timed run ---")
ForwardDiff.jacobian(flux_pipeline_profiled, p0)
