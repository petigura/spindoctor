# Benchmark: model evaluation vs Jacobian (autodiff and finite-diff)

using Korg, ForwardDiff
include("../broadening.jl")

const WAVMIN = 5160.0
const WAVMAX = 5210.0
const R_INST = 100_000

const TEFF0  = 5777.0
const LOGG0  = 4.44
const FEH0   = 0.0
const VMIC0  = 1.0
const VSINI0 = 2.0
const ZETA0  = 4.0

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

function jacobian_findiff(p; h=[1.0, 0.01, 0.01, 0.01, 0.01, 0.01])
    N = length(flux_pipeline(p))
    J = zeros(N, length(p))
    for i in eachindex(p)
        pp = copy(p); pp[i] += h[i]
        pm = copy(p); pm[i] -= h[i]
        J[:, i] = (flux_pipeline(pp) .- flux_pipeline(pm)) ./ (2h[i])
    end
    return J
end

p0 = [TEFF0, LOGG0, FEH0, VMIC0, VSINI0, ZETA0]
NTRIALS = 5

# --- Warmup ---
println("Warming up (first call triggers compilation)...")
_ = flux_pipeline(p0)
_ = ForwardDiff.jacobian(flux_pipeline, p0)
_ = jacobian_findiff(p0)
println("Warmup done.\n")

# --- Benchmark: single model evaluation ---
println("=== Single model evaluation ===")
times_model = Float64[]
for i in 1:NTRIALS
    t = time()
    flux_pipeline(p0)
    push!(times_model, time() - t)
end
for (i, t) in enumerate(times_model)
    println("  Trial $i: $(round(t * 1e3; digits=1)) ms")
end
med_model = sort(times_model)[NTRIALS ÷ 2 + 1]
println("  Median: $(round(med_model * 1e3; digits=1)) ms")

# --- Benchmark: autodiff Jacobian ---
println("\n=== Autodiff Jacobian (ForwardDiff, 6 params) ===")
times_ad = Float64[]
for i in 1:NTRIALS
    t = time()
    ForwardDiff.jacobian(flux_pipeline, p0)
    push!(times_ad, time() - t)
end
for (i, t) in enumerate(times_ad)
    println("  Trial $i: $(round(t * 1e3; digits=1)) ms")
end
med_ad = sort(times_ad)[NTRIALS ÷ 2 + 1]
println("  Median: $(round(med_ad * 1e3; digits=1)) ms")

# --- Benchmark: finite-diff Jacobian ---
println("\n=== Finite-diff Jacobian (centered, 6 params → 12 evals) ===")
times_fd = Float64[]
for i in 1:NTRIALS
    t = time()
    jacobian_findiff(p0)
    push!(times_fd, time() - t)
end
for (i, t) in enumerate(times_fd)
    println("  Trial $i: $(round(t * 1e3; digits=1)) ms")
end
med_fd = sort(times_fd)[NTRIALS ÷ 2 + 1]
println("  Median: $(round(med_fd * 1e3; digits=1)) ms")

# --- Summary ---
println("\n=== Summary ===")
println("  Single eval:     $(round(med_model * 1e3; digits=1)) ms")
println("  Autodiff Jac:    $(round(med_ad * 1e3; digits=1)) ms  ($(round(med_ad / med_model; digits=1))× model eval)")
println("  Finite-diff Jac: $(round(med_fd * 1e3; digits=1)) ms  ($(round(med_fd / med_model; digits=1))× model eval, 12 evals)")
