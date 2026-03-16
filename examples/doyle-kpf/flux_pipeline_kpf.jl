"""
Spectral synthesis pipeline for fitting real KPF data.

Uses the Doyle Table 1 linelist (20 lines) with log gf from Doyle et al.
Intended to be `include`d from Python via juliacall.
"""

using Korg, ForwardDiff
include("../../broadening.jl")

# ---------------------------------------------------------------------------
# Doyle linelist (Table 1: wavelength_air, species, chi, log_gf)
# ---------------------------------------------------------------------------
const DOYLE_LINES_AIR = [
    (5238.964, "Cr I",  2.709, -1.305),
    (5295.780, "Ti I",  1.067, -1.633),
    (5402.774, "Y II",  1.839, -0.510),
    (5418.751, "Ti II", 1.582, -2.110),
    (5425.257, "Fe II", 3.199, -3.220),
    (5538.517, "Fe I",  4.218, -3.244),
    (5576.090, "Fe I",  3.430, -1.000),
    (5651.470, "Fe I",  4.473, -2.000),
    (5867.563, "Ca I",  2.933, -1.570),
    (6111.066, "Ni I",  4.088, -0.870),
    (6151.617, "Fe I",  2.176, -3.299),
    (6200.319, "Fe I",  2.609, -2.437),
    (6204.600, "Ni I",  4.088, -1.100),
    (6223.980, "Ni I",  4.105, -0.910),
    (6252.554, "Fe I",  2.404, -1.687),
    (6258.104, "Ti I",  1.443, -0.355),
    (6378.247, "Ni I",  4.154, -0.830),
    (6772.313, "Ni I",  3.658, -0.980),
    (6810.257, "Fe I",  4.607, -0.986),
    (6857.249, "Fe I",  4.076, -2.150),
]

function build_doyle_linelist()
    lines = [Korg.Line(Korg.air_to_vacuum(wl_air), Float64(loggf), Korg.Species(sp), Float64(chi))
             for (wl_air, sp, chi, loggf) in DOYLE_LINES_AIR]
    sort!(lines, by=l -> l.wl)
    return lines
end

const doyle_linelist = build_doyle_linelist()
println("  Doyle linelist: $(length(doyle_linelist)) lines (Table 1 log gf)")

const LINE_WINDOW_HALF_WIDTH = 3.0  # Å

function get_chunk_bounds()
    chunks = Tuple{Float64, Float64}[]
    for (wl_air, _, _, _) in DOYLE_LINES_AIR
        wl_vac = Korg.air_to_vacuum(wl_air)
        push!(chunks, (wl_vac - LINE_WINDOW_HALF_WIDTH, wl_vac + LINE_WINDOW_HALF_WIDTH))
    end
    return chunks
end

const CHUNK_BOUNDS = get_chunk_bounds()

# ---------------------------------------------------------------------------
# Synthesis functions (using Doyle linelist)
# ---------------------------------------------------------------------------

function synthesize_chunk(teff, logg, feh, vmic, R_inst, wavmin, wavmax)
    A_X = Korg.format_A_X(feh)
    atm = Korg.interpolate_marcs(teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, doyle_linelist, A_X, (wavmin, wavmax);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)
    flux_rect = sol.flux ./ sol.cntm
    wls = collect(sol.wavelengths)
    flux_lsf = Korg.apply_LSF(flux_rect, wls, R_inst)
    return (wls, flux_lsf)
end

function precompute_all_chunks(teff, logg, feh, vmic, R_inst)
    wav_chunks = Vector{Float64}[]
    flux_chunks = Vector{Float64}[]
    for (wavmin, wavmax) in CHUNK_BOUNDS
        wls, flux_lsf = synthesize_chunk(teff, logg, feh, vmic, R_inst, wavmin, wavmax)
        push!(wav_chunks, collect(Float64.(wls)))
        push!(flux_chunks, collect(Float64.(flux_lsf)))
    end
    return (wav_chunks, flux_chunks)
end

function apply_broadening_single(wav, flux_lsf, vsini_kms, vmac_kms)
    return convolve_hirano(wav, flux_lsf, vsini_kms * 1e3, vmac_kms * 1e3)
end

function apply_broadening_all(wav_chunks, flux_lsf_chunks, vsini_kms, vmac_kms)
    return [apply_broadening_single(wav_chunks[i], flux_lsf_chunks[i], vsini_kms, vmac_kms)
            for i in eachindex(wav_chunks)]
end

function broadening_jacobian_vsini_vmac(wav, flux_lsf, vsini_kms, vmac_kms)
    function f(p)
        convolve_hirano(wav, flux_lsf, p[1] * 1e3, p[2] * 1e3)
    end
    p0 = [vsini_kms, vmac_kms]
    flux_broad = f(p0)
    J = ForwardDiff.jacobian(f, p0)
    return (collect(Float64.(flux_broad)), collect(Float64.(J)))
end

# ---------------------------------------------------------------------------
# Full autodiff pipeline (Teff, logg, feh, vmic, vsini, vmac)
# ---------------------------------------------------------------------------

"""
    flux_pipeline_chunk(p, R_inst, chunk_idx)

Full synthesis pipeline for one Doyle chunk as a function of
p = [Teff, logg, feh, vmic, vsini_kms, vmac_kms].
chunk_idx is 1-based (1..20).
"""
function flux_pipeline_chunk(p, R_inst, chunk_idx)
    Teff, logg, feh, vmic, vsini_kms, vmac_kms = p
    wavmin, wavmax = CHUNK_BOUNDS[chunk_idx]

    A_X = Korg.format_A_X(feh)
    atm = Korg.interpolate_marcs(Teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, doyle_linelist, A_X, (wavmin, wavmax);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)
    flux_rect = sol.flux ./ sol.cntm
    wls = collect(sol.wavelengths)
    flux_lsf = Korg.apply_LSF(flux_rect, wls, R_inst)
    flux_broad = convolve_hirano(wls, flux_lsf,
                                 vsini_kms * 1e3, vmac_kms * 1e3)
    return flux_broad
end

"""
    flux_and_jacobian_chunk(chunk_idx, p, R_inst) -> (wav, flux, J)

Compute broadened flux and full Jacobian w.r.t. p = [Teff, logg, feh, vmic, vsini_kms, vmac_kms]
via ForwardDiff. Returns (wavelengths, flux, Jacobian).
chunk_idx is 1-based.
"""
function flux_and_jacobian_chunk(chunk_idx, p, R_inst)
    p = collect(Float64, p)  # ensure Vector{Float64} for ForwardDiff
    wavmin, wavmax = CHUNK_BOUNDS[chunk_idx]
    Teff, logg, feh, vmic, vsini_kms, vmac_kms = p
    A_X = Korg.format_A_X(feh)
    atm = Korg.interpolate_marcs(Teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, doyle_linelist, A_X, (wavmin, wavmax);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)
    wls = collect(Float64.(sol.wavelengths))

    function pipeline_flux_only(p_in)
        T, g, f, v, vs, vm = p_in
        A_X = Korg.format_A_X(f)
        atm = Korg.interpolate_marcs(T, g, A_X;
                                     clamp_abundances=true,
                                     perturb_at_grid_values=true)
        sol = Korg.synthesize(atm, doyle_linelist, A_X, (wavmin, wavmax);
                              vmic=v,
                              electron_number_density_warn_threshold=Inf)
        flux_rect = sol.flux ./ sol.cntm
        wl = collect(sol.wavelengths)
        flux_lsf = Korg.apply_LSF(flux_rect, wl, R_inst)
        flux_broad = convolve_hirano(wl, flux_lsf, vs * 1e3, vm * 1e3)
        return flux_broad
    end

    f = pipeline_flux_only(p)
    # Use wls from same synthesis as f (both from p) to guarantee matching lengths
    wls_out = collect(Float64.(sol.wavelengths))
    # Compute flux_out BEFORE ForwardDiff (avoids any potential mutation)
    flux_out = copy(f)
    J = ForwardDiff.jacobian(pipeline_flux_only, p)
    J_out = collect(Float64.(J))
    return (wls_out, flux_out, J_out)
end
