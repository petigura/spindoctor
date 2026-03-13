"""
Spectral synthesis pipeline for Doyle et al. (2014) replication.

Uses a custom 20-line linelist (Doyle Table 1) with Korg.Line + air_to_vacuum.
Provides functions for multi-chunk synthesis, broadening, and Jacobian computation.

Intended to be `include`d from Python via juliacall or from other Julia scripts.
"""

using Korg, ForwardDiff
include("../../broadening.jl")

# ---------------------------------------------------------------------------
# Custom Doyle linelist (Table 1, air wavelengths → vacuum)
# ---------------------------------------------------------------------------
const DOYLE_LINES_AIR = [
    # (wavelength_air [Å], species, chi [eV], log_gf)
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
# Synthesis functions
# ---------------------------------------------------------------------------

"""
    synthesize_chunk(teff, logg, feh, vmic, R_inst, wavmin, wavmax)

Korg synthesis + LSF for a single wavelength chunk using the custom Doyle linelist.
Returns (wav::Vector{Float64}, flux_lsf::Vector{Float64}).
No rotational/macroturbulent broadening applied.
"""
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

"""
    precompute_all_chunks(teff, logg, feh, vmic, R_inst)

Synthesize all 20 Doyle line windows (no broadening).
Returns (wav_chunks, flux_lsf_chunks) as vectors of vectors.
"""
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

"""
    apply_broadening_single(wav, flux_lsf, vsini_kms, vmac_kms)

Apply convolve_hirano to a single chunk. vsini and vmac in km/s.
"""
function apply_broadening_single(wav, flux_lsf, vsini_kms, vmac_kms)
    return convolve_hirano(wav, flux_lsf, vsini_kms * 1e3, vmac_kms * 1e3)
end

"""
    apply_broadening_all(wav_chunks, flux_lsf_chunks, vsini_kms, vmac_kms)

Apply broadening to all chunks. Returns vector of broadened flux vectors.
"""
function apply_broadening_all(wav_chunks, flux_lsf_chunks, vsini_kms, vmac_kms)
    return [apply_broadening_single(wav_chunks[i], flux_lsf_chunks[i], vsini_kms, vmac_kms)
            for i in eachindex(wav_chunks)]
end

"""
    broadening_jacobian_vmac(wav, flux_lsf, vsini_kms, vmac_kms)

Jacobian of broadened flux w.r.t. vmac only (single chunk).
Returns (flux_broad, dflux_dvmac) both as Vector{Float64}.
"""
function broadening_jacobian_vmac(wav, flux_lsf, vsini_kms, vmac_kms)
    f(z) = convolve_hirano(wav, flux_lsf, vsini_kms * 1e3, z * 1e3)
    flux_broad = f(vmac_kms)
    J = ForwardDiff.derivative(f, vmac_kms)
    return (collect(Float64.(flux_broad)), collect(Float64.(J)))
end

"""
    broadening_jacobian_vsini_vmac(wav, flux_lsf, vsini_kms, vmac_kms)

Jacobian of broadened flux w.r.t. [vsini, vmac] (single chunk).
Returns (flux_broad, J) where J is n_pix × 2.
"""
function broadening_jacobian_vsini_vmac(wav, flux_lsf, vsini_kms, vmac_kms)
    function f(p)
        convolve_hirano(wav, flux_lsf, p[1] * 1e3, p[2] * 1e3)
    end
    p0 = [vsini_kms, vmac_kms]
    flux_broad = f(p0)
    J = ForwardDiff.jacobian(f, p0)
    return (collect(Float64.(flux_broad)), collect(Float64.(J)))
end
