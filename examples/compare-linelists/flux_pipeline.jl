"""
Parameterized spectral synthesis pipeline for comparing linelist strategies.

Loads both the VALD solar linelist and the Doyle Table 1 linelist at startup.
All synthesis/Jacobian functions accept `linelist_name` ("vald" or "doyle") and
`half_width` (Å) as arguments so the caller can switch strategies at runtime.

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
println("  Doyle linelist: $(length(doyle_linelist)) lines")

println("  Loading VALD solar linelist ...")
const vald_linelist = Korg.get_VALD_solar_linelist()
println("  VALD linelist: $(length(vald_linelist)) lines")

# Vacuum line centers for each Doyle line (1-indexed, matching DOYLE_LINES_AIR order)
const CHUNK_CENTERS_VAC = [Korg.air_to_vacuum(wl_air) for (wl_air, _, _, _) in DOYLE_LINES_AIR]

function get_linelist(name::String)
    name == "vald" ? vald_linelist : doyle_linelist
end

# ---------------------------------------------------------------------------
# Synthesis + Jacobian (parameterized by linelist and window width)
# ---------------------------------------------------------------------------

"""
    flux_and_jacobian_chunk(chunk_idx, p, R_inst, linelist_name, half_width)

Compute broadened flux and full Jacobian w.r.t.
p = [Teff, logg, feh, vmic, vsini_kms, vmac_kms] via ForwardDiff.

- `chunk_idx`: 1-based index into DOYLE_LINES_AIR
- `linelist_name`: "vald" or "doyle"
- `half_width`: window half-width in Å

Returns (wavelengths, flux, Jacobian).
"""
function flux_and_jacobian_chunk(chunk_idx, p, R_inst, linelist_name, half_width)
    p = collect(Float64, p)
    ll = get_linelist(linelist_name)
    wl_center = CHUNK_CENTERS_VAC[chunk_idx]
    wavmin = wl_center - half_width
    wavmax = wl_center + half_width

    Teff, logg, feh, vmic, vsini_kms, vmac_kms = p
    A_X = Korg.format_A_X(feh)
    atm = Korg.interpolate_marcs(Teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, ll, A_X, (wavmin, wavmax);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)

    function pipeline_flux_only(p_in)
        T, g, f, v, vs, vm = p_in
        A_X = Korg.format_A_X(f)
        atm = Korg.interpolate_marcs(T, g, A_X;
                                     clamp_abundances=true,
                                     perturb_at_grid_values=true)
        sol = Korg.synthesize(atm, ll, A_X, (wavmin, wavmax);
                              vmic=v,
                              electron_number_density_warn_threshold=Inf)
        flux_rect = sol.flux ./ sol.cntm
        wl = collect(sol.wavelengths)
        flux_lsf = Korg.apply_LSF(flux_rect, wl, R_inst)
        flux_broad = convolve_hirano(wl, flux_lsf, vs * 1e3, vm * 1e3)
        return flux_broad
    end

    f = pipeline_flux_only(p)
    wls_out = collect(Float64.(sol.wavelengths))
    flux_out = copy(f)
    J = ForwardDiff.jacobian(pipeline_flux_only, p)
    J_out = collect(Float64.(J))
    return (wls_out, flux_out, J_out)
end

# flux_and_jacobian_chunk_with_shift removed: wavelength shifts are applied in Python
# by interpolating model at (data_wav - dw), avoiding synthesis grid changes under autodiff.

# ---------------------------------------------------------------------------
# Progressive broadening stages (for visualization)
# ---------------------------------------------------------------------------

"""
    flux_stages_chunk(chunk_idx, p, R_inst, linelist_name, half_width)

Compute flux at four progressive broadening stages for a single chunk:
  1. vmic only (zeta=0, vsini=0, R=∞)
  2. + instrumental resolution (R_inst)
  3. + macroturbulence (zeta at best fit)
  4. + rotation (vsini at best fit)

Returns (wavelengths, flux_s1, flux_s2, flux_s3, flux_s4).
"""
function flux_stages_chunk(chunk_idx, p, R_inst, linelist_name, half_width)
    p = collect(Float64, p)
    ll = get_linelist(linelist_name)
    wl_center = CHUNK_CENTERS_VAC[chunk_idx]
    wavmin = wl_center - half_width
    wavmax = wl_center + half_width

    Teff, logg, feh, vmic, vsini_kms, vmac_kms = p
    A_X = Korg.format_A_X(feh)
    atm = Korg.interpolate_marcs(Teff, logg, A_X;
                                 clamp_abundances=true,
                                 perturb_at_grid_values=true)
    sol = Korg.synthesize(atm, ll, A_X, (wavmin, wavmax);
                          vmic=vmic,
                          electron_number_density_warn_threshold=Inf)

    flux_rect = sol.flux ./ sol.cntm
    wl = collect(Float64.(sol.wavelengths))

    # Stage 1: vmic only (no LSF, no vsini/zeta)
    flux_s1 = copy(flux_rect)

    # Stage 2: + instrumental resolution
    flux_lsf = Korg.apply_LSF(flux_rect, wl, R_inst)
    flux_s2 = copy(flux_lsf)

    # Stage 3: + macroturbulence (vsini=0)
    flux_s3 = convolve_hirano(wl, flux_lsf, 0.0, vmac_kms * 1e3)

    # Stage 4: + rotation (full model)
    flux_s4 = convolve_hirano(wl, flux_lsf, vsini_kms * 1e3, vmac_kms * 1e3)

    return (wl, flux_s1, flux_s2, flux_s3, flux_s4)
end
