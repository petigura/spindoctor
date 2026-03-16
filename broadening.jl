"""
Broadening kernels extracted from FormationTemps.jl (palumbom/FormationTemps.jl).

Provides the Hirano et al. (2011) combined rotation+macroturbulence kernel.
Supports ForwardDiff Dual numbers for autodiff through the full pipeline
(Teff, logg, [Fe/H], vmic via Korg flux AND vsini, ζ_RT via the kernel).

Strategy: the kernel FT is computed analytically (besselj0, exp — all
ForwardDiff-compatible).  The FFT convolution step decomposes values and
partials so that all FFTs run on Float64 via FFTW, then reassembles Duals
using the product rule.
"""

using FFTW
using SpecialFunctions: besselj0
using ForwardDiff

const c_ms = 2.99792458e8  # m/s

# ---------------------------------------------------------------------------
# Hirano et al. (2011) kernel Fourier transform (Eq. B12)
# ---------------------------------------------------------------------------
"""
    hirano_rotmacro_ft_kernel(σs, vsini, ζ_rt; u1=0.43, u2=0.31, intres=500)

Compute the FT of the Hirano et al. (2011) rotation+macroturbulence kernel
analytically.  vsini and ζ_rt in m/s.

All arithmetic uses generic types so this naturally supports ForwardDiff Dual
numbers when vsini or ζ_rt carry derivative information.
"""
function hirano_rotmacro_ft_kernel(σs, vsini, ζ_rt;
                                   u1=0.43, u2=0.31, intres::Int=500)
    T = promote_type(eltype(σs), typeof(vsini), typeof(ζ_rt),
                     typeof(u1), typeof(u2))

    t = reshape(collect(range(zero(T), one(T), length=intres)), :, 1)
    dt = t[2] - t[1]

    # Clamp away from zero to avoid sqrt'(0)=Inf producing NaN with ForwardDiff
    μ = sqrt.(max.(one(T) * 1e-30, one(T) .- t.^2))
    t1 = (one(T) .- T(u1) .* (one(T) .- μ) .- T(u2) .* (one(T) .- μ).^2) ./
         (one(T) .- T(u1)/3 - T(u2)/6)

    a = (T(π)^2) * (ζ_rt^2) .* (T.(σs).^2)

    expterm = exp.(-a .* (one(T) .- t.^2)') .+ exp.(-a .* (t.^2)')
    j0 = besselj0.(2T(π) .* T.(σs) .* vsini .* t')
    m = t1' .* expterm .* j0 .* t'

    s = sum(m; dims=2) .- T(0.5) .* (m[:, 1] .+ m[:, end])
    return vec(s) .* dt
end

# ---------------------------------------------------------------------------
# FFT convolution with Dual-number decomposition
#
# When ys and/or K_dft carry ForwardDiff Duals, we extract Float64 values
# and partials, perform all FFTs on Float64, then reassemble Duals using
# the product rule:
#
#   d/dp [conv(ys, k_norm)] = conv(dys/dp, k_norm) + conv(ys, dk_norm/dp)
#
# ---------------------------------------------------------------------------

function _convolve_with_kernel_ft(ys::AbstractVector, K_dft::AbstractVector)
    ys_is_dual = eltype(ys) <: ForwardDiff.Dual
    K_is_dual  = eltype(K_dft) <: ForwardDiff.Dual

    # --- Pure Float64 fast path ---
    if !ys_is_dual && !K_is_dual
        k_circ = real(ifft(Float64.(K_dft)))
        k_circ ./= sum(k_circ)
        return real(ifft(fft(Float64.(ys)) .* fft(k_circ)))
    end

    # --- At least one input has Dual numbers ---
    DT = ys_is_dual ? eltype(ys) : eltype(K_dft)
    TT = ForwardDiff.tagtype(DT)
    V  = ForwardDiff.valtype(DT)
    P  = ForwardDiff.npartials(DT)

    val_ys = ys_is_dual ? ForwardDiff.value.(ys) : Float64.(ys)
    val_K  = K_is_dual  ? ForwardDiff.value.(K_dft) : Float64.(K_dft)

    # Normalized kernel (value part)
    k_val    = real(ifft(val_K))
    norm_val = sum(k_val)
    k_val  ./= norm_val

    F_ys_val = fft(val_ys)
    F_k_val  = fft(k_val)
    out_val  = real(ifft(F_ys_val .* F_k_val))

    N = length(ys)
    out_parts = Matrix{V}(undef, N, P)

    for i in 1:P
        # Partials of ys w.r.t. parameter i
        dys_i = if ys_is_dual
            V[ForwardDiff.partials(y)[i] for y in ys]
        else
            zeros(V, N)
        end

        # Partials of K_dft w.r.t. parameter i
        dK_i = if K_is_dual
            V[ForwardDiff.partials(k)[i] for k in K_dft]
        else
            zeros(V, N)
        end

        # Normalized kernel derivative: d(k/S)/dp = (dk/dp)/S - (k/S)*(dS/dp)/S
        dk_i      = real(ifft(dK_i))
        dk_norm_i = (dk_i .- k_val .* sum(dk_i)) ./ norm_val

        # Product rule
        F_dys_i = fft(dys_i)
        F_dk_i  = fft(dk_norm_i)
        out_parts[:, i] = real(ifft(F_dys_i .* F_k_val .+ F_ys_val .* F_dk_i))
    end

    return [ForwardDiff.Dual{TT}(out_val[j],
             ForwardDiff.Partials(ntuple(i -> out_parts[j, i], P)))
            for j in 1:N]
end

# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
"""
    convolve_hirano(xs, ys, vsini, ζ_rt; u1=0.43, u2=0.31)

Convolve spectrum `ys` on wavelength grid `xs` (Å) with the Hirano et al. (2011)
combined rotation+macroturbulence kernel.  vsini and ζ_rt in m/s.

Supports ForwardDiff Dual numbers in ys, vsini, and ζ_rt simultaneously,
enabling autodiff through the full Korg+broadening pipeline.
"""
function convolve_hirano(xs, ys, vsini, ζ_rt; u1=0.43, u2=0.31)
    if iszero(vsini) && iszero(ζ_rt)
        return copy(ys)
    end

    N  = length(xs)
    i0 = N ÷ 2 + 1
    # Use primal values for wavelength grid (FFT requires Float64; xs may be Dual when wl_shift is differentiated)
    λ0 = ForwardDiff.value(xs[i0])
    xs_val = ForwardDiff.value.(xs)
    vs = c_ms .* (xs_val .- λ0) ./ λ0
    Δv = (vs[end] - vs[1]) / (N - 1)

    σ = FFTW.fftfreq(N) ./ Δv

    Kσ    = hirano_rotmacro_ft_kernel(σ, vsini, ζ_rt; u1=u1, u2=u2)
    K_dft = Kσ ./ Δv

    return _convolve_with_kernel_ft(ys, K_dft)
end
