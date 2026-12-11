# =============================================================================
# Nearest-neighbour spin correlator S10 = ⟨S₀ᶻ S_(1,0)ᶻ⟩ of the DMFT lattice.
#
# DMFT takes the vertex irreducible in the t channel to be local. At fixed
# bosonic Ω, as matrices in the fermionic frequencies (ν, ν′):
#   χ_loc = X - X F X,        χ_q⁻¹ = χ_loc⁻¹ + X_q⁻¹ - X⁻¹,
# with F(Ω, ν, ν′) the full local magnetic vertex, X = T iG(ν) iG(ν + Ω) the
# local bubble (diagonal) and X_q = (T/N) ∑_k iG(k, ν) iG(k + q, ν + Ω) the
# lattice bubble, where
#   G(k, ν) = 1 / (iν + μ - ε_k - Σ(ν)),   ε_k = -2 t1 (cos k_x + cos k_y).
# Then
#   S10 = (1/2) T ∑_Ω (1/N) ∑_q cos(q_x) ∑_{νν′} χ_q(ν, ν′, Ω),
# with N = L² momenta. The factor 1/2 is there because TRIQS defines χ per spin.
#
# Numerics: the error of the ν box falls off as 1/nν, so the result is
# extrapolated from boxes of nν and 2nν frequencies. Beyond the Ω box the
# summand is taken as c/Ω².
#
# Output: output/equal_time/equal_time_dmft.h5 with T, U, t1, βJ (J = 4 t1²/U)
# and SzSz_10 for each file.
#
# Usage: julia --project=script script/postprocess/compute_equal_time_correlators.jl [files...]
#        With no arguments, the temperature scan data/dmft_U5.0_T<T>.h5 is used.
# =============================================================================

using fdDGAsolver
using MatsubaraFunctions
using LinearAlgebra
using HDF5
using Printf

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

L  = 32   # L × L momentum grid
nν = 32   # positive fermionic frequencies of the (ν, ν′) box
nΩ = 24   # positive bosonic frequencies

# number of distinct grid points that the square-lattice symmetries map (i, j) to
n_images(i, j) = length(unique(mod.(p, L) for p in
    ((i, j), (j, i), (-i, j), (j, -i), (i, -j), (-j, i), (-i, -j), (-j, -i))))

"S10 on a (ν, ν′) box of 2nν frequencies."
function S10_box(data, nν)
    (; G, Σ, Γ, params) = data
    (; T, μ, t1) = params
    N = L^2

    # ν runs over the box 1:2nν, and ν + Ω extends up to 2nν + nΩ
    νs  = [MatsubaraFrequency(T, n, Fermion) for n in -nν:nν+nΩ-1]
    box = 1:2nν

    # iG(k, ν), rows k and columns ν. The stored Σ is i(Σ - U/2); μ excludes U/2.
    ks = 2π / L .* (0:L-1)
    εk = vec([-2t1 * (cos(kx) + cos(ky)) for kx in ks, ky in ks])
    Gk = [im / (im * value(ν) + μ - ε + im * Σ(ν)) for ε in εk, ν in νs]

    # local bubble X and χ_loc⁻¹ for each Ω ≥ 0
    X = [[T * G(νs[a]) * G(νs[a + m]) for a in box] for m in 0:nΩ]
    χloc_inv = map(0:nΩ) do m
        Ω = MatsubaraFrequency(T, m, Boson)
        F = [Γ(Ω, νs[a], νs[b], tCh, xSp) for a in box, b in box]
        inv(Diagonal(X[m+1]) - Diagonal(X[m+1]) * F * Diagonal(X[m+1]))
    end

    # f(Ω) = (1/N) ∑_q cos(q_x) χ_M(q, Ω). The sum runs over the wedge
    # 0 ≤ q_y ≤ q_x ≤ π, with cos(q_x) averaged over the images of q.
    f = zeros(nΩ + 1)
    for i in 0:L÷2, j in 0:i
        weight = n_images(i, j) * (cos(2π * i / L) + cos(2π * j / L)) / 2 / N
        Gkq    = reshape(circshift(reshape(Gk, L, L, :), (-i, -j, 0)), N, :)
        Xq     = T / N * transpose(Gk) * Gkq   # Xq[a, b] for ν = νs[a], ν + Ω = νs[b]
        for m in 0:nΩ
            Xqm = [Xq[a, a + m] for a in box]
            χq  = inv(χloc_inv[m+1] + Diagonal(1 ./ Xqm - 1 ./ X[m+1]))
            f[m+1] += weight * real(sum(χq))
        end
    end

    # T ∑_Ω, with f(-Ω) = f(Ω) and the tail c/Ω² beyond the box
    # (T ∑_{Ω>0} 1/Ω² = 1/(24T))
    Ω    = 2π * T .* (1:nΩ)
    c    = f[end] * Ω[end]^2
    tail = 2c * (1 / (24T) - T * sum(1 ./ Ω .^ 2))
    return (T * (f[1] + 2 * sum(f[2:end])) + tail) / 2
end

# extrapolation in 1/nν
S10(data) = 2 * S10_box(data, 2nν) - S10_box(data, nν)

files = isempty(ARGS) ? [r.file for r in scan_dmft() if r.U_str == "5.0"] : ARGS

rows = map(files) do file
    data = load_triqs_data(joinpath(data_dir(), file))
    (; T, U, t1) = data.params
    r = (; T, U, t1, βJ = 4t1^2 / (U * T), SzSz_10 = S10(data))
    @printf("%-28s βJ = %.4f   S10 = %.4e   -βJ/16 = %.4e\n", file, r.βJ, r.SzSz_10, -r.βJ / 16)
    r
end

out = joinpath(output_dir(), "equal_time", "equal_time_dmft.h5")
mkpath(dirname(out))
h5open(out, "w") do f
    for key in keys(rows[1])
        f[string(key)] = [getproperty(r, key) for r in rows]
    end
end
println("Saved to\n  $out")
