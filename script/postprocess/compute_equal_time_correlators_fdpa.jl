# =============================================================================
# Equal-time correlators of the fdPA (pDΓA) solution for the temperature scan at
# U = 5.0: the double occupancy d = ⟨n↑n↓⟩ and the spin correlator ⟨S₀ᶻ S_rᶻ⟩
# for r = (0,0), (1,0), (1,1), (2,0). The fdPA counterpart of
# compute_equal_time_correlators.jl, which does the same for DMFT. Both write
# their results in the same format.
#
# Notation: T temperature, β = 1/T, U interaction, t1 nearest-neighbour
# hopping, n density per spin, ν and Ω fermionic and bosonic Matsubara
# frequencies, k and q momenta on the dense L × L grid of the caches (N = L²).
#
# Input: the precompute caches output/postprocess/hubbard_fd_<scheme>_U<U>_T<T>_...h5
# from precompute_sigma_chi.jl. They hold Σc(k, ν) = Σ - U/2 (sigma/raw/{re,im})
# and χ_M(q, Ω), χ_D(q, Ω) (chi/raw/{M,D}) on every frequency of the solver box.
# The fdPA solver stores K1 as the difference to the DMFT K1, and the caches
# add the DMFT K1 back. Their χ comes from K1 as χ_M = K1a / (2U²), half the χ of
# the DMFT script, so T ∑_Ω χ_M(Ω) = ⟨(n↑ - n↓)²⟩ / 4 = ⟨Sᶻ Sᶻ⟩.
# μ and t1 come from the DMFT input, which the solver was started from.
#
# Unlike DMFT, fdPA gives χ_M(q, Ω) directly from K1, so no Bethe-Salpeter
# equation is needed:
#   ⟨S₀ᶻ S_rᶻ⟩ = T ∑_Ω (1/N) ∑_q cos(q·r) χ_M(q, Ω).
#
# Double occupancy, three ways (they do not have to agree, since fdPA is not
# conserving):
#   d_GM   Galitskii-Migdal   d = n² + (T/U) (1/N) ∑_{k,ν} Σc(k, ν) G(k, ν)
#   d_M    sum rule           2 T ∑_Ω χ_M,loc(Ω) = n - d
#   d_D    sum rule           2 T ∑_Ω χ_D,loc(Ω) = n + d - 2n²
# with χ_loc(Ω) = (1/N) ∑_q χ(q, Ω), and
#   G(k, ν) = 1 / (iν + μ - ε_k - Σc(k, ν)),   ε_k = -2 t1 (cos k_x + cos k_y),
#   n = 1/2 + T (1/N) ∑_{k,ν} Re G(k, ν).
#
# Numerics:
# - Beyond each Matsubara box the summand falls off as c/ν² (c/Ω²); that tail
#   is added with c read off at the box edge.
# - The solver resolves χ_M(q, Ω) on the coarse nq × nq vertex grid only, and
#   precompute_sigma_chi.jl Fourier-interpolates it to the L × L grid. The
#   interpolation keeps the real-space components with |r_x|, |r_y| ≤ nq/2 and
#   gives half weight to those at the edge, which splits the coarse value
#   evenly between r and -r. For nq = 4, r = (2,0) is the largest distance the
#   grid resolves.
#
# Output: output/equal_time/equal_time_fdpa.h5 with the keys of
# equal_time_dmft.h5 (file, T, U, t1, βJ, n, d_GM, d_M, d_D, SzSz_00, SzSz_10,
# SzSz_11, SzSz_20, chiM_pipi) plus residual_norm and converged (1/0) from the
# solver's convergence record. chiM_pipi = χ_M(q = (π, π), Ω = 0) is stored in
# the convention of the DMFT script (2× the cache value), so the two files can
# be compared directly.
#
# Usage: julia --project=script script/postprocess/compute_equal_time_correlators_fdpa.jl [caches...]
#        Without arguments every cache at U = U_scan and the box below is used.
#        Cache names are relative to output/postprocess/.
# =============================================================================

using HDF5
using Printf

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

U_scan           = "5.0"     # U of the temperature scan, as spelled in the file names
nmax             = 10        # box the runs were solved on
nq               = 4
NL_method        = 1
iteration_scheme = :mfRG

"""
    matsubara_sum(f, x, T, S) -> T ∑_x f(x) over all frequencies

`f` is sampled at the frequencies `x` of a box centred on zero. Outside the
box f ≈ c/x², with c fixed at the largest x. `S` is the full sum T ∑ 1/x²
(zero excluded): β/4 for fermions, β/12 for bosons.
"""
function matsubara_sum(f, x, T, S)
    c    = f[end] * x[end]^2
    tail = c * (S - T * sum(1 / xi^2 for xi in x if xi != 0))
    return T * sum(f) + tail
end

"""
    equal_time(cache) -> NamedTuple

Every quantity of the header for one precompute cache (full path).
"""
function equal_time(cache)
    c = h5open(cache, "r") do f
        (; U_str = read(f, "params/U_str"), U = read(f, "params/U"), T = read(f, "params/T"),
           ν = read(f, "sigma/nu"), Σc = complex.(read(f, "sigma/raw/re"), read(f, "sigma/raw/im")),
           Ω = read(f, "chi/omega"), χM = read(f, "chi/raw/M"), χD = read(f, "chi/raw/D"),
           L = read(f, "params/nk"))
    end
    (; U, T, ν, Σc, Ω, χM, χD, L) = c
    N = L^2

    # μ and the hoppings of the DMFT input the solver was started from
    dfile = dmft_file(c.U_str, string(T))
    μ, t1, t2, t3 = (h5read(dfile, "params/$k") for k in ("μ", "t1", "t2", "t3"))
    t2 == t3 == 0 || error("ε_k here has nearest-neighbour hopping only; $dfile has t2 = $t2, t3 = $t3.")

    # momenta of the grid: column (iy - 1) L + ix holds k = 2π (ix - 1, iy - 1) / L
    ks = 2π / L .* (0:L-1)
    kx = vec([kx for kx in ks, ky in ks])
    ky = vec([ky for kx in ks, ky in ks])
    εk = @. -2t1 * (cos(kx) + cos(ky))

    # G(k, ν), rows ν and columns k like Σc
    G = @. 1 / (im * ν + μ - εk' - Σc)

    # density and Galitskii-Migdal
    n    = 1/2 + matsubara_sum(vec(sum(real(G); dims = 2)) / N, ν, T, 1 / (4T))
    d_GM = n^2 + matsubara_sum(vec(sum(real(Σc .* G); dims = 2)) / N, ν, T, 1 / (4T)) / U

    # T ∑_Ω (1/N) ∑_q w(q) χ(q, Ω)
    lattice_sum(χ, w) = matsubara_sum(χ * w / N, Ω, T, 1 / (12T))

    d_M = n - 2 * lattice_sum(χM, ones(N))
    d_D = 2 * lattice_sum(χD, ones(N)) - n + 2n^2

    # cos(q·r) averaged over the images of r
    iΩ0   = findfirst(==(0), Ω)
    iπ    = (L ÷ 2) * L + L ÷ 2 + 1      # q = (π, π)
    return (; U, T, t1, βJ = 4t1^2 / (U * T), n, d_GM, d_M, d_D,
              SzSz_00   = lattice_sum(χM, ones(N)),
              SzSz_10   = lattice_sum(χM, @. (cos(kx) + cos(ky)) / 2),
              SzSz_11   = lattice_sum(χM, @. cos(kx) * cos(ky)),
              SzSz_20   = lattice_sum(χM, @. (cos(2kx) + cos(2ky)) / 2),
              chiM_pipi = 2 * χM[iΩ0, iπ])
end

# ⟨S₀ᶻS_(1,0)ᶻ⟩ to order t1² at finite βU; → -βJ/16 for βU → ∞
SzSz_10_t2(βJ, βU) = -βJ / 16 * (1 - (1 - exp(-βU)) / βU) / (1 + exp(-βU / 2))^2

# -----------------------------------------------------------------------------
# All caches
# -----------------------------------------------------------------------------

files = if isempty(ARGS)
    runs = [r for r in (parse_run_basename(f) for f in readdir(postprocess_dir())) if r !== nothing &&
            r.strategy === :fdPA && r.iteration_scheme === iteration_scheme && r.U_str == U_scan &&
            (r.nmax, r.nq, r.NL) == (nmax, nq, NL_method)]
    [r.file for r in sort(runs; by = r -> r.T)]
else
    ARGS
end
isempty(files) && error("No fdPA caches for U = $U_scan, nmax = $nmax, nq = $nq, NL = $NL_method, " *
                        "scheme = $iteration_scheme in\n  $(postprocess_dir())\n" *
                        "Write them with precompute_sigma_chi.jl.")

rows = []
for file in files
    println(file)
    path = joinpath(postprocess_dir(), file)
    conv = load_convergence(path)
    push!(rows, (; file, equal_time(path)..., residual_norm = conv.residual_norm,
                   converged = Int(conv.converged)))   # 1/0: HDF5 has no Bool
end

println("\nDouble occupancy (fdPA is not conserving, so the three need not agree)")
@printf("%-46s %6s %7s %10s   %8s %8s %8s\n", "file", "T", "n", "residual", "d_GM", "d_M", "d_D")
for r in rows
    @printf("%-46s %6.3g %7.4f %10.2e   %8.5f %8.5f %8.5f\n",
            r.file, r.T, r.n, r.residual_norm, r.d_GM, r.d_M, r.d_D)
end

println("\nSpin correlators")
@printf("%-46s %9s %10s %10s %10s %9s\n", "file", "SzSz_00", "SzSz_10", "SzSz_11", "SzSz_20", "χ_M(π,π)")
for r in rows
    @printf("%-46s %9.5f %10.3e %10.3e %10.3e %9.4f\n",
            r.file, r.SzSz_00, r.SzSz_10, r.SzSz_11, r.SzSz_20, r.chiM_pipi)
end

println("\nRatios to the high-temperature terms -βJ/16, its finite-βU form, (βJ)²/32 and (βJ)²/64")
@printf("%-46s %7s %7s  %8s %8s %8s %8s\n", "file", "βJ", "βU", "r10", "r10(βU)", "r11", "r20")
for r in rows
    βU = r.U / r.T
    @printf("%-46s %7.4f %7.2f  %8.3f %8.3f %8.3f %8.3f\n", r.file, r.βJ, βU,
            r.SzSz_10 / (-r.βJ / 16), r.SzSz_10 / SzSz_10_t2(r.βJ, βU),
            r.SzSz_11 / (r.βJ^2 / 32), r.SzSz_20 / (r.βJ^2 / 64))
end

out = joinpath(output_dir(), "equal_time", "equal_time_fdpa.h5")
mkpath(dirname(out))
h5open(out, "w") do f
    for key in keys(rows[1])
        f[string(key)] = [getproperty(r, key) for r in rows]
    end
end
println("Saved to\n  $out")
