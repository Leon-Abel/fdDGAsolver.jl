# =============================================================================
# Momentum average of Re Σ for every precompute cache in output/postprocess/.
#
#   ⟨Re Σ⟩(ν) = (1/N_k) ∑_k Re Σ(k, iν),
#
# with N_k = nk² the points of the dense k-grid the cache stores Σ on. Printed
# at the lowest positive Matsubara frequency ν₀ = πT, together with the largest
# |⟨Re Σ⟩(ν)| over all cached ν, and the residual norm of the run. Re Σ is the raw
# (full physical) self-energy, not the difference to DMFT.
#
# `k_average_sigma()` returns the table; plot/plot_k_average_sigma.jl draws it.
#
# Usage: julia --project=script script/postprocess/k_average_sigma.jl
# =============================================================================

using HDF5
using Printf

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

"""
    k_average_sigma() -> Vector{NamedTuple}

One entry per cache in `output/postprocess/`: the run settings of
`parse_run_basename` plus `avg0` = ⟨Re Σ⟩(πT), `avgmax` = max_ν |⟨Re Σ⟩(ν)| and
`residual`.
"""
function k_average_sigma()
    runs = [r for r in (parse_run_basename(f) for f in readdir(postprocess_dir()))
            if r !== nothing]
    sort!(runs; by = r -> (string(r.strategy), string(r.iteration_scheme), r.NL, r.T, r.U))
    return map(runs) do r
        path = joinpath(postprocess_dir(), r.file)
        avg, ν, T = h5open(path, "r") do f
            ReΣ = read(f, "sigma/raw/re")                   # (nν, nk²)
            vec(sum(ReΣ; dims = 2)) ./ size(ReΣ, 2), read(f, "sigma/nu"), read(f, "params/T")
        end
        (; r..., avg0 = avg[nu0_row(ν, T)], avgmax = maximum(abs, avg),
                 residual = cache_residual(path))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @printf "%-6s %-9s %3s %7s %7s %14s %14s %10s\n" "algo" "scheme" "NL" "U" "T" "<ReΣ>(πT)" "max_ν|<ReΣ>|" "residual"
    for r in k_average_sigma()
        @printf "%-6s %-9s %3d %7s %7s %14.6e %14.6e %10.2e\n" strategy_label(r.strategy) r.iteration_scheme r.NL r.U_str r.T_str r.avg0 r.avgmax r.residual
    end
end
