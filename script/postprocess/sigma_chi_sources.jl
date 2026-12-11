# =============================================================================
# Data sources shared by the Σ / χ plot scripts.
#
# Each figure compares up to three sources at the lowest fermionic frequency
# iν = iπT and at iω = 0:
#
#   * solver runs: the caches written by precompute_sigma_chi.jl, which hold
#     Σ(iν, k) and χ_{D,M}(iω, k) on the dense k-grid
#   * DMFT: the local reference the solver runs start from
#   * detQMC: the L = 16 benchmark along the Γ-X-M-Γ path
#
# All three are returned in the solver's convention, as the four fields of
# `FIELDS`: Re Σ, Im Σ, the density susceptibility χ_D and the magnetic χ_M.
# A "tilde" quantity X̃ = X − X_DMFT is the difference to the DMFT reference.
# =============================================================================

using DelimitedFiles
using Printf

include(joinpath(@__DIR__, "precompute_sigma_chi.jl"))   # precompute, dmft_reference, ScriptCommon

"The quantities a Σ / χ figure draws, one panel each."
const FIELDS = (:ReΣ, :ImΣ, :χD, :χM)

# -----------------------------------------------------------------------------
# Solver runs
# -----------------------------------------------------------------------------

"""
    run_cache(U, T, nmax, nq, NL, strategy, scheme; resmax = Inf) -> path or nothing

Cache file of one solver run, with `U` and `T` as spelled in the file names.

- A missing cache is generated with `precompute`. Only that step reads the saved
  solver, and it is skipped when no solver was saved.
- A run whose final residual norm is above `resmax` is dropped. The residual
  decides alone: a run that stopped just short of its own tolerance is still
  usable data.

Returns `nothing`, with a warning, if the run is not available.
"""
function run_cache(U, T, nmax, nq, NL, strategy, scheme; resmax = Inf)
    label = "$(ALGO_FAMILY[strategy])_$(scheme)/NL$(NL) at U=$U"
    file  = postprocess_path(U, T, nmax, nq, NL, strategy, scheme)
    if !isfile(file)
        solver = solver_path(U, T, nmax, nq, NL, strategy, scheme)
        isfile(solver) ||
            (@warn "No cache and no saved solver for $label; skipping it.\n  $solver"; return nothing)
        try
            precompute(U, nmax, nq, NL, strategy, scheme; T)
        catch err
            @warn "Could not obtain $label; skipping it." exception = err
            return nothing
        end
        isfile(file) || (@warn "precompute wrote no cache for $label; skipping it."; return nothing)
    end
    residual = cache_residual(file)
    residual <= resmax ||
        (@warn @sprintf("Dropping %s: residual %.3e > resmax %.1e.", label, residual, resmax); return nothing)
    return file
end

"""
    read_k_row(file, T; tilde = false) -> (; ReΣ, ImΣ, χD, χM, nk)

Σ(iπT, k) and χ_{D,M}(0, k) from a cache, on all nk² points of the dense k-grid
(index with `k_index`). `T` is the temperature value. `tilde = true` reads X̃
instead of X.
"""
function read_k_row(file, T; tilde = false)
    g = tilde ? "tilde" : "raw"
    return h5open(file, "r") do f
        iν = nu0_row(read(f, "sigma/nu"), T)
        iΩ = omega0_row(read(f, "chi/omega"))
        # `dset[i, :]` reads that row only, not the whole (nν × nk²) matrix.
        (ReΣ = f["sigma/$g/re"][iν, :], ImΣ = f["sigma/$g/im"][iν, :],
         χD  = f["chi/$g/D"][iΩ, :],    χM  = f["chi/$g/M"][iΩ, :],
         nk  = read(f, "params/nk"))
    end
end

"""
    local_sigma_correction(row, dmft) -> row

Local self-energy correction of Lihm 2025, Eq. (8): the k-average of Σ is
replaced by the DMFT self-energy,

    Σ_corr(k) = Σ(k) + Σ_DMFT − (1/N_k) Σ_k' Σ(k'),

with N_k the number of points of the dense k-grid. `row` is a `read_k_row`
result and `dmft` a `dmft_at_nu0` result. χ is unchanged.

Pass `dmft = nothing` for a tilde row Σ̃ = Σ − Σ_DMFT: there Eq. (8) reduces to
Σ̃ − (1/N_k) Σ_k' Σ̃, as the DMFT value cancels.
"""
function local_sigma_correction(row, dmft)
    kmean(x) = sum(x) / length(x)
    add(f)   = dmft === nothing ? 0.0 : dmft[f]
    return merge(row, (ReΣ = row.ReΣ .- kmean(row.ReΣ) .+ add(:ReΣ),
                       ImΣ = row.ImΣ .- kmean(row.ImΣ) .+ add(:ImΣ)))
end

# -----------------------------------------------------------------------------
# DMFT reference
# -----------------------------------------------------------------------------

"""
    dmft_at_nu0(U; T) -> (; ReΣ, ImΣ, χD, χM)

DMFT reference at iν = iπT (Σ) and iω = 0 (χ), with `U` and `T` as spelled in
the file names. It is momentum independent.

The solver stores i·Σ, so the physical parts are Re Σ = imag and Im Σ = −real
of the stored value; the DMFT Σ is converted the same way here, so both sources
compare directly. At particle-hole symmetry Re Σ = 0.
"""
function dmft_at_nu0(U; T)
    r = dmft_reference(U; T)
    return (ReΣ = imag(r.Σ_DMFT_ν0), ImΣ = -real(r.Σ_DMFT_ν0),
            χD  = r.chi_D_DMFT,      χM  = r.chi_M_DMFT)
end

"The entry of `Ustrs` (U as spelled in the file names) equal to the number `u`, or `nothing`."
function match_U(Ustrs, u)
    i = findfirst(s -> isapprox(parse(Float64, s), u; atol = U_ATOL), Ustrs)
    return i === nothing ? nothing : Ustrs[i]
end

# -----------------------------------------------------------------------------
# detQMC benchmark
# -----------------------------------------------------------------------------

"""
Columns of the three detQMC path files: field, file, value column, error
column, sign. Re Σ is stored with the opposite sign to the solver's.
"""
const DQMC_FILES = (
    (:ReΣ, "SlfEngkIwnPathGXMG_L16.txt", 4, 5, -1),
    (:ImΣ, "SlfEngkIwnPathGXMG_L16.txt", 6, 7,  1),
    (:χD,  "DenDenkIwnPathGXMG_L16.txt", 4, 5,  1),
    (:χM,  "SpinZZkIwnPathGXMG_L16.txt", 4, 5,  1),
)

"""
    read_dqmc(dir) -> (; kx, ky, ReΣ, ImΣ, χD, χM) or nothing

The detQMC data set in folder `dir`, one row per point of its Γ-X-M-Γ path:
the momentum (kx, ky) in units of π and, per field, `(; val, err)` in the
solver's convention. The raw quantities are stored, never X̃. Returns
`nothing`, with a warning, if a file is missing.
"""
function read_dqmc(dir)
    fields = Dict{Symbol, Any}()
    kx = ky = Float64[]
    for (f, fname, vcol, ecol, sgn) in DQMC_FILES
        path = joinpath(dir, fname)
        isfile(path) || (@warn "No detQMC file at\n  $path"; return nothing)
        d  = readdlm(path)
        kx = Float64.(d[:, 2]) ./ π
        ky = Float64.(d[:, 3]) ./ π
        fields[f] = (val = sgn .* Float64.(d[:, vcol]), err = Float64.(d[:, ecol]))
    end
    return (; kx, ky, (f => fields[f] for f in FIELDS)...)
end

# A momentum component (units of π) folded into [0, 1] by 2π periodicity and k → −k.
_fold_pi(x) = (y = mod(x, 2); y > 1 ? 2 - y : y)

"""
    dqmc_row(q, kx, ky) -> Int or nothing

Row of the detQMC path `q` (from `read_dqmc`) at the momentum equivalent to
(kx, ky)π. The momentum is folded into the wedge 0 ≤ ky ≤ kx ≤ 1, in which the
Γ-X-M-Γ path lies, using the square-lattice symmetries.
"""
function dqmc_row(q, kx, ky)
    a, b = _fold_pi(kx), _fold_pi(ky)
    a, b = max(a, b), min(a, b)
    return findfirst(i -> isapprox(q.kx[i], a; atol = 1e-6) && isapprox(q.ky[i], b; atol = 1e-6),
                     eachindex(q.kx))
end
