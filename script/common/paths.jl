# =============================================================================
# Folder locations, run settings, and the file names runs are saved under.
#
# This file does not load `fdDGAsolver`, so batch scripts can use it without
# the slow package load.
# =============================================================================

"Full path of the repository folder."
const REPO_ROOT = rstrip(normpath(joinpath(@__DIR__, "..", "..")), ('/', '\\'))

# Path inside the repository, e.g. `repo_path("data", "file.h5")`.
repo_path(parts...) =normpath(joinpath(REPO_ROOT, parts...))

data_dir()    = repo_path("data")
output_dir()  = repo_path("output")
# Each plotting script writes to its own subfolder, e.g. `figures_dir("sigma_chi_vs_U")`.
figures_dir(parts...) = repo_path("figures", parts...)

# -----------------------------------------------------------------------------
# Run settings
# -----------------------------------------------------------------------------
# A run is described by two settings:
#
#   strategy         :scPA | :fdPA      — which reference vertex F0 the solver uses
#   iteration_scheme :anderson | :mfRG  — how the solver iterates
#
# File names use the short forms "sc" / "fd" for the strategy.

const STRATEGIES        = (:scPA, :fdPA)
const ITERATION_SCHEMES = (:anderson, :mfRG)

# Strategy -> short form in file names, and back.
const ALGO_FAMILY         = Dict(:scPA => "sc", :fdPA => "fd")
const STRATEGY_OF_FAMILY  = Dict(v => k for (k, v) in ALGO_FAMILY)

"Name of a strategy for plot legends and printed output."
strategy_label(strategy) = strategy === :fdPA ? "pDΓA" : "PA"

"""
    arg_symbol(s) -> Symbol

Turn a string into a symbol, dropping a leading colon: both `"fdPA"` and
`":fdPA"` give `:fdPA`.
"""
arg_symbol(s) = Symbol(lstrip(String(s), ':'))

"Error if `strategy` or `iteration_scheme` is not a known value."
function check_run(strategy, iteration_scheme)
    strategy         in STRATEGIES        || error("strategy must be one of $(STRATEGIES), got :$strategy.")
    iteration_scheme in ITERATION_SCHEMES || error("iteration_scheme must be one of $(ITERATION_SCHEMES), got :$iteration_scheme.")
    return nothing
end

# Error if `NL_method` is not 1, 2 or 3.
check_NL(NL_method) =
    NL_method in 1:3 ? nothing : error("NL_method must be 1, 2 or 3, got $NL_method.")

# -----------------------------------------------------------------------------
# File names
# -----------------------------------------------------------------------------
# U and T are put into file names exactly as given (e.g. `2.0875` stays `2.0875`).

"""
    run_basename(U, T, nmax, nq, NL_method, strategy, iteration_scheme) -> String

File name of a run. The saved solver (`output/hubbard_model/`) and its
precompute cache (`output/postprocess/`) use the same name.
"""
run_basename(U, T, nmax, nq, NL_method, strategy, iteration_scheme) =
    "hubbard_$(ALGO_FAMILY[strategy])_$(iteration_scheme)_U$(U)_T$(T)" *
    "_nmax$(nmax)_nq$(nq)_NL$(NL_method).h5"

"Folder where solvers are saved."
solver_dir() =joinpath(output_dir(), "hubbard_model")

"Full path of the saved solver for one run."
solver_path(a::Vararg{Any,7}) = joinpath(solver_dir(), run_basename(a...))

"""
Pattern that matches file names made by `run_basename`, and picks out
`(family, scheme, U, T, nmax, nq, NL)` as strings. Used to find runs by name.
If you change `run_basename`, change this too.
"""
const RUN_FILE_RE = r"^hubbard_([a-z]+)_([A-Za-z]+)_U([0-9]*\.?[0-9]+)_T([0-9]*\.?[0-9]+)_nmax([0-9]+)_nq([0-9]+)_NL([0-9]+)\.h5$"

"""
    parse_run_basename(name) -> NamedTuple or nothing

Read the run settings back from a file name (the reverse of [`run_basename`](@ref)).

Returns `nothing` if `name` is not a run file. If the strategy or scheme in the
name is unknown, that field is `nothing`.
"""
function parse_run_basename(name)
    m = match(RUN_FILE_RE, name)
    m === nothing && return nothing
    fam, scheme = m.captures[1], Symbol(m.captures[2])
    return (; file = name,
              U_str = m.captures[3], T_str = m.captures[4],
              U    = parse(Float64, m.captures[3]),
              T    = parse(Float64, m.captures[4]),
              nmax = parse(Int,     m.captures[5]),
              nq   = parse(Int,     m.captures[6]),
              NL   = parse(Int,     m.captures[7]),
              strategy         = get(STRATEGY_OF_FAMILY, fam, nothing),
              iteration_scheme = scheme in ITERATION_SCHEMES ? scheme : nothing)
end

# -----------------------------------------------------------------------------
# Anderson-depth scan
# -----------------------------------------------------------------------------
# These runs are saved in their own folder, and their file names also include
# the Anderson settings `mem` and `delta`.

anderson_depth_dir() = joinpath(output_dir(), "anderson_depth")

anderson_depth_basename(mem, δ, U, T, nmax, nq, NL_method) =
    "hubbard_fd_anderson_mem$(mem)_delta$(δ)_U$(U)_T$(T)" *
    "_nmax$(nmax)_nq$(nq)_NL$(NL_method).h5"

anderson_depth_path(a::Vararg{Any,7}) =
    joinpath(anderson_depth_dir(), anderson_depth_basename(a...))

"""
Pattern that matches Anderson-depth file names for the given `nmax`, `nq` and
`NL_method`, and picks out `mem`, `delta` and `U`. Any U and T match.
"""
anderson_depth_re(nmax, nq, NL_method; mem = raw"\d+", delta = "[0-9.]+") =
    Regex("^hubbard_fd_anderson_mem($mem)_delta($delta)_U([0-9.]+)_T[0-9.]+" *
          "_nmax$(nmax)_nq$(nq)_NL$(NL_method)\\.h5\$")

# -----------------------------------------------------------------------------
# Precompute cache
# -----------------------------------------------------------------------------
# One file per run with the computed Σ and χ (see precompute_sigma_chi.jl).
# If the file exists, the run has been precomputed.

postprocess_dir() = joinpath(output_dir(), "postprocess")

"""
    postprocess_path(U, T, nmax, nq, NL_method, strategy, iteration_scheme) -> String

Path of the precompute cache file for one run.
"""
postprocess_path(a::Vararg{Any,7}) = joinpath(postprocess_dir(), run_basename(a...))

# -----------------------------------------------------------------------------
# DMFT reference input
# -----------------------------------------------------------------------------

# One file per DMFT solution, `data/dmft_U<U>_T<T>.h5`. U and T are spelled as
# `string` writes the `params/U`, `params/T` stored inside, which is also how
# `run_hubbard_model.jl` spells them in the solver name. So a DMFT input, the
# solver grown from it and its precompute cache all share one (U, T) pair.

"""
    dmft_basename(U, T) -> String
    dmft_file(U, T)     -> String

File name / full path of the DMFT input at interaction `U` and temperature `T`.
"""
dmft_basename(U, T) = "dmft_U$(U)_T$(T).h5"
dmft_file(U, T)     = joinpath(data_dir(), dmft_basename(U, T))

"""
Pattern that matches file names made by `dmft_basename`, and picks out `(U, T)`
as strings. If you change `dmft_basename`, change this too.
"""
const DMFT_FILE_RE = r"^dmft_U([0-9]*\.?[0-9]+)_T([0-9]*\.?[0-9]+)\.h5$"

"""
    parse_dmft_basename(name) -> NamedTuple or nothing

Read `(U, T)` back from a DMFT file name (the reverse of [`dmft_basename`](@ref)),
as strings spelled as in the name and as numbers. Returns `nothing` if `name` is
not a DMFT file name.
"""
function parse_dmft_basename(name)
    m = match(DMFT_FILE_RE, name)
    m === nothing && return nothing
    return (; file = name, U_str = m.captures[1], T_str = m.captures[2],
              U = parse(Float64, m.captures[1]), T = parse(Float64, m.captures[2]))
end

"""
    scan_dmft() -> Vector{NamedTuple}

Every DMFT input in `data/`, as [`parse_dmft_basename`](@ref) reads it, sorted
by U and then T.
"""
function scan_dmft()
    d = data_dir()
    isdir(d) || return NamedTuple[]
    runs = [r for r in (parse_dmft_basename(f) for f in readdir(d)) if r !== nothing]
    return sort!(runs; by = r -> (r.U, r.T))
end

"""
    scan_dmft_U(T) -> Vector{String}

All U with a DMFT input at temperature `T`, sorted from smallest to largest.
Returned as strings, written as in the file name.
"""
scan_dmft_U(T) = String[r.U_str for r in scan_dmft() if r.T == _num(T)]

"""
    dmft_T(U) -> String

Temperature of the DMFT input at interaction `U`, as written in its file name,
for callers that know only U. Errors if there is no input at U, or more than
one (a temperature scan at fixed U): then T has to be given.
"""
function dmft_T(U)
    Ts = String[r.T_str for r in scan_dmft() if r.U == _num(U)]
    length(Ts) == 1 && return only(Ts)
    isempty(Ts) && error("No DMFT input for U = $U in\n  $(data_dir())")
    error("There are DMFT inputs for U = $U at several temperatures, so T has to " *
          "be given. Available T: $(join(Ts, ", ")).")
end

# A value that may be given as a string (as spelled in a file name) or a number.
_num(x) = x isa AbstractString ? parse(Float64, x) : Float64(x)

# -----------------------------------------------------------------------------
# detQMC benchmark (external, L = 16 lattice)
# -----------------------------------------------------------------------------
# One folder per U, `data/DQMC/U<U>/`, with U written to three decimals
# (`U1.600`), so not spelled the way the DMFT file names spell it (`dmft_U1.6_…`).
# Folders are therefore matched to a U by value, not by name. Each holds three
# files sampled along the Γ-X-M-Γ path:
#
#   SlfEngkIwnPathGXMG_L16.txt  [path, kx, ky, ReΣ, err, ImΣ, err]  self-energy at iν = iπT
#   DenDenkIwnPathGXMG_L16.txt  [path, kx, ky, χ_D, err]            density χ at iω = 0
#   SpinZZkIwnPathGXMG_L16.txt  [path, kx, ky, χ_M, err]            spin χ at iω = 0
#
# and most also hold Double.Occupancy.txt [⟨n↑n↓⟩, err]. Every folder was run at
# the one temperature `DQMC_T`.

"Temperature all detQMC data sets were run at."
const DQMC_T = 0.5

"Folder that holds the per-U detQMC folders."
dqmc_root() = joinpath(data_dir(), "DQMC")

"Pattern that matches a detQMC folder name and picks out U as a string."
const DQMC_DIR_RE = r"^U([0-9]*\.?[0-9]+)$"

"""
    scan_dqmc() -> Vector{NamedTuple}

Every detQMC data set under `data/DQMC/`, as `(; U, dir)` with `U` a number and
`dir` the full path of its folder, sorted by U.
"""
function scan_dqmc()
    root = dqmc_root()
    isdir(root) || return NamedTuple[]
    runs = NamedTuple[]
    for name in readdir(root)
        m = match(DQMC_DIR_RE, name)
        (m === nothing || !isdir(joinpath(root, name))) && continue
        push!(runs, (; U = parse(Float64, m.captures[1]), dir = joinpath(root, name)))
    end
    return sort!(runs; by = r -> r.U)
end

"""
    dqmc_dir(U) -> String or nothing

Folder of the detQMC data set at interaction `U` (a number, or a string as
spelled in a DMFT file name), or `nothing` if there is none.
"""
function dqmc_dir(U)
    runs = scan_dqmc()
    i    = findfirst(r -> isapprox(r.U, _num(U); atol = 1e-8), runs)
    return i === nothing ? nothing : runs[i].dir
end

# -----------------------------------------------------------------------------
# AIM susceptibility scan (calculate_susceptibilities.jl -> plot_susceptibilities.jl)
# -----------------------------------------------------------------------------
# A temperature scan of the Anderson impurity model (not a Hubbard run), so it
# uses its own folder and file names.

"Folder where the χ(T) scans are saved."
chi_scan_dir() = joinpath(output_dir(), "susceptibilities")

"Methods a χ(T) scan can use, as written in the file name."
const CHI_SCAN_METHODS = (:sc, :fd, :HA)

"""
    chi_scan_basename(method, nmax, T_lo, T_hi, nT) -> String
    chi_scan_path(method, nmax, T_lo, T_hi, nT)     -> String

File name / full path of the χ(T) scan for one method (`:sc`, `:fd` or `:HA`).
"""
function chi_scan_basename(method, nmax, T_lo, T_hi, nT)
    method in CHI_SCAN_METHODS ||
        error("method must be one of $(CHI_SCAN_METHODS), got :$method.")
    return "Chi_$(method)_$(nmax)_$(T_lo)_$(T_hi)_$(nT).h5"
end

chi_scan_path(a::Vararg{Any,5}) = joinpath(chi_scan_dir(), chi_scan_basename(a...))
