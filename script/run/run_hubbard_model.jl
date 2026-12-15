"""
Solve the 2D Hubbard model with the finite-difference parquet solver and save the
converged solver object for post-processing.

One run per process, selected by two independent settings:

  `--strategy` — what the reference vertex F0 is:
    scPA  parquet approximation — no DMFT input, bare vertex as reference
    fdPA  finite-difference parquet DΓA — DMFT vertex as the reference

  `--iteration-scheme` (or `--scheme`) — how the fixed point is reached:
    anderson  Anderson-accelerated parquet iteration (`solve!`)
    mfRG      preconditioned iteration (`solve_using_mfRG_without_mixing!`)

The DMFT reference (temperature T, chemical potential, hopping and local vertex)
is read from `--dmft`; U and T are taken from it for both strategies.

Usage (from the repo root, multi-threaded):
  julia --project=script -t <nthreads> script/run/run_hubbard_model.jl [options]

Run with `--help` for the full option list and the current defaults. All options
are named, so order never matters and only what you set needs to be passed:

  julia --project=script -t 8 script/run/run_hubbard_model.jl --nmax=12 --nq=6
  julia --project=script -t 8 script/run/run_hubbard_model.jl --strategy=scPA --scheme=anderson
  julia --project=script -t 8 script/run/run_hubbard_model.jl --dmft=2.06 --NL=2
  julia --project=script -t 8 script/run/run_hubbard_model.jl --dmft=U5.0_T0.25
  julia --project=script -t 8 script/run/run_hubbard_model.jl --NL=3 --mem=10 --krylov-mem=20

`--mem` (Anderson history depth, both schemes) and `--krylov-mem` (dqgmres memory,
mfRG only) set the memory cost: each unit is one more copy of the unknowns. Left
at -1 they keep the solver defaults (mem 8 for anderson, 50 for mfRG; krylov-mem
200). They change how the fixed point is reached, not which one, so they are not
part of the output file name.

`--dmft` takes a path relative to the repo root, `U<U>_T<T>` as shorthand for
`data/dmft_U<U>_T<T>.h5`, or just the U when there is one input at that U.

Output — one HDF5 file under `output/hubbard_model/`:
  hubbard_<algo>_U<U>_T<T>_nmax<nmax>_nq<nq>_NL<NL_method>.h5
with <algo> one of sc_anderson, sc_mfRG, fd_anderson, fd_mfRG.

The file holds the full solver state written by `save!` (Gbare, G0, Σ0, F0, Π0pp,
Π0ph, G, Σ, F, Πpp, Πph) plus a `convergence` group (converged flag,
residual_norm, iterations, tol, maxiter). Reload the solver with
`load_hubbard_solver` (load_hubbard_data.jl); read the convergence verdict with
`load_convergence` (common/convergence.jl).
"""

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

# ---------------------------------------------------------------------------
# Options: the defaults when this file is executed in the REPL, overridden from
# the command line when it is run as a script (`--help` lists them). Declared
# before the heavy imports below, so `--help` and a mistyped option come back
# immediately instead of after MPI and fdDGAsolver have loaded.
# ---------------------------------------------------------------------------
@options "Solve the 2D Hubbard model with the finite-difference parquet solver." begin
    "half-box size for the vertex grids"
    nmax             = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq               = 4, >(0)
    "vertex momentum structure: 1 (K2(k,q)≈K2(q), K3(k,k',q)≈K3(q)), 2 (K3(k,k',q)≈K3(q)), 3 (full momentum dependence)"
    NL_method        = 1, in(1:3)
    "reference vertex F0: scPA (bare, parquet approximation) or fdPA (DMFT vertex)"
    strategy         = :fdPA, in(STRATEGIES)
    "how the fixed point is reached: anderson or preconditioning (mfRG)"
    iteration_scheme = :mfRG, in(ITERATION_SCHEMES)
    "DMFT reference: a path relative to the repo root, U<U>_T<T> (shorthand for data/dmft_U<U>_T<T>.h5), or just the U if there is one input at that U"
    dmft             = "2.876"
    "residual-norm convergence tolerance"
    tol              = 1.0e-8, >(0)
    "maximum parquet iterations"
    maxiter          = 200, >(0)
    "Anderson history depth, both schemes (-1: solver default, 8 for anderson, 50 for mfRG)"
    mem              = -1, m -> m >= -1
    "dqgmres memory of the mfRG preconditioner (-1: solver default, 200)"
    krylov_mem       = -1, k -> k == -1 || k >= 1
end

# -1 means "not set": `solve_run!` then leaves the solver's own default in place.
mem_kw        = mem        < 0 ? nothing : mem
krylov_mem_kw = krylov_mem < 0 ? nothing : krylov_mem
iteration_scheme === :anderson && krylov_mem_kw !== nothing &&
    error("--krylov-mem only applies to --scheme=mfRG.")


# Iterate Σ together with the vertex. Set explicitly rather than left to the
# defaults, which disagree between the two schemes (`solve!` updates Σ, the mfRG
# entry point does not), so that `iteration_scheme` only changes how the fixed
# point is reached and not which fixed point it is.
update_Σ = true

# The DMFT path is resolved before the heavy imports too: a missing input is the
# most common mistake, and it costs nothing to say so now. `resolve_dmft`
# (common/cli.jl) is the one place that turns what `--dmft` accepts into a path.
dmft_path = resolve_dmft(dmft)

# -----------------------------------------------------------------------
# Heavy imports
# -----------------------------------------------------------------------
using MPI
MPI.Init()

using fdDGAsolver
using MatsubaraFunctions
using Printf

@isdefined(ScriptRuns) || include(joinpath(@__DIR__, "..", "common", "ScriptRuns.jl"))
using .ScriptRuns

# -----------------------------------------------------------------------
# Load DMFT reference data (PHS)
# -----------------------------------------------------------------------

data_triqs = load_triqs_data(dmft_path)
(; T, U, μ, t1) = data_triqs.params

# The solver is named after the U and T stored in the file. Postprocessing finds
# the DMFT reference again from that name, so a file whose own name says otherwise
# would leave the run without a reference.
let r = parse_dmft_basename(basename(dmft_path))
    r !== nothing && (r.U_str, r.T_str) != (string(U), string(T)) &&
        @warn "DMFT file name disagrees with its params; the solver is named after the params" file = basename(dmft_path) U T
end

@mainprintf("=== PHS Hubbard model ===\n")
@mainprintf("  T     = %-8.4f  U  = %-8.4f  μ  = %-8.4f  t1 = %.4f\n", T, U, μ, t1)
@mainprintf("  nmax  = %-8d  nq = %-8d  NL = %d\n", nmax, nq, NL_method)
@mainprintf("  tol   = %-8.1e  maxiter = %d\n", tol, maxiter)
@mainprintf("  mem   = %-8s  krylov_mem = %s\n",
            something(mem_kw, "default"),
            iteration_scheme === :mfRG ? something(krylov_mem_kw, "default") : "n/a")
@mainprintf("  strategy = :%s,  iteration_scheme = :%s\n", strategy, iteration_scheme)

# -----------------------------------------------------------------------
# Build the solver — `strategy` picks the reference vertex F0, `NL_method` the
# momentum structure of K2/K3. Both live in common/runs.jl.
# -----------------------------------------------------------------------
@mainprintf("\n=== Running %s with %s ===\n", strategy_label(strategy), iteration_scheme)
@mainprintf("Create solver.\n")

S = build_solver_from_dmft(data_triqs, nmax, nq, NL_method; strategy)

# The solver keeps everything it needs (Gbare, G0, Σ0 and the local vertex Γ that
# F0 wraps), so the rest of the DMFT payload — G, G0, Σ, occ — can go.
data_triqs = nothing

@mainprintf("Initialize symmetry group.\n")
t_sym = time()
init_sym_grp!(S)
@mainprintf("Symmetry group initialized in %.3f seconds.\n", time() - t_sym)

# -----------------------------------------------------------------------
# Converge it
# -----------------------------------------------------------------------
@mainprintf("Start solver.\n")
t_solve = time()
result = solve_run!(S; strategy, iteration_scheme, maxiter, tol, update_Σ,
                    mem = mem_kw, krylov_mem = krylov_mem_kw,
                    verbose = mpi_ismain())
@mainprintf("Solver finished in %.3f seconds.\n", time() - t_solve)

# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------
if mpi_ismain()
    @printf("\n=== Saving %s-data ===\n", ALGO_FAMILY[strategy])
    path  = solver_path(U, T, nmax, nq, NL_method, strategy, iteration_scheme)
    fname = save_run!(path, S, result; tol, maxiter)
    @printf("%s-data saved to %s\n", ALGO_FAMILY[strategy], fname)
end
