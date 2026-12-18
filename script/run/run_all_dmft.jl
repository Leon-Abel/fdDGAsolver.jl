"""
run_all_dmft.jl

Batch driver: run `run_hubbard_model.jl` for the DMFT reference files
`data/dmft_U<U>_T<T>.h5`, optionally restricted to ranges of U and T.

`run_hubbard_model.jl` performs exactly one run per invocation, selected by
`--strategy` (scPA | fdPA — which reference vertex F0) and `--iteration-scheme`
(anderson | mfRG — how the fixed point is reached). This driver sweeps the cross
product

    selected (U, T) inputs  ×  strategies  ×  iteration_schemes

launching one fresh Julia process per combination. A failing / non-converging
combination is reported but does not abort the batch. A combination whose solver
file `output/hubbard_model/hubbard_<fd|sc>_<scheme>_U<U>_T<T>_nmax<..>_nq<..>_NL<..>.h5`
already exists is skipped, unless `--force` is given, in which case it is rerun
and the file overwritten.

Usage (from the repo root):
  julia --project=script -t <nthreads> script/run/run_all_dmft.jl [options]

Run with `--help` for the full option list. The sweep lists take comma-separated
values; everything not passed stays at `run_hubbard_model.jl`'s own default, so
the defaults are written down in exactly one place.

  --strategies         comma-separated scPA | fdPA            (default fdPA)
  --schemes            comma-separated anderson | mfRG        (default both)
  --Us                 comma-separated U values / U ranges    (default all on disk)
  --Ts                 comma-separated T values / T ranges    (default all on disk)
  --force              rerun combinations whose solver file already exists
  --tol                residual-norm convergence tolerance    (default: solver's)
  --maxiter            maximum parquet iterations             (default: solver's)
  --mem                Anderson history depth, both schemes   (default: solver's)
  --krylov-mem         dqgmres memory, passed to mfRG runs only (default: solver's)

`--tol` and `--maxiter` are not part of the solver file name, so a combination
already saved under other values is still skipped: pair a raised `--maxiter` with
`--force` to retry runs that stopped short of convergence.

`--Us` and `--Ts` select which of the files on disk to run; a file is run when
its U and its T are both selected. An entry is either a single value (`2.9`) or a
closed range `min:max` with either end optional (`2.0:2.12`, `2.8:`, `:1.0`);
entries are combined, so

  julia --project=script -t 8 script/run/run_all_dmft.jl --Us=0.5,2.0:2.12 --Ts=0.5

runs U = 0.5 together with every available U between 2.0 and 2.12, at T = 0.5.
U and T are read from the file name, not from the file, and an entry matching no
file is an error — reported up front rather than after the earlier (long) runs.

Examples:
  julia --project=script -t 8 script/run/run_all_dmft.jl --Ts=0.5
  julia --project=script -t 8 script/run/run_all_dmft.jl --nmax=12 --nq=6 --schemes=mfRG
  julia --project=script -t 8 script/run/run_all_dmft.jl --Us=5.0 --Ts=:2.0 --dry-run

Outputs land in `output/hubbard_model/`.
"""

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

# ---------------------------------------------------------------------------
# Options: the defaults when this file is executed in the REPL, overridden from
# the command line when it is run as a script (`--help` lists them).
# ---------------------------------------------------------------------------
@options "Run run_hubbard_model.jl across the DMFT inputs data/dmft_U<U>_T<T>.h5." begin
    "half-box size for the vertex grids"
    nmax       = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq         = 4, >(0)
    "vertex momentum structure: 1 (K2(k,q)≈K2(q), K3(k,k',q)≈K3(q)), 2 (K3(k,k',q)≈K3(q)), 3 (full momentum dependence)"
    NL_method  = 1, in(1:3)
    "threads for each started run (default: same as this batch script)"
    threads    = Threads.nthreads(), >(0)
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
    "comma-separated U values / `Umin:Umax` ranges (empty: every input on disk)"
    Us         = "2.2:2.7"
    "comma-separated T values / `Tmin:Tmax` ranges (empty: every input on disk)"
    Ts         = ""
    "list the runs and exit without launching anything"
    dry_run    = false
    "rerun (and overwrite) combinations whose solver file already exists"
    force      = false
    "residual-norm convergence tolerance for every run (-1: the solver's default)"
    tol        = -1.0, t -> t == -1 || t > 0
    "maximum parquet iterations for every run (-1: the solver's default)"
    maxiter    = -1, m -> m == -1 || m > 0
    "Anderson history depth for every run (-1: the solver's default)"
    mem        = -1, m -> m >= -1
    "dqgmres memory for the mfRG runs (-1: the solver's default)"
    krylov_mem = -1, k -> k == -1 || k >= 1
end

nthreads   = threads
# Validated here as well as in the child: a typo in a sweep list would otherwise
# only surface once that combination is reached, i.e. after the earlier (long)
# runs have already completed.
strategies = parse_strategies(strategies)
schemes    = parse_schemes(schemes)
U_ranges   = parse_U_ranges(Us)
T_ranges   = parse_U_ranges(Ts)   # same syntax for T

script = joinpath(@__DIR__, "run_hubbard_model.jl")

# ---------------------------------------------------------------------------
# Collect the DMFT inputs, keyed by the (U, T) in their file name
# ---------------------------------------------------------------------------
inputs = scan_dmft()   # sorted by U, then T; U and T as spelled in the name
isempty(inputs) && error("No dmft_U*_T*.h5 files found in $(data_dir())")

# An entry matching no file is a typo or a missing input file, not an empty sweep
# — say so before launching anything, and list what is available.
for (ranges, key, name) in ((U_ranges, :U, "U"), (T_ranges, :T, "T"))
    unmatched = [label for (lo, hi, label) in ranges
                 if !any(lo <= r[key] <= hi for r in inputs)]
    isempty(unmatched) || error(
        "No DMFT input for $name entry/entries $(join(unmatched, ", ")). " *
        "Available $name: $(join(unique(r[Symbol(name, "_str")] for r in inputs), ", ")).")
end

filter!(r -> in_U_ranges(r.U, U_ranges) && in_U_ranges(r.T, T_ranges), inputs)
isempty(inputs) && error("No DMFT input has both a selected U and a selected T. " *
                         "Available: $(join(("U$(r.U_str)_T$(r.T_str)" for r in scan_dmft()), ", ")).")

# One entry per process to launch. The input varies slowest so that all runs for
# a given input stay together in the log.
runs = [(r, strategy, scheme) for r in inputs
                              for strategy in strategies
                              for scheme in schemes]

# A combination is done once its solver file exists. `run_hubbard_model.jl` spells
# U and T in that name exactly as the DMFT file name does, so the name can be built
# here without loading the input. Saved means finished, not necessarily converged:
# a run that hit `maxiter` is skipped too, and needs `--force` to be retried.
saved(r, strategy, scheme) =
    isfile(solver_path(r.U_str, r.T_str, nmax, nq, NL_method, strategy, scheme))
run_label(r, strategy, scheme) = "U = $(r.U_str), T = $(r.T_str) [$strategy/$scheme]"

skipped = force ? empty(runs) : filter(c -> saved(c...), runs)
force || filter!(c -> !saved(c...), runs)

println("Running run_hubbard_model.jl for $(length(inputs)) DMFT input(s), " *
        "$(length(runs)) run(s) total" *
        (isempty(skipped) ? "" : ", $(length(skipped)) skipped as already saved (--force reruns them)") *
        (force ? " (--force: existing solver files are overwritten)" : ""))
println("  nmax = $nmax, nq = $nq, NL_method = $NL_method")
println("  strategies = $(join(strategies, ", ")), iteration_schemes = $(join(schemes, ", "))")
println("  tol = $(tol < 0 ? "default" : tol), maxiter = $(maxiter < 0 ? "default" : maxiter)")
println("  mem = $(mem < 0 ? "default" : mem), krylov_mem = $(krylov_mem < 0 ? "default" : krylov_mem) (mfRG only)")
println("  (U, T) = $(join(("($(r.U_str), $(r.T_str))" for r in inputs), ", "))")
println("  threads per run = $nthreads\n")

if dry_run
    for (i, c) in enumerate(runs)
        println("[$i/$(length(runs))] $(run_label(c...))" *
                (saved(c...) ? "  (overwrites saved solver)" : ""))
    end
    foreach(c -> println("[skip] $(run_label(c...))  (already saved)"), skipped)
    println("\n--dry-run: nothing launched.")
    exit(0)
end

isempty(runs) && (println("Every selected combination is already saved; nothing to run."); exit(0))

# ---------------------------------------------------------------------------
# Run each combination in a fresh Julia process
# ---------------------------------------------------------------------------
failures = String[]

for (i, (r, strategy, scheme)) in enumerate(runs)
    label = run_label(r, strategy, scheme)
    println("[$i/$(length(runs))] === $label ===")

    # `U<U>_T<T>` is the `--dmft` shorthand for data/dmft_U<U>_T<T>.h5.
    # Unset (-1) tol / maxiter / memory options are left out so the child keeps its own default;
    # krylov_mem goes to mfRG runs only, since run_hubbard_model.jl rejects it otherwise.
    args = child_args(; dmft = "U$(r.U_str)_T$(r.T_str)", nmax, nq, NL_method,
                        strategy, iteration_scheme = scheme,
                        tol        = tol < 0 ? nothing : tol,
                        maxiter    = maxiter < 0 ? nothing : maxiter,
                        mem        = mem < 0 ? nothing : mem,
                        krylov_mem = (scheme === :mfRG && krylov_mem >= 0) ? krylov_mem : nothing)
    t0 = time()
    try
        run(julia_cmd(script, args; threads = nthreads))
        println("[$i/$(length(runs))] done in $(format_duration(time() - t0)): $label\n")
    catch err
        @warn "run_hubbard_model.jl failed for $label" exception = err
        push!(failures, label)
    end
end

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
println("\n=== Batch complete: $(length(runs) - length(failures))/$(length(runs)) succeeded ===")
if !isempty(failures)
    println("Failed runs:")
    foreach(f -> println("  - $f"), failures)
    exit(1)
end
