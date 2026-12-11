# =============================================================================
# Command-line arguments shared by all scripts.
#
# Most scripts declare their options with `@options`, which takes the defaults,
# help texts and checks from one block at the top of the script. The few that
# still build an `ArgParseSettings` by hand use the argument groups further down,
# to which the script passes its own defaults, e.g.
# `add_box_args!(settings; nmax, nq, NL_method)`.
#
# All arguments are named, so their order does not matter.
# =============================================================================


using ArgParse  # used here: ArgParseSettings, add_arg_table!, ArgParse.parse_item

# Accept both `--strategy=fdPA` and `--strategy=:fdPA` (the colon is dropped).
ArgParse.parse_item(::Type{Symbol}, x::AbstractString) = arg_symbol(x)

"""
    cli_settings(description; kwargs...) -> ArgParseSettings

Base settings for a script, including `--help`.

On the command line, use dashes instead of underscores: `--NL_method` is typed
as `--NL-method`. The value is still stored under `"NL_method"`.
"""
function cli_settings(description; kwargs...)
    return ArgParseSettings(;
        description,                # shown at the top of `--help`
        autofix_names   = true,     # `--NL_method` is typed as `--NL-method`
        add_help        = true,     # add the `--help` option
        exit_after_help = true,     # stop the script after printing `--help`
        kwargs...)                  # any other ArgParseSettings options
end

# -----------------------------------------------------------------------------
# Options declared once, for the REPL and the command line alike
# -----------------------------------------------------------------------------

"""
    @options description begin
        "help text"
        name = default
        "help text"
        name = default, check
        ...
    end

Declare a script's options in one place. Each `name = default` becomes a global
variable, and `options()` returns all of them, with their current values, as a
NamedTuple.

When the file is run as a script, the command line overrides the defaults. This
does not happen when the file is `include`d or executed in the REPL.

- An option `--name=value` takes the type of its default.
- A Bool is a switch: `--name` sets it and `--no-name` clears it, so a default of
  `true` can be turned off.
- `check` is optional. A value for which `check(value)` is false is rejected.
- Underscores in a name are typed as dashes.
- `--help` lists every option with its help text and default.
- A few options also answer to a short alias, listed in `OPTION_ALIASES`.

So the defaults in the block are the defaults on both routes, and editing the
block and executing the file again is how to change a figure in the REPL:

    @options "Plot Σ versus U." begin
        "temperature, as spelled in the file names"
        T    = "0.5"
        "half-box size for the vertex grids"
        nmax = 10, >(0)
        "plot X − X_DMFT instead of X"
        tilde = false
    end
"""
macro options(description, block)
    Meta.isexpr(block, :block) || error("@options: expected a `begin … end` block")
    entries = []                      # (name, default, help, check) per option
    help    = ""
    for ex in block.args
        ex isa LineNumberNode && continue
        # A string right above `name = default` parses as its docstring:
        # `Core.@doc help (name = default)`.
        if Meta.isexpr(ex, :macrocall) && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
            help, ex = ex.args[end-1], ex.args[end]
        elseif ex isa AbstractString || Meta.isexpr(ex, :string)
            help = ex
            continue
        end
        Meta.isexpr(ex, :(=)) && ex.args[1] isa Symbol ||
            error("@options: expected `name = default`, got `$ex`")
        name, rhs = ex.args
        # `name = default, check` parses as `name = (default, check)`.
        default, check = Meta.isexpr(rhs, :tuple) && length(rhs.args) == 2 ?
                         (rhs.args[1], rhs.args[2]) : (rhs, nothing)
        push!(entries, (name, default, help, check))
        help = ""
    end
    names = [e[1] for e in entries]
    file  = String(__source__.file)

    assign_defaults = [:($(esc(n)) = $(esc(d))) for (n, d, _, _) in entries]
    spec = Expr(:vect, [:(($(QuoteNode(n)), $(esc(n)), $(esc(h)), $(esc(c))))
                        for (n, _, h, c) in entries]...)
    assign_parsed = [:($(esc(n)) = parsed[$(String(n))]) for n in names]
    define_options = esc(:(options() = (; $(names...))))

    return quote
        $(assign_defaults...)
        if abspath(PROGRAM_FILE) == $file
            parsed = $parse_options($(esc(description)), ARGS, $spec)
            $(assign_parsed...)
        end
        $define_options
        nothing
    end
end

"""
Short aliases, the same in every script that has the option: `--NL` for
`--NL-method`, `--scheme` for `--iteration-scheme`, and `--iteration-schemes` for
`--schemes`.
"""
const OPTION_ALIASES = Dict(:NL_method        => ["--NL"],
                            :iteration_scheme => ["--scheme"],
                            :schemes          => ["--iteration_schemes"])

"""
    parse_options(description, args, spec) -> Dict

Command-line parser behind [`@options`](@ref). `spec` holds one
`(name, default, help, check)` per option.
"""
function parse_options(description, args, spec)
    s = cli_settings(description)
    for (name, default, help, check) in spec
        flag = "--$name"                             # autofix_names types `_` as `-`
        if default isa Bool
            mark(on) = on == default ? " (default)" : ""
            add_arg_table!(s,
                [flag],        Dict(:help => help * mark(true), :action => :store_const,
                                    :constant => true,  :default => default, :dest_name => "$name"),
                ["--no-$name"], Dict(:help => "the opposite of $(replace(flag, '_' => '-'))" * mark(false),
                                    :action => :store_const,
                                    :constant => false, :default => default, :dest_name => "$name"))
        else
            opts = Dict{Symbol, Any}(:help => help, :arg_type => typeof(default), :default => default)
            check === nothing || (opts[:range_tester] = check)
            add_arg_table!(s, [flag; get(OPTION_ALIASES, name, String[])], opts)
        end
    end
    return parse_args(args, s)
end

# -----------------------------------------------------------------------------
# Reusable argument groups
# -----------------------------------------------------------------------------
# Each function adds a group of related arguments. Default values must be
# passed in by the calling script.

"""
    add_box_args!(s; nmax, nq, NL_method)

Vertex grid size (`--nmax`, `--nq`) and momentum structure (`--NL`).

Pass `NL_method = nothing` to skip `--NL` (used by plot scripts, which take a
list of NL methods via their own `--nls` option).
"""
function add_box_args!(s; nmax, nq, NL_method)
    add_arg_table!(s,
        ["--nmax"], Dict(:help     => "half-box size for the vertex grids",    # text shown by `--help`
                         :arg_type => Int,                                     # convert the input to this type
                         :default  => nmax,                                    # value used if the option is not given
                         :range_tester => >(0)),                               # reject values that fail this test
        ["--nq"],   Dict(:help     => "linear k-grid size for the vertex mesh",
                         :arg_type => Int, :default => nq,
                         :range_tester => >(0)))                               # must be positive
    NL_method === nothing && return s
    add_arg_table!(s,
        ["--NL_method", "--NL"],    # full name, short alias
                    Dict(:help     => "vertex momentum structure: 1 (K2(k,q)≈K2(q), K3(k,k',q)≈K3(q)), " *
                                      "2 (K3(k,k',q)≈K3(q)), 3 (full momentum dependence)",
                         :arg_type => Int,
                         :default => NL_method,
                         :range_tester => in(1:3)))      # must be 1, 2 or 3
    return s
end

"""
    add_run_args!(s; strategy, iteration_scheme)

`--strategy` (reference vertex) and `--iteration_scheme` (solver method).
"""
function add_run_args!(s; strategy, iteration_scheme)
    add_arg_table!(s,
        ["--strategy"], Dict(:help     => "reference vertex F0: scPA (bare, parquet " *
                                          "approximation) or fdPA (DMFT vertex)",
                             :arg_type => Symbol,
                             :default => strategy,
                             :range_tester => in(STRATEGIES)),  # must be a known strategy
        ["--iteration_scheme", "--scheme"],
                        Dict(:help     => "how the fixed point is reached: anderson or preconditioning (mfRG)",
                             :arg_type => Symbol,
                             :default => iteration_scheme,
                             :range_tester => in(ITERATION_SCHEMES)))  # must be a known scheme
    return s
end

"""
    add_threads_arg!(s; threads)

Number of threads for each run started by a batch script.
"""
function add_threads_arg!(s; threads)
    add_arg_table!(s,
        ["--threads"], Dict(:help => "threads for each started run (default: same as this batch script)",
                            :arg_type => Int, 
                            :default => threads,
                            :range_tester => >(0)))         # must be positive
    return s
end

"""
    add_flags!(s, "name" => "help text", ...)

Add yes/no switches that take no value. Each switch is off (`false`) unless it
is typed on the command line, which turns it on (`true`).

Example: `add_flags!(settings, "dry-run" => "list the runs and exit")`, then
`julia script.jl --dry-run` gives `parsed["dry_run"] == true`.
"""
function add_flags!(s, flags::Pair{String,String}...)
    for (name, help) in flags
        add_arg_table!(s, ["--$name"], Dict(:help => help, :action => :store_true))  # false unless the flag is given
    end
    return s
end

# -----------------------------------------------------------------------------
# List-valued arguments
# -----------------------------------------------------------------------------
# Lists are passed as one comma-separated string, e.g. `--mems=0,4,8`,
# and parsed by the functions below.

"""
    parse_ints(s) -> Vector{Int}

Comma-separated integers; ranges `lo:hi` and `lo:step:hi` are allowed.
Duplicates are removed and the result is sorted: `"0,1:4,16"` -> `[0, 1, 2, 3, 4, 16]`.
"""
function parse_ints(s)
    out = Int[]
    for part in split(s, ',')
        item = strip(part)
        isempty(item) && continue
        if occursin(':', item)
            bounds = parse.(Int, strip.(split(item, ':')))
            r = length(bounds) == 2 ? (bounds[1]:bounds[2])            :
                length(bounds) == 3 ? (bounds[1]:bounds[2]:bounds[3])  :
                error("Range must be `lo:hi` or `lo:step:hi`, got `$item`.")
            isempty(r) && error("Range `$item` is empty.")
            append!(out, r)
        else
            push!(out, parse(Int, item))
        end
    end
    isempty(out) && error("Expected at least one integer, got `$s`.")
    return sort!(unique!(out))
end

"""
    parse_floats(s) -> Vector{Float64}

Comma-separated numbers. Duplicates are removed and the result is sorted.
"""
function parse_floats(s)
    out = [parse(Float64, strip(p)) for p in split(s, ',') if !isempty(strip(p))]
    isempty(out) && error("Expected at least one number, got `$s`.")
    return sort!(unique!(out))
end

"""
    parse_symbols(s) -> Vector{Symbol}

Comma-separated symbols; the leading colon is optional: `"scPA,:fdPA"` -> `[:scPA, :fdPA]`.
"""
function parse_symbols(s)
    out = [arg_symbol(strip(p)) for p in split(s, ',') if !isempty(strip(p))]
    isempty(out) && error("Expected at least one value, got `$s`.")
    return unique!(out)
end

"""
    parse_dmft_inputs(s) -> Vector{String}

Comma-separated DMFT inputs, as paths relative to the repo root. Two shorthands
name a file in `data/`: `U<U>_T<T>` stands for `data/dmft_U<U>_T<T>.h5`, and a
plain number U for the one DMFT input at that U (an error if there are inputs at
several temperatures, see `dmft_T`).
"""
function parse_dmft_inputs(s)
    out = String[]
    for part in split(s, ',')
        item = String(strip(part))
        isempty(item) && continue
        m = match(r"^U([0-9]*\.?[0-9]+)_T([0-9]*\.?[0-9]+)$", item)
        push!(out, occursin('/', item) || occursin('\\', item) || endswith(item, ".h5") ? item :
                   m !== nothing ? "data/" * dmft_basename(m.captures[1], m.captures[2]) :
                                   "data/" * dmft_basename(item, dmft_T(item)))
    end
    isempty(out) && error("Expected at least one DMFT input, got `$s`.")
    return out
end

"""
    resolve_dmft(arg) -> String

Full path of the DMFT input given by `--dmft`. Errors right away if the file
does not exist, so a typo is caught before the run starts.
"""
function resolve_dmft(arg)
    name = only(parse_dmft_inputs(arg))
    path = isabspath(name) ? name : repo_path(name)
    isfile(path) || error("DMFT reference data not found:\n  $path")
    return path
end

"""
    parse_U_ranges(s) -> Vector{Tuple{Float64,Float64,String}}

Comma-separated U values or ranges, returned as `(lo, hi, label)`.
Examples: `2.9`, `2.0:2.12`, `2.8:` (2.8 and up), `:1.0` (up to 1.0).
A single value matches within a small tolerance `U_ATOL` to allow for rounding.
`label` is the entry as typed, used in error messages.
"""
const U_ATOL = 1e-8

function parse_U_ranges(s)
    ranges = Tuple{Float64, Float64, String}[]
    for part in split(s, ',')
        item = String(strip(part))
        isempty(item) && continue
        if occursin(':', item)
            bounds = split(item, ':')
            length(bounds) == 2 || error("U range must be `Umin:Umax`, got `$item`.")
            lo_s, hi_s = strip(bounds[1]), strip(bounds[2])
            # A missing bound means no limit on that side.
            lo = isempty(lo_s) ? -Inf : parse(Float64, lo_s)
            hi = isempty(hi_s) ?  Inf : parse(Float64, hi_s)
            lo <= hi || error("U range must have Umin <= Umax, got `$item`.")
            push!(ranges, (lo, hi, item))
        else
            u = parse(Float64, item)
            push!(ranges, (u - U_ATOL, u + U_ATOL, item))
        end
    end
    return ranges
end

"True if `u` is in any of the ranges, or if no ranges are given."
in_U_ranges(u, ranges) = isempty(ranges) || any(lo <= u <= hi for (lo, hi, _) in ranges)

"""
    parse_nls(s) -> Vector{Int}

Comma-separated NL methods; each must be 1, 2 or 3.
"""
function parse_nls(s)
    nls = parse_ints(s)
    all(in(1:3), nls) || error("NL method must be 1, 2 or 3, got $(filter(!in(1:3), nls)).")
    return nls
end

"""
    parse_strategies(s) 

Comma-separated strategies, checked against the allowed values.
"""
function parse_strategies(s)
    v = parse_symbols(s)
    all(in(STRATEGIES), v) || error("strategy must be one of $(STRATEGIES), got $(filter(!in(STRATEGIES), v)).")
    return v
end

"""
    parse_schemes(s)

Comma-separated iteration schemes, checked against the allowed values.
"""
function parse_schemes(s)
    v = parse_symbols(s)
    all(in(ITERATION_SCHEMES), v) ||
        error("iteration_scheme must be one of $(ITERATION_SCHEMES), got $(filter(!in(ITERATION_SCHEMES), v)).")
    return v
end

# -----------------------------------------------------------------------------
# Starting runs from a batch script
# -----------------------------------------------------------------------------
# A batch script (e.g. run_all_dmft.jl) does no calculation itself:
# it starts a single-run script (e.g. run_hubbard_model.jl) once for each set
# of settings, each in its own Julia process.

"""
    child_args(; kwargs...) -> Vector{String}

Turn keyword arguments into command-line arguments for a run started by a batch
script: `child_args(nmax = 12, dry_run = true)` gives `["--nmax=12", "--dry-run"]`.

`true` becomes a plain flag; `false` and `nothing` are left out, so the started
run uses its own default. Underscores become dashes, since the command line only
accepts dashes.
"""
function child_args(; kwargs...)
    out = String[]
    for (k, v) in kwargs
        v === nothing && continue
        v === false  && continue
        name = "--" * replace(String(k), '_' => '-')
        v === true ? push!(out, name) : push!(out, "$name=$v")
    end
    return out
end

"""
    julia_cmd(script, args; threads, project) -> Cmd

Command to run `script` in a new Julia process. Each run gets its own process
so its memory is freed when it finishes (a loaded solver can be very large).
"""
function julia_cmd(script, args::AbstractVector{<:AbstractString};
                   threads = Threads.nthreads(), project = joinpath(REPO_ROOT, "script"))
    return `$(Base.julia_cmd()) --project=$project -t $threads $script $args`
end
