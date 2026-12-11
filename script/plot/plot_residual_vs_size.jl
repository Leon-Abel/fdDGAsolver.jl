"""
plot_residual_vs_size.jl

Convergence diagnostic: the final parquet residual norm ‖ΔS‖_∞ against the
system size (nmax, nq), with one curve per interaction U/t and one panel per run
(strategy × iteration scheme), on a common log axis. nmax is the half-box size
of the vertex frequency grids and nq the linear size of its k-grid.

It shows whether a solve that fails at large U is limited by the box: a curve
falling to the right means a larger box helps, a flat one means the box is not
the limit. Runs above the dashed `tol` line hit `maxiter` without reaching the
solver's tolerance. Each marker is annotated with the run's iteration count.

The curves differ by hue only; the palette holds seven hues and then repeats,
so name a handful of U rather than many. Only convergence metadata is read
(from a precompute cache, or else from the saved solver), never vertex data, so
nothing here is slow.

`Us` is "all", "default" (a spread across the weak, critical and strong
regimes) or U values as spelled in the file names. `sizes` is "all" or a list
"nmax:nq,nmax:nq,…"; "all" drops sizes that carry fewer than 2 of the selected
U. NL1 is the default since it is the only method run at every box size.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_residual_vs_size.jl --Us=0.5,2.089,2.876 --sizes=12:6,14:8,18:12
"""

using HDF5
using CairoMakie
using LaTeXStrings
using Printf

# Reads metadata only, so it stays clear of fdDGAsolver (and MPI).
@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot the solver residual against vertex box size." begin
    "NL method: 1 = K23 s-wave, 2 = K3 s-wave, 3 = full q"
    NL         = 1, in(1:3)
    "\"all\", \"default\" (a 6-U spread across the regimes), or U values as spelled in the file names"
    Us         = "default"
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG; one panel per (strategy, scheme)"
    schemes    = "anderson,mfRG"
    "\"all\", or an explicit list \"nmax:nq,nmax:nq,…\""
    sizes      = "all"
    "solver stopping tolerance, drawn as the reference line"
    tol        = 1.0e-8
end

# One panel per (strategy, iteration scheme), named by the tag the file names carry.
run_tag(strategy, scheme) = "$(ALGO_FAMILY[strategy])_$(scheme)"

const SCHEME_LABEL = Dict(:anderson => "Anderson", :mfRG => "mfRG preconditioning")

# Two U well inside the convergent regime, one just below the wall, two in the
# critical window around the detQMC benchmark (U/t = 8.356), one deep beyond it.
const DEFAULT_US = ["0.5", "1.2", "1.8", "2.04", "2.089", "2.876"]

"""
    scan_residuals(NL) -> (residuals, iterations)

Final residual and iteration count of every run on NL method `NL`, keyed by
(run tag, U, (nmax, nq)). Both cache files and saved solvers carry them; the
cache wins when both exist (it holds a copy of its solver's).
"""
function scan_residuals(NL)
    res   = Dict{Tuple{String, String, Tuple{Int, Int}}, Float64}()
    iters = Dict{Tuple{String, String, Tuple{Int, Int}}, Int}()
    for dir in (postprocess_dir(), solver_dir())
        isdir(dir) || continue
        for f in readdir(dir)
            r = parse_run_basename(f)
            r === nothing && continue
            r.NL == NL || continue
            (r.strategy === nothing || r.iteration_scheme === nothing) && continue
            key = (run_tag(r.strategy, r.iteration_scheme), r.U_str, (r.nmax, r.nq))
            haskey(res, key) && continue
            try
                conv = load_convergence(joinpath(dir, f))
                res[key]   = conv.residual_norm
                iters[key] = conv.iterations
            catch err
                @warn "Could not read the residual from $f; skipping it." exception = err
            end
        end
    end
    return res, iters
end

"""
    load_data(o = options()) -> NamedTuple

The residuals, and the U and system sizes to draw. The tolerance only draws the
reference line, so `plot_data` takes it and can change it without a rescan.
"""
function load_data(o = options())
    (; NL, strategies, schemes) = o
    strats_sel  = parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)
    runs_sel    = [(s, i) for s in strats_sel for i in schemes_sel]
    algos       = [run_tag(s, i) for (s, i) in runs_sel]

    # A panel title names only what differs between the panels; what they share
    # goes in the figure title (`common_tag`).
    one_strategy = length(strats_sel) == 1 && length(schemes_sel) > 1
    algo_label = Dict(run_tag(s, i) =>
            (one_strategy             ? SCHEME_LABEL[i] :
             length(schemes_sel) == 1 ? strategy_label(s) : "$(strategy_label(s)), $(SCHEME_LABEL[i])")
            for (s, i) in runs_sel)
    common_tag = one_strategy             ? strategy_label(only(strats_sel)) :
                 length(schemes_sel) == 1 ? SCHEME_LABEL[only(schemes_sel)] : nothing

    residuals, iterations = scan_residuals(NL)
    isempty(residuals) && error("No NL$(NL) runs with recorded residuals found in\n  $(output_dir())")

    # The U to draw.
    all_U = Set(k[2] for k in keys(residuals) if k[1] in algos)
    Us = if o.Us == "all"
        sort!(collect(all_U); by = u -> parse(Float64, u))
    else
        want = o.Us == "default" ? DEFAULT_US : [String(strip(u)) for u in split(o.Us, ",") if !isempty(strip(u))]
        for u in setdiff(want, all_U)
            @warn "No NL$(NL) run at U=$u for the selected algorithm(s); skipping it."
        end
        sort!(filter(in(all_U), want); by = u -> parse(Float64, u))
    end
    isempty(Us) && error("None of the requested U has NL$(NL) data.")
    length(Us) > 7 &&
        @warn "$(length(Us)) U selected; the palette holds 7 hues and then repeats. Consider naming fewer."

    mp = dmft_model_params(Us)
    t  = mp === nothing ? 0.25 : abs(mp.t1)          # unit of U and T
    T  = mp === nothing ? nothing : mp.T

    # The sizes to draw, among those with data for the selected runs and U.
    Uset        = Set(Us)
    found_sizes = sort!(unique(k[3] for k in keys(residuals) if k[1] in algos && k[2] in Uset))
    n_at(s)     = count(u -> any(haskey(residuals, (a, u, s)) for a in algos), Us)
    sizes = if o.sizes == "all"
        for s in filter(s -> n_at(s) < 2, found_sizes)
            @warn "Fewer than 2 selected U at nmax=$(s[1]), nq=$(s[2]); dropping it (name it in `sizes` to force it in)."
        end
        filter(s -> n_at(s) >= 2, found_sizes)
    else
        want = Tuple{Int, Int}[]
        for tok in split(o.sizes, ",")
            isempty(strip(tok)) && continue
            parts = split(strip(tok), ":")
            length(parts) == 2 || error("Bad size \"$tok\": expected nmax:nq (e.g. 10:4).")
            push!(want, (parse(Int, parts[1]), parse(Int, parts[2])))
        end
        for s in setdiff(want, found_sizes)
            @warn "No NL$(NL) data at nmax=$(s[1]), nq=$(s[2]) for the selection; skipping it."
        end
        filter(in(found_sizes), want)
    end
    isempty(sizes) && error("None of the requested system sizes has data.")

    return (; residuals, iterations, Us, sizes, algos, algo_label, common_tag, NL,
              nl_name = NL_NAME[NL], t, T, tol = o.tol)
end

# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

# One hue per U, by position, so every panel gives a U the same hue.
U_colors(n) = [Makie.wong_colors()[mod1(i, 7)] for i in 1:n]

"""
Ticks on every second decade, on even exponents (… 10², 10⁰, 10⁻² …), so the
same decades are named whatever the data range; every decade if no even one fits.
"""
function decade_ticks(lo, hi)
    decades = ceil(Int, log10(lo)):floor(Int, log10(hi))
    es = filter(iseven, decades)
    isempty(es) && (es = collect(decades))
    return (10.0 .^ es, [L"10^{%$e}" for e in es])
end

"""
    spread_labels(ys, gap) -> Vector

Positions for labels wanted at `ys` such that no two are closer than `gap`.
Overlapping labels merge into evenly spaced blocks centred where they were
wanted, so each label moves only as far as needed to clear its neighbours.
"""
function spread_labels(ys, gap)
    blocks = [[k] for k in sortperm(ys)]
    centre(b) = sum(ys[b]) / length(b)
    lo(b) = centre(b) - gap * (length(b) - 1) / 2
    hi(b) = centre(b) + gap * (length(b) - 1) / 2
    merged = true
    while merged
        merged = false
        for k in 1:length(blocks) - 1
            if hi(blocks[k]) + gap > lo(blocks[k + 1])
                blocks[k] = vcat(blocks[k], blocks[k + 1])
                deleteat!(blocks, k + 1)
                merged = true
                break
            end
        end
    end
    out = similar(ys, Float64)
    for b in blocks, (n, k) in enumerate(b)
        out[k] = lo(b) + gap * (n - 1)
    end
    return out
end

"""
    rowfirst(idx, nbanks)

Legend entries reordered so that a horizontal legend, which fills its banks
column by column, reads row by row.
"""
function rowfirst(idx, nbanks)
    n = length(idx)
    nbanks <= 1 && return idx
    ncols = cld(n, nbanks)
    perm  = [(mod1(k, nbanks) - 1) * ncols + cld(k, nbanks) for k in 1:n]
    all(p -> 1 <= p <= n, perm) || return idx
    return idx[perm]
end

"Print the residual table the figure draws, so the figure is never the only record."
function report(d, tol)
    (; residuals, iterations, Us, sizes, algos, t) = d
    println("NL$(d.NL) ($(d.nl_name)),  algorithms: ", join((d.algo_label[a] for a in algos), " + "))
    println("System sizes: ", join(["(nmax=$(s[1]), nq=$(s[2]))" for s in sizes], ", "))
    println("U/t: ", join([string(round(parse(Float64, u) / t, digits = 3)) for u in Us], ", "))
    @printf "Reference tolerance: %.1e\n\n" tol
    for a in algos
        println("  $(d.algo_label[a]) ($a):")
        for u in Us
            cells = String[]
            for s in sizes
                r = get(residuals, (a, u, s), nothing)
                push!(cells, r === nothing ? @sprintf("%18s", "-") :
                    @sprintf("%18s", @sprintf("%.2e%s (%d)", r, r <= tol ? " " : "*", iterations[(a, u, s)])))
            end
            @printf("    U/t=%-7.3f%s\n", parse(Float64, u) / t, join(cells))
        end
    end
    println("\n  (* = residual above tol, i.e. the run stopped at maxiter;  (n) = iterations)\n")
end

"""
    plot_data(d; tol = d.tol) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d; tol = d.tol)
    (; residuals, iterations, Us, sizes, algos, t) = d
    report(d, tol)

    # The sizes are (nmax, nq) pairs with no single scalar measure, so they sit at
    # 1, 2, 3, … and are labelled.
    xs   = 1:length(sizes)
    cols = U_colors(length(Us))
    Uset = Set(Us)
    e    = round(Int, log10(tol))
    tol_tex = isapprox(tol, 10.0^e; rtol = 1e-12) ? "10^{$e}" : @sprintf("%.1e", tol)

    fig = with_theme(slide_theme()) do
        fig = Figure(size = (640 * length(algos) + 60, 760))

        # One y range for all panels, half a decade beyond the data and the tol line.
        allres = [r for ((a, u, s), r) in residuals if a in algos && u in Uset && s in sizes]
        ylo = 10.0^(floor(log10(min(minimum(allres), tol))) - 0.5)
        yhi = 10.0^(ceil(log10(max(maximum(allres), tol))) + 0.5)
        # Smallest gap between iteration labels, in decades: one 15 pt line plus a
        # pixel, over the ~490 pt height of the axis.
        label_gap = 16 / 490 * log10(yhi / ylo)

        axis_kw = (AXIS..., yscale = log10, yticks = decade_ticks(ylo, yhi),
                   xticks = (collect(xs), [L"(%$(s[1]),\, %$(s[2]))" for s in sizes]))

        # Legend entries come from the first panel, to be reordered (`rowfirst`).
        leg_plots  = Any[]
        leg_labels = LaTeXString[]

        for (j, a) in enumerate(algos)
            ax = Axis(fig[2, j]; axis_kw...,
                title  = L"\text{%$(d.algo_label[a])}",
                xlabel = L"\text{system size } (n_\mathrm{max},\, n_q)",
                ylabel = j == 1 ? L"\text{residual } \|\Delta S\|_\infty" : "")
            xlims!(ax, 0.5, length(sizes) + 0.5)
            ylims!(ax, ylo, yhi)
            j > 1 && hideydecorations!(ax; grid = false, minorgrid = false, ticks = false, minorticks = false)

            # Above tol: runs that hit maxiter. Kept faint so the curves dominate.
            band!(ax, [0.5, length(sizes) + 0.5], fill(tol, 2), fill(yhi, 2); color = (:gray, 0.10))
            hlines!(ax, [tol]; color = :gray, linestyle = :dash, linewidth = 2)

            for (i, u) in enumerate(Us)
                pts = [(x, residuals[(a, u, s)]) for (x, s) in zip(xs, sizes) if haskey(residuals, (a, u, s))]
                isempty(pts) && continue
                lab = L"%$(round(parse(Float64, u) / t, digits = 3))"
                p   = scatterlines!(ax, first.(pts), last.(pts); label = lab, color = cols[i])
                j == 1 && (push!(leg_plots, p); push!(leg_labels, lab))
            end

            # Iteration counts right of each marker, in the curve's hue, spread apart
            # where markers crowd. CairoMakie strokes text over its fill, so the white
            # outline that keeps them legible over a curve is a separate layer below.
            for (x, s) in zip(xs, sizes)
                idx = [i for (i, u) in enumerate(Us) if haskey(residuals, (a, u, s))]
                isempty(idx) && continue
                ly  = spread_labels([log10(residuals[(a, Us[i], s)]) for i in idx], label_gap)
                kw  = (text = [string(iterations[(a, Us[i], s)]) for i in idx],
                       align = (:left, :center), offset = (8, 0), fontsize = 15)
                text!(ax, fill(x, length(idx)), 10.0 .^ ly; kw..., color = :white, strokecolor = :white, strokewidth = 6)
                text!(ax, fill(x, length(idx)), 10.0 .^ ly; kw..., color = cols[idx])
            end

            # The band is named once, in the top-left corner of the first panel.
            j == 1 && text!(ax, 0.015, 0.985; space = :relative,
                text = L"\text{not converged } (\|\Delta S\|_\infty > %$(tol_tex))",
                align = (:left, :top), color = :gray, fontsize = 18)
        end

        # Two title lines: on one the title is wider than a panel. The hyphen in the NL
        # name is U+2010, since MathTeXEngine sets an ASCII "-" as a minus even in \text.
        Tt     = d.T === nothing ? nothing : round(d.T / t, digits = 4)
        nl_tex = replace(d.nl_name, "-" => "‐")
        d.common_tag === nothing || (nl_tex = "$(d.common_tag), $(nl_tex)")
        title  = fig[0, :] = GridLayout()
        Label(title[1, 1], L"\text{Parquet residual vs. system size}"; fontsize = 26, tellwidth = false)
        Label(title[2, 1], Tt === nothing ? L"\text{PHS, %$(nl_tex)}" : L"$T/t=%$(Tt)$, $\text{PHS, %$(nl_tex)}$";
              fontsize = 22, tellwidth = false)
        rowgap!(title, 4)

        nbanks = length(leg_plots) > 4 ? 2 : 1
        order  = rowfirst(collect(eachindex(leg_plots)), nbanks)
        Legend(fig[1, :], leg_plots[order], leg_labels[order], L"U/t";
            orientation = :horizontal, framevisible = false, titleposition = :left,
            tellheight = true, tellwidth = false, nbanks)
        fig
    end

    name = figure_name("residual_vs_size", "NL$(d.NL)", join(algos, "-"),
                       join(["$(s[1])-$(s[2])" for s in sizes], "_"),
                       "U" * join([replace(u, "." => "p") for u in Us], "-"))
    save_figure(fig, "residual_vs_size", name)
    return fig
end

# In the REPL, `plot_data(data; tol = 1e-6)` redraws without reading any file.
data = load_data()
fig  = plot_data(data)
