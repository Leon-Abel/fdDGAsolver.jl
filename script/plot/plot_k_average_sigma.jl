"""
plot_k_average_sigma.jl

Momentum average of the self-energy at ν₀ = πT,

    ⟨Re Σ⟩_k(iπT) = (1/N_k) Σ_k Re Σ(k, iπT),

against U/t at fixed temperature T, for every precompute cache at that T (see
postprocess/k_average_sigma.jl). N_k is the number of points of the dense
k-grid and t the nearest-neighbour hopping. At half filling particle-hole
symmetry makes ⟨Re Σ⟩_k vanish, so |⟨Re Σ⟩_k| is drawn on a log axis as a
measure of how far a run is from that symmetry.

Runs follow the PlotStyle colour code: the hue gives strategy and iteration
scheme (Anderson blue and dashed, mfRG orange and solid), the marker and line
pattern the NL method. An open marker is a run with residual norm above `resmax`. Dotted vertical lines mark the U at which the local
irreducible (2PI) vertex diverges, at T = 0.5, the one T where they are known.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_k_average_sigma.jl --resmax=1e-6
"""

using CairoMakie
using Printf

include(joinpath(@__DIR__, "..", "postprocess", "k_average_sigma.jl"))   # k_average_sigma, ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot the k-average of Re Σ(k, iπT) against U/t at fixed T." begin
    "largest residual norm counted as converged (larger: open marker)"
    resmax = 1e-4
    "temperature of the U scan"
    T      = 0.5
end

rows = filter(r -> isapprox(r.T, T) && r.strategy !== nothing && r.iteration_scheme !== nothing,
              k_average_sigma())
isempty(rows) && error("No precompute cache at T = $T in\n  $(postprocess_dir())")
# One group per run (strategy, scheme, NL), styled and labelled by PlotStyle.
groups   = sort!(unique((r.strategy, r.iteration_scheme, r.NL) for r in rows); by = string)
schemes  = unique(g[2] for g in groups)
nls      = unique(g[3] for g in groups)
label(g) = curve_label(g...; schemes, nls)
t          = dmft_hopping(first(rows).U_str, first(rows).T_str)    # unit of U and T

fig = with_theme(theme_latexfonts(); fontsize = 20) do
    fig = Figure(size = (800, 600))
    ax  = Axis(fig[1, 1]; AXIS..., yscale = log10, xlabel = L"U/t",
               ylabel = L"|\langle \mathrm{Re}\,\Sigma \rangle_k(i\pi T)|",
               title  = L"T/t = %$(round(T / t; digits = 4))")
    show_div = divergence_lines!(ax, T, t) !== nothing      # first, under the data

    for g in groups
        sel  = sort!(filter(r -> (r.strategy, r.iteration_scheme, r.NL) == g, rows); by = r -> r.U)
        xs   = [r.U / t for r in sel]
        ys   = [max(abs(r.avg0), 1e-20) for r in sel]       # an exact zero would leave the log axis
        conv = [r.residual <= resmax for r in sel]
        c, m, ls = curve_style(g...)
        #lines!(ax, xs, ys; color = c, linestyle = ls, linewidth = 1.5)
        scatter!(ax, xs[conv], ys[conv]; color = c, marker = m, markersize = 13)
        scatter!(ax, xs[.!conv], ys[.!conv]; color = :white, strokecolor = c, strokewidth = 2,
                 marker = m, markersize = 13)
    end

    # One legend entry per group, plus the meaning of the open marker and the lines.
    elems  = Any[let (c, m, ls) = curve_style(g...)
                     [LineElement(color = c, linestyle = ls, linewidth = 1.5),
                      MarkerElement(color = c, marker = m, markersize = 13)]
                 end for g in groups]
    labels = label.(groups)
    push!(elems, MarkerElement(color = :white, strokecolor = :gray30, strokewidth = 2, marker = :circle, markersize = 13))
    push!(labels, @sprintf("unconverged (residual > %.0e)", resmax))
    if show_div
        push!(elems, LineElement(color = :black, linestyle = :dot, linewidth = 1.5))
        push!(labels, "local 2PI vertex divergence")
    end
    axislegend(ax, elems, labels; position = :rb, framevisible = false)
    fig
end

save_figure(fig, "k_average_sigma", @sprintf("k_average_sigma_vs_U_T%s_res%.0e", T, resmax))
