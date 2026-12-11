# =============================================================================
# The three smallest eigenvalues λ of 1 − X f_D at Ω = 0 against U, from the
# output of script/postprocess/compute_vertex_eigenvalues.jl. f_D is the
# density-channel full vertex and X = T · diag_ν Π_ph the particle-hole bubble.
#
# The density-channel 2PI vertex i_D diverges where an eigenvalue passes through
# zero. Those U are marked by dotted lines and labelled on the top axis.
#
# Usage: julia --project=script script/plot/plot_vertex_eigenvalues.jl
# =============================================================================

using CairoMakie
using HDF5

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

U, T, λ = h5open(joinpath(output_dir(), "irreducible_vertex", "eigenvalues_density.h5"), "r") do f
    read(f, "U"), read(f, "T"), read(f, "λ")
end
λ     = λ[:, 1:min(3, size(λ, 2))]
U_div = zero_crossings(U, λ)
println("zero crossings at U = ", round.(U_div, digits = 4))

fig = with_theme(slide_theme()) do
    fig = Figure(size = (700, 500))
    ax  = Axis(fig[1, 1]; AXIS..., xlabel = L"U", ylabel = L"\lambda")
    tightlimits!(ax, Left(), Right())
    top = divergence_axis!(fig[1, 1], ax, U_div)
    tightlimits!(top, Left(), Right())

    hlines!(ax, 0; color = :gray, linewidth = 1)
    vlines!(ax, U_div; color = :gray, linestyle = :dot, linewidth = 1)
    for j in axes(λ, 2)
        scatterlines!(ax, U, λ[:, j]; label = L"\lambda_{%$j}")
    end

    axislegend(ax; position = :lb, framevisible = false)
    Label(fig[0, 1], L"\mathrm{eig}(1 - X f_D),\ \Omega = 0,\ T = %$(T[1])"; fontsize = 26, tellwidth = false)
    fig
end

save_figure(fig, "vertex_eigenvalues", "vertex_eigenvalues_density")
