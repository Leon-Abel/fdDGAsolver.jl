# =============================================================================
# Nearest-neighbour spin correlator S10 = ⟨S₀ᶻ S_(1,0)ᶻ⟩ vs βJ for the
# temperature scan at U = 5.0: DMFT (data/dmft_U5.0_T<T>.h5, from
# compute_equal_time_correlators.jl) and fdPA (pDΓA, from
# compute_equal_time_correlators_fdpa.jl). The fdPA points are left out if
# output/equal_time/equal_time_fdpa.h5 does not exist. Open fdPA markers are
# runs whose solver did not reach its tolerance.
#
# J = 4 t1² / U is the Heisenberg exchange, t1 the nearest-neighbour hopping
# and β = 1/T. The high-temperature series of the Heisenberg model (J ≪ T ≪ U)
# is
#   S10 = -βJ/16 - (βJ)²/64 + O((βJ)³).
# DMFT has the first term but no (βJ)² term, which needs a nonlocal vertex.
# Black dashed: -βJ/16. Green dashed: -βJ/16 - (βJ)²/64. Both are shifted by
# J/(16U), the next order in T/U of the finite-βU curve. Grey: order t1² at
# finite βU, i.e. without assuming T ≪ U. Purple: orders t1² + t1⁴ at finite βU;
# for T ≪ U its t1⁴ term reduces to -(βJ)²/64.
#
# With `difference` the figure shows instead
#   Δ = S10(fdPA) - S10(DMFT)
# at the temperatures both have. Both contain the order-t1² result, so the
# finite-βU factor and the J/(16U) shift cancel, and Δ ≈ -(βJ)²/64 (dashed).
#
# Usage: julia --project=script script/plot/plot_equal_time_vs_betaJ.jl [--difference]
# =============================================================================

using CairoMakie
using HDF5

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot the nearest-neighbour spin correlator against βJ." begin
    "interaction strength of the temperature scan"
    U_scan         = 5.0
    "plot Δ = S10(fdPA) − S10(DMFT) instead of S10"
    difference     = false
    "hover tooltips with the plotted values"
    data_inspector = true
end

f = h5open(joinpath(output_dir(), "equal_time", "equal_time_dmft.h5"))
heis  = read(f, "U") .== U_scan
T     = read(f, "T")[heis]
βJ    = read(f, "βJ")[heis]
S10   = read(f, "SzSz_10")[heis]
U, t1 = read(f, "U")[heis][1], read(f, "t1")[heis][1]
close(f)

order = sortperm(βJ)

fdpa_file = joinpath(output_dir(), "equal_time", "equal_time_fdpa.h5")
fdpa = isfile(fdpa_file) ? h5open(fdpa_file) do f
    sel = read(f, "U") .== U_scan
    (; T = read(f, "T")[sel], βJ = read(f, "βJ")[sel], S10 = read(f, "SzSz_10")[sel],
       converged = read(f, "converged")[sel] .== 1)
end : nothing
if fdpa === nothing
    difference && error("`difference` needs the fdPA results at\n  $fdpa_file")
    println("No fdPA results at\n  $fdpa_file\nPlotting DMFT only.")
end

# Coefficients of the expansion around the atomic limit at half filling,
#   S10 = (t1/U)² c2(βU) + (t1/U)⁴ c4(βU) + O(t1⁶),
# with x = βU. c2 comes from the two-hop exchange on the bond (0, 1); c4 is the
# sum of the dimer, six trimer and two plaquette contributions of all four-hop
# paths through that bond.
c2(x) = -(x - 1 + exp(-x)) / (4 * (1 + exp(-x / 2))^2)

function c4(x)
    ( -12x^2 + 180x - 144
      + exp(-x/2) * (x^4 + 52x^3 - 132x^2 + 264x - 312)
      - exp(-x)   * (x^4 + 44x^3 + 144x^2 - 96x + 24)
      + exp(-3x/2) * (24x^2 + 48x + 312)
      + exp(-2x)   * (36x + 168) ) / (48 * (1 + exp(-x/2))^4)
end

# fdPA points, filled where the solver converged and open where it did not
function scatter_fdpa!(ax, x, y, converged)
    c, nc = converged, .!converged
    color = Makie.wong_colors()[2]
    scatter!(ax, x[c], y[c]; marker = :diamond, markersize = 12, color, label = "pDΓA")
    any(nc) && scatter!(ax, x[nc], y[nc]; marker = :diamond, markersize = 12,
                        color = :transparent, strokecolor = color, strokewidth = 1.5,
                        label = "pDΓA, not converged")
end

fig, name = with_theme(theme_latexfonts(); fontsize = 24) do
    fig = Figure(size = (1100, 500))
    # Legend to the right of the axis: seven entries cover the data wherever they sit inside it
    legend_kw = (labelsize = 18, framevisible = false, rowgap = 2, patchsize = (25, 15))
    axis_kw   = (AXIS..., xlabel = L"\beta J = 4 t_1^2 / (U T)", title = L"U = %$U,\ t_1 = %$t1")

    if difference
        # fdPA rows with a DMFT result at the same T
        i_dmft = [findfirst(==(Tf), T) for Tf in fdpa.T]
        both   = i_dmft .!== nothing
        x      = fdpa.βJ[both]
        Δ      = fdpa.S10[both] .- S10[Int.(i_dmft[both])]
        println("T, βJ, Δ, -(βJ)²/64:")
        foreach(i -> println("  ", fdpa.T[both][i], "  ", x[i], "  ", Δ[i], "  ", -x[i]^2 / 64), eachindex(x))

        ax = Axis(fig[1, 1]; axis_kw...,
                  ylabel = L"\Delta = S_{10}^\mathrm{pD\Gamma A} - S_{10}^\mathrm{DMFT}")
        hlines!(ax, 0; color = :gray70, linewidth = 1)
        scatter_fdpa!(ax, x, Δ, fdpa.converged[both])
        xs = range(0, maximum(x); length = 200)
        lines!(ax, xs, -xs .^ 2 ./ 64; linewidth = 2, linestyle = :dash, color = Makie.wong_colors()[3],
               label = L"-(\beta J)^2/64")
        Legend(fig[1, 2], ax; legend_kw...)
        return fig, "spin_correlator_nn_difference_vs_betaJ"
    end

    ax = Axis(fig[1, 1]; axis_kw..., ylabel = L"\langle S_0^z S_{(1,0)}^z \rangle")
    scatter!(ax, βJ[order], S10[order]; markersize = 12, label = "DMFT")
    fdpa === nothing || scatter_fdpa!(ax, fdpa.βJ, fdpa.S10, fdpa.converged)

    # Expansion in t1 around the atomic limit, at finite βU = βJ U² / (4 t1²):
    #   order t1²: -(βJ/16) [1 - (1 - e^{-βU}) / (βU)] / (1 + e^{-βU/2})²  →  -βJ/16
    #   order t1⁴: (t1/U)⁴ c4(βU)  →  -(βJ)²/64 + O(βJ t1²/U²)
    # for βU → ∞.
    x     = range(0, maximum(βJ); length = 200)[2:end]
    βU    = x .* U^2 ./ (4t1^2)
    shift = 4t1^2 / (16U^2)   # J/(16U)
    lines!(ax, x, -x ./ 16 .+ shift; linewidth = 2, linestyle = :dash, color = :black,
           label = L"-\beta J/16 + J/16U")
    lines!(ax, x, -x ./ 16 .- x .^ 2 ./ 64 .+ shift; linewidth = 2, linestyle = :dash,
           color = Makie.wong_colors()[3], label = L"-\beta J/16 - (\beta J)^2/64 + J/16U")
    S10_t2 = (t1 / U)^2 .* c2.(βU)
    lines!(ax, x, S10_t2; linewidth = 2, color = :gray50, label = L"\mathcal{O}(t_1^2),\ \mathrm{finite}\ \beta U")
    lines!(ax, x, S10_t2 .+ (t1 / U)^4 .* c4.(βU); linewidth = 2, color = Makie.wong_colors()[4],
           label = L"\mathcal{O}(t_1^4),\ \mathrm{finite}\ \beta U")
    Legend(fig[1, 2], ax; legend_kw...)
    return fig, "spin_correlator_nn_vs_betaJ"
end

save_figure(fig, "equal_time", name; data_inspector)
