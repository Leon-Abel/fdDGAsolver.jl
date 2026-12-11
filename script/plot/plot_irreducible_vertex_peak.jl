# =============================================================================
# Peak of the density-channel 2PI vertex i_D at Ω = 0 against U, from the output
# of script/postprocess/compute_irreducible_vertex.jl.
#
# Top: the peak max_{ν,ν′} |i_D(Ω = 0, ν, ν′)| over the stored fermionic box,
# with the same for the full vertex f_D for comparison. i_D diverges where an
# eigenvalue of 1 − X f_D passes through zero (X = T · diag_ν Π_ph, see
# compute_vertex_eigenvalues.jl); those U are marked by dotted lines if
# output/irreducible_vertex/eigenvalues_density.h5 exists.
#
# Bottom: i_D at the lowest frequencies, ν = πT and ν′ = ±πT, with sign, on a
# pseudo-log axis. A divergence shows up as a jump through ±∞.
#
# Usage: julia --project=script script/plot/plot_irreducible_vertex_peak.jl
# =============================================================================

using CairoMakie
using HDF5
using MatsubaraFunctions

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

dir = joinpath(output_dir(), "irreducible_vertex")

# Every (U, T) with a stored i_D, sorted by U (the files are named after the DMFT input).
runs = sort([r for r in (parse_dmft_basename(f) for f in readdir(dir)) if r !== nothing];
            by = r -> (r.U, r.T))
U = [r.U for r in runs]

I_peak = zeros(length(U))    # max |i_D(Ω = 0)|
F_peak = zeros(length(U))    # max |f_D(Ω = 0)|
I_pp   = zeros(length(U))    # i_D(Ω = 0, πT,  πT)
I_pm   = zeros(length(U))    # i_D(Ω = 0, πT, -πT)
T      = zeros(length(U))

for (iU, r) in enumerate(runs)
    i_D, f_D = h5open(joinpath(dir, r.file), "r") do f
        load_mesh_function(f, "I_D"), load_mesh_function(f, "F_D")
    end
    mΩ, mν = meshes(i_D, Val(1)), meshes(i_D, Val(2))
    T[iU]  = temperature(mΩ)

    iΩ = findfirst(Ω -> plain_value(Ω) == 0, collect(mΩ))
    νs = plain_value.(collect(mν))
    ip = findfirst(ν -> isapprox(ν,  π * T[iU]), νs)
    im = findfirst(ν -> isapprox(ν, -π * T[iU]), νs)

    I0 = real.(i_D.data[iΩ, :, :])
    I_peak[iU] = maximum(abs, I0)
    F_peak[iU] = maximum(abs, real.(f_D.data[iΩ, :, :]))
    I_pp[iU]   = I0[ip, ip]
    I_pm[iU]   = I0[ip, im]

    loc = Tuple(argmax(abs.(I0)))
    println("U = $(r.U_str)   max|i_D| = ", round(I_peak[iU], sigdigits = 4),
            " at (ν, ν′)/πT = ", round.(Int, νs[collect(loc)] ./ (π * T[iU])))
end

# U where i_D diverges, from the eigenvalue scan.
eig_file = joinpath(dir, "eigenvalues_density.h5")
U_div = Float64[]
if isfile(eig_file)
    Uλ, λ = h5open(eig_file, "r") do f
        read(f, "U"), read(f, "λ")
    end
    U_div = sort!(zero_crossings(Uλ, λ))
    println("eigenvalue zero crossings at U = ", round.(U_div, digits = 4))
end

fig = with_theme(slide_theme(ScatterLines = (markersize = 10,))) do
    fig = Figure(size = (750, 800))
    ax1 = Axis(fig[1, 1]; AXIS..., yscale = log10, ylabel = L"\max_{\nu,\nu'} |\,\cdot\,(\Omega = 0)|")
    ax2 = Axis(fig[2, 1]; AXIS..., yscale = Makie.pseudolog10, xlabel = L"U",
               ylabel = L"i_D(\Omega = 0, \pi T, \nu')",
               yticks = ([-1e4, -1e2, 0, 1e2, 1e4], [L"-10^4", L"-10^2", L"0", L"10^2", L"10^4"]))
    linkxaxes!(ax1, ax2)
    hidexdecorations!(ax1; ticks = false, minorticks = false, grid = false)

    if !isempty(U_div)
        divergence_axis!(fig[1, 1], ax1, U_div)
        for ax in (ax1, ax2)
            vlines!(ax, U_div; color = :gray, linestyle = :dot, linewidth = 1)
        end
    end

    scatterlines!(ax1, U, I_peak; label = L"i_D")
    scatterlines!(ax1, U, F_peak; label = L"f_D", color = :gray, linestyle = :dash)
    axislegend(ax1; position = :lt, framevisible = false)

    # Break the lines at the divergences, so a pole is not drawn as a sign change.
    Ub   = vcat(U, U_div)
    perm = sortperm(Ub)
    cut(y) = vcat(y, fill(NaN, length(U_div)))[perm]

    hlines!(ax2, 0; color = :gray, linewidth = 1)
    scatterlines!(ax2, Ub[perm], cut(I_pp); label = L"\nu' = \pi T")
    scatterlines!(ax2, Ub[perm], cut(I_pm); label = L"\nu' = -\pi T")
    axislegend(ax2; position = :lb, framevisible = false)

    for ax in (ax1, ax2)
        xlims!(ax, extrema(U)...)
    end
    rowgap!(fig.layout, 1, 0)   # the two panels share the U axis
    Label(fig[0, 1], L"\mathrm{density\ 2PI\ vertex},\ T = %$(T[1])"; fontsize = 26, tellwidth = false)
    fig
end

save_figure(fig, "irreducible_vertex_peak", "irreducible_vertex_peak_density"; formats = ("svg", "png"))
