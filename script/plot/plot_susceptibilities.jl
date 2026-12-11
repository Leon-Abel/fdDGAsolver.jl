"""
plot_susceptibilities.jl

Density and magnetic susceptibilities χ_D(T) and χ_M(T) of the Anderson impurity
model against temperature T, from the scans of
script/run/calculate_susceptibilities.jl: PA, fd-DΓA(HA) and the atomic limit
(HA), with digitized NRG data as the reference. χ_D is the main panel, χ_M the
inset. The comparison is the point of the figure, so all three scans must exist.

The input paths are relative to the repo root. Their defaults are
`chi_scan_path` at the producer's default box, the rule both scripts use for the
file names.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_susceptibilities.jl --fd=output/susceptibilities/Chi_fd_48_1.0_2.0_41.h5
"""

using HDF5
using CairoMakie
using Printf

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

# The box calculate_susceptibilities.jl scans by default: (nmax, T_lo, T_hi, nT).
const SCAN_BOX = (48, 1.0, 2.0, 41)

@options "Plot χ_D(T) and χ_M(T) from the saved susceptibility scans." begin
    "PA input, relative to the repo root"
    sc = chi_scan_path(:sc, SCAN_BOX...)
    "pDΓA input, relative to the repo root"
    fd = chi_scan_path(:fd, SCAN_BOX...)
    "atomic-limit input, relative to the repo root"
    HA = chi_scan_path(:HA, SCAN_BOX...)
end

resolve(p) = isabspath(p) ? p : repo_path(p)

# NRG reference, digitized. χ_D and χ_M were read off at slightly different T.
const NRG_D = (T = [1.0483466045764112, 1.5322254472458896, 2.0161042899153676,
                    2.9838448993873428, 3.951585508859316],
               χ = [0.04238998215808115, 0.04782324195575556, 0.048834430508802304,
                    0.04524003093771149, 0.040075718291043005])
const NRG_M = (T = [1.067347560731358, 1.5480902420879996,
                    2.028937470602603, 2.990422833315886, 3.9520127431871295],
               χ = [0.37984341637010666, 0.24745907473309592,
                    0.1796697508896795, 0.11264056939501776, 0.08048398576512461])

"""
    load_data(o = options()) -> NamedTuple

The three scans, as (T, χD, χM) each.
"""
function load_data(o = options())
    files = Dict(:sc => resolve(o.sc), :fd => resolve(o.fd), :HA => resolve(o.HA))

    # The producer can be told to skip a method, so a missing input is an ordinary
    # outcome: say which one, and what makes it.
    for tag in (:sc, :fd, :HA)
        isfile(files[tag]) && continue
        error("""
              No $(tag) susceptibility scan at
                $(files[tag])
              Produce it with
                julia --project=script -t <nthreads> script/run/calculate_susceptibilities.jl
              (that script writes all three unless told otherwise with --no-$(tag)), or point
              --$(tag) at an existing file.""")
    end

    function read_scan(tag)
        println("Reading: $(files[tag])")
        return (T  = h5read(files[tag], "T_values"),
                χD = h5read(files[tag], "chiD_$tag"),
                χM = h5read(files[tag], "chiM_$tag"))
    end

    # The figure is named after the pDΓA input.
    return (; sc = read_scan(:sc), fd = read_scan(:fd), HA = read_scan(:HA),
              name = replace(basename(files[:fd]), ".h5" => ""))
end

"""
    plot_data(d) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d)
    (; sc, fd, HA) = d
    T_c = 1.58

    fig = with_theme(slide_theme(VLines = (linewidth = 2,))) do
        fig = Figure(size = (700, 500))

        # Main panel: χ_D. The title is long, so it stays below the theme's size.
        ax = Axis(fig[1, 1]; AXIS...,
            xlabel = L"T", ylabel = L"\chi_D",
            title  = L"$U = 5.75$, $V=2$, $D = 10$, $\text{half-filling}$",
            limits = (0.95, 4.05, 0.034, 0.066),
            xticks = ([1, 1.58, 2, 3, 4], ["1", L"T_c", "2", "3", "4"]),
            yticks = 0.035:0.010:0.065)
        vlines!(ax, [T_c]; color = :gray)
        lines!(ax, HA.T, HA.χD; color = :black, linestyle = :dash, label = "HA")
        scatterlines!(ax, sc.T, sc.χD; label = "PA", marker = :rect)
        scatterlines!(ax, fd.T, fd.χD; label = "fd-DΓA(HA)", marker = :circle)
        scatterlines!(ax, NRG_D.T, NRG_D.χ; label = "NRG", marker = :diamond)
        axislegend(ax; position = :cb, framevisible = false, rowgap = 6, padding = (8, 8, 8, 8))

        # Inset: χ_M, with sizes scaled down from the theme.
        inset = Axis(fig[1, 1];
            width = Relative(0.4), height = Relative(0.4), halign = 0.95, valign = 0.95,
            xlabel = L"T", ylabel = L"\chi_M", xlabelsize = 22, ylabelsize = 22,
            xticklabelsize = 18, yticklabelsize = 18,
            limits = (0.95, 4.05, 0.075, 0.425))
        small = (linewidth = 2, markersize = 8)
        vlines!(inset, [T_c]; color = :gray, linewidth = 1.5)
        lines!(inset, HA.T, HA.χM; color = :black, linewidth = 2, linestyle = :dash)
        scatterlines!(inset, sc.T, sc.χM; small..., marker = :rect)
        scatterlines!(inset, fd.T, fd.χM; small..., marker = :circle)
        scatterlines!(inset, NRG_M.T, NRG_M.χ; small..., marker = :diamond)
        Makie.translate!(inset.blockscene, 0, 0, 150)     # in front of the main panel
        fig
    end

    save_figure(fig, "susceptibilities", d.name)
    return fig
end

# In the REPL, `plot_data(data)` redraws without reading any file.
data = load_data()
fig  = plot_data(data)
