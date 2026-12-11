"""
    PlotStyle

Figure conventions shared by the scripts in `script/plot/`: theme, axes, the
colour code of the solver runs, the DMFT and detQMC overlays, and saving. Load
it after `ScriptCommon`:

    @isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
    using .PlotStyle

It loads CairoMakie (to write files) and GLMakie (for the interactive
windows), so it is kept out of `ScriptCommon`, which batch scripts load without
any plotting.
"""
module PlotStyle

using CairoMakie
import GLMakie
using Printf
using ..ScriptCommon: figures_dir, ALGO_FAMILY

export slide_theme, AXIS, scaled_axis, figure_title!, top_legend!
export ALGO_NAME, SCHEME_NAME, NL_NAME, NL_MARKER, curve_style, curve_label, curve
export draw_dmft!, draw_qmc!, magnitude
export save_figure, show_figure, figure_name, strategies_tag, schemes_tag, nls_tag, resmax_tag,
       U_range_tag, q_tag
export U_DIVERGENCES_T05, divergence_lines!, divergence_axis!

# -----------------------------------------------------------------------------
# Theme and axes
# -----------------------------------------------------------------------------

"""
    slide_theme(; kw...) -> Theme

LaTeX fonts, with font, line and marker sizes for a figure projected on a
presentation slide. Keywords add to or override it, attribute by attribute:

    with_theme(slide_theme(HLines = (linewidth = 2,))) do … end
"""
function slide_theme(; kw...)
    base = Theme(
        fontsize     = 22,
        Axis         = (titlesize = 26, xlabelsize = 26, ylabelsize = 26,
                        xticklabelsize = 22, yticklabelsize = 22),
        Legend       = (labelsize = 20,),
        Lines        = (linewidth = 3,),
        ScatterLines = (linewidth = 3, markersize = 12),
    )
    return merge(Theme(; kw...), base, theme_latexfonts())   # earlier wins
end

"Axis attributes of every panel: ticks on all four sides, pointing inwards."
const AXIS = (xticksmirrored = true, xtickalign = 1.0, yticksmirrored = true, ytickalign = 1.0)

"""
    magnitude(series...) -> Int

Decimal exponent of the largest |value| in all `series` (0 if they all vanish).
A panel draws its data divided by 10^mag, so the tick labels read as small
numbers, and states the factor with [`scaled_axis`](@ref).
"""
function magnitude(series...)
    vmax = maximum((maximum(abs, s; init = 0.0) for s in series); init = 0.0)
    return vmax > 0 ? floor(Int, log10(vmax)) : 0
end

"""
    scaled_axis(fig, row, col, mag; kw...) -> Axis

Axis at `fig[row, col]` whose data the caller divides by 10^mag, with the
factor "×10^mag" written above its frame. It goes above the frame rather than in
the top-left corner, where it would collide with the topmost y tick label.
Keywords go to `Axis`, on top of [`AXIS`](@ref).
"""
function scaled_axis(fig, row, col, mag; kw...)
    ax = Axis(fig[row, col]; AXIS..., kw...)
    Label(fig[row, col, Top()], L"\times 10^{%$mag}"; halign = :left, padding = (0, 0, 4, 0))
    return ax
end

"""
    figure_title!(fig, text; fontsize = 26)

Title across the top of the figure, in row 0. Write an `L"…"` title on one
source line: a line break inside it becomes visible space in the rendered title.
"""
figure_title!(fig, text; fontsize = 26) = Label(fig[0, :], text; fontsize)

"""
    top_legend!(fig, ax; kw...)

One horizontal legend for all panels, in row 1 below the title, built from the
series labelled in `ax`.
"""
top_legend!(fig, ax; kw...) =
    Legend(fig[1, :], ax; orientation = :horizontal, framevisible = false,
           tellheight = true, tellwidth = false, kw...)

# -----------------------------------------------------------------------------
# Colour code of the solver runs
# -----------------------------------------------------------------------------
# A run is (strategy, iteration scheme, NL method). The scheme picks the hue
# family, Anderson blue and mfRG orange: both schemes converge to the same fixed
# point, so where their curves nearly coincide the two must still be told apart.
# Within a family the strategy picks the shade, so pDΓA and PA read as variants
# of one colour. The line style repeats the scheme (Anderson dashed, mfRG solid),
# and the NL method varies the pattern within that family and picks the marker,
# so a curve stays identifiable in print.

const _WONG = Makie.wong_colors()

const ALGO_COLOR  = Dict((:fdPA, :anderson) => _WONG[1], (:scPA, :anderson) => _WONG[5],   # blues
                         (:fdPA, :mfRG)     => _WONG[2], (:scPA, :mfRG)     => _WONG[6])   # oranges
const ALGO_NAME   = Dict(:fdPA => "pDΓA", :scPA => "PA")
const SCHEME_NAME = Dict(:anderson => "Anderson", :mfRG => "mfRG")
const NL_NAME     = Dict(1 => "K23 s-wave", 2 => "K3 s-wave", 3 => "full q")
const NL_MARKER   = Dict(1 => :circle, 2 => :diamond, 3 => :rect)
const NL_STYLE    = Dict(:anderson => Dict(1 => :dash,  2 => :dashdot, 3 => :dashdotdot),
                         :mfRG     => Dict(1 => :solid, 2 => :dot,     3 => (:dot, :dense)))

"`(; color, marker, linestyle)` of a run."
curve_style(strategy, scheme, nl) =
    (; color = ALGO_COLOR[(strategy, scheme)], marker = NL_MARKER[nl], linestyle = NL_STYLE[scheme][nl])

"""
    curve_label(strategy, scheme, nl; schemes, nls) -> String

Legend entry of a run. The scheme and the NL method are named only when the
figure shows more than one of them (`schemes`, `nls`: everything drawn).
"""
curve_label(strategy, scheme, nl; schemes, nls) =
    ALGO_NAME[strategy] *
    (length(schemes) > 1 ? " $(SCHEME_NAME[scheme])" : "") *
    (length(nls)     > 1 ? " $(NL_NAME[nl])"         : "")

"""
    curve(data, strategy, scheme, nl; schemes, nls) -> (; data, label, color, marker, linestyle)

One run's data together with its legend entry and style.
"""
curve(data, strategy, scheme, nl; schemes, nls) =
    (; data, label = curve_label(strategy, scheme, nl; schemes, nls), curve_style(strategy, scheme, nl)...)

# -----------------------------------------------------------------------------
# Reference overlays
# -----------------------------------------------------------------------------

"""
    draw_dmft!(ax, x, y; markers = true)
    draw_dmft!(ax, y::Real)

The DMFT reference, gray and dash-dotted: a curve with triangles (or without
markers), or a horizontal line for a single momentum-independent value.
"""
draw_dmft!(ax, x, y; markers = true) = markers ?
    scatterlines!(ax, x, y; label = "DMFT", color = :gray, marker = :utriangle, linestyle = :dashdot) :
    lines!(ax, x, y; label = "DMFT", color = :gray, linestyle = :dashdot)
draw_dmft!(ax, y::Real) =
    hlines!(ax, [y]; label = "DMFT", color = :gray, linestyle = :dashdot)

"""
    draw_qmc!(ax, x, val, err)

detQMC benchmark points: open black circles with error bars.
"""
function draw_qmc!(ax, x, val, err)
    errorbars!(ax, x, val, err; color = :black, whiskerwidth = 8)
    scatter!(ax, x, val; label = "detQMC", marker = :circle, color = :transparent,
             strokewidth = 1.5, strokecolor = :black, markersize = 12)
end

"""
U of the two divergences of the local irreducible (2PI) vertex at T = 0.5 and
half filling, in the units of the DMFT files.
"""
const U_DIVERGENCES_T05 = (2.089, 2.876)

"""
    divergence_lines!(ax, T, t; Urange = (-Inf, Inf), kw...)

Dotted vertical lines at the vertex divergences, on an axis of U/t. Drawn only
at T = 0.5, the one temperature at which they are known, and only for the
divergences with U inside `Urange`, so a line never widens the axis beyond the
data. Returns `nothing` when no line is drawn.
"""
function divergence_lines!(ax, T, t; Urange = (-Inf, Inf), kw...)
    isapprox(T, 0.5) || return nothing
    Us = filter(U -> Urange[1] <= U <= Urange[2], collect(U_DIVERGENCES_T05))
    isempty(Us) && return nothing
    return vlines!(ax, Us ./ t; color = :black, linestyle = :dot, linewidth = 1.5, kw...)
end

"""
    divergence_axis!(pos, ax, xs) -> Axis

A second x axis along the top of `ax`, placed at the same grid position `pos`,
with a tick at each of `xs` labelled by its value: e.g. the U at which the 2PI
vertex diverges. It follows the x range of `ax`.
"""
function divergence_axis!(pos, ax, xs)
    top = Axis(pos; xaxisposition = :top, xtickalign = 1.0, backgroundcolor = :transparent,
               xgridvisible = false, xticks = (xs, string.(round.(xs, digits = 3))))
    hideydecorations!(top)
    hidespines!(top)
    linkxaxes!(ax, top)
    return top
end

# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------

"The open GLMakie window of each `show_figure` key."
const WINDOWS = Dict{Any, GLMakie.Screen}()

"""
    show_figure(fig; window = nothing, data_inspector = true) -> fig

Open `fig` in an interactive GLMakie window. In an axis the scroll wheel zooms,
a left drag zooms to a rectangle, a right drag pans and Ctrl + left click resets
the limits; with `data_inspector`, hovering shows the value under the cursor.

A figure shown with the same `window` key replaces the previous one in its
window, if that window is still open, so running a script again in the REPL
redraws in place. With `window = nothing` every figure gets a new window.

From the command line Julia exits when the script ends, which would close the
window at once, so there the call returns only when the window is closed.
"""
function show_figure(fig; window = nothing, data_inspector = true)
    data_inspector && DataInspector(fig)
    screen = get(WINDOWS, window, nothing)
    if window === nothing || screen === nothing || !isopen(screen)
        screen = GLMakie.Screen()
        window === nothing || (WINDOWS[window] = screen)
    end
    display(screen, fig)
    isinteractive() || wait(screen)
    return fig
end

"""
    save_figure(fig, subdir, name; formats = ("svg",), px_per_unit = 2,
                show = true, data_inspector = true) -> path

Save `fig` as `figures/<subdir>/<name>.svg` (and any other `formats`; a PNG at
`px_per_unit` pixels per unit), print the path and, with `show`, open the
figure in an interactive window, one per `subdir` (see `show_figure`). Returns
the path of the first file.

Files are written with CairoMakie, the only backend that writes SVG, and the
window is drawn with GLMakie, whichever backend is active.
"""
function save_figure(fig, subdir, name; formats = ("svg",), px_per_unit = 2,
                     show = true, data_inspector = true)
    dir = figures_dir(subdir)
    mkpath(dir)
    paths = [joinpath(dir, "$name.$ext") for ext in formats]
    for p in paths
        endswith(p, ".png") ? save(p, fig; px_per_unit, backend = CairoMakie) :
                              save(p, fig; backend = CairoMakie)
        println("Saved figure to\n  $p")
    end
    show && show_figure(fig; window = subdir, data_inspector)
    return first(paths)
end

"""
    figure_name(parts...) -> String

The parts joined by `_`, leaving out empty ones. Each `*_tag` function below
returns `""` for a setting that is at its usual value, so the name only grows
when a figure differs from the usual one.
"""
figure_name(parts...) = join(filter(!isempty, string.(parts)), "_")

"Strategies as solver families, e.g. `\"fd-sc\"`, with `-dmft` when DMFT is drawn too."
strategies_tag(strategies; dmft = false) =
    join([[ALGO_FAMILY[s] for s in strategies]; dmft ? ["dmft"] : String[]], "-")

"Iteration schemes, e.g. `\"mfRG-anderson\"`."
schemes_tag(schemes) = join(schemes, "-")

"NL methods, e.g. `\"NL12\"`."
nls_tag(nls) = "NL" * join(nls)

"Residual cut, empty at the solver tolerance 1e-8, otherwise e.g. `\"res1e-04\"`."
resmax_tag(resmax) = resmax == 1e-8 ? "" : @sprintf("res%.0e", resmax)

"U values plotted, e.g. `\"U1.0-2.5\"`, if the U axis was restricted to [Umin, Umax]."
U_range_tag(Umin, Umax, Us) = isfinite(Umin) || isfinite(Umax) ? "U$(first(Us))-$(last(Us))" : ""

"Momentum in units of π, e.g. `\"q0p5_1p0\"` for (0.5π, π)."
q_tag(qx, qy) = "q$(replace(string(qx), "." => "p"))_$(replace(string(qy), "." => "p"))"

end # module
