"""
plot_sigma_chi_vs_freq.jl

Self-energy and susceptibilities against Matsubara frequency at a fixed
momentum q, one panel each:

    Re Σ(q, iν),   Im Σ(q, iν)   versus the fermionic frequency ν,
    χ_D(q, iω),    χ_M(q, iω)    versus the bosonic frequency ω.

χ_D and χ_M are the density and magnetic susceptibilities. This is the
frequency-resolved counterpart of plot_sigma_chi_vs_q.jl, which fixes the
frequency and sweeps q. Only ν, ω ≥ 0 are drawn, up to `wmax`.

Every selected solver run (strategy × iteration scheme × NL method) is one
curve. In raw mode the local DMFT reference is drawn too. With `tilde` the
panels show X̃ = X − X_DMFT, the difference to DMFT, instead of X. There is no
detQMC overlay: the benchmark is stored at a single frequency.

q is given in units of π: Γ = (0, 0), X = (1, 0), M = (1, 1).

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_sigma_chi_vs_freq.jl --U=2.089 --qx=1 --qy=1 --tilde
"""

using CairoMakie

include(joinpath(@__DIR__, "..", "postprocess", "sigma_chi_sources.jl"))
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot Σ and χ versus Matsubara frequency at a fixed momentum." begin
    "interaction strength, as spelled in the DMFT file name"
    U          = "1.0"
    "temperature, as spelled in the DMFT file name (empty: the one T with an input at U)"
    T          = ""
    "half-box size for the vertex grids"
    nmax       = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq         = 4, >(0)
    "comma-separated NL methods to draw: 1 | 2 | 3"
    nls        = "1"
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
    "q_x in units of π"
    qx         = 0.5
    "q_y in units of π"
    qy         = 0.5
    "largest frequency shown (Inf: the whole stored range)"
    wmax       = 30.0
    "plot X̃ = X − X_DMFT instead of X"
    tilde      = false
end

"Σ and χ of one run on the whole stored frequency grid and dense k-grid."
function read_all(file; tilde)
    g = tilde ? "tilde" : "raw"
    return h5open(file, "r") do f
        (nu = read(f, "sigma/nu"), omega = read(f, "chi/omega"),
         ReΣ = read(f, "sigma/$g/re"), ImΣ = read(f, "sigma/$g/im"),
         χD  = read(f, "chi/$g/D"),    χM  = read(f, "chi/$g/M"),
         nk  = read(f, "params/nk"))
    end
end

"""
    load_data(o = options()) -> NamedTuple

Every curve of the figure, on all frequencies and momenta: the momentum and the
frequency window are picked when drawing, so `plot_data` can change them without
reading the caches again.
"""
function load_data(o = options())
    (; U, T, nmax, nq, nls, strategies, schemes, qx, qy, wmax, tilde) = o
    U           = string(U)
    T_str       = isempty(string(T)) ? dmft_T(U) : string(T)
    T           = dmft_temperature(U, T_str)
    t           = dmft_hopping(U, T_str)                 # unit of U and T
    nls_sel     = parse_nls(nls)
    strats_sel  = parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)

    curves = NamedTuple[]
    for strategy in strats_sel, scheme in schemes_sel, nl in nls_sel
        file = run_cache(U, T_str, nmax, nq, nl, strategy, scheme)
        file === nothing && continue
        push!(curves, curve((; file, read_all(file; tilde)...), strategy, scheme, nl;
                            schemes = schemes_sel, nls = nls_sel))
    end
    isempty(curves) && error("No data for the requested selection.")

    # DMFT is local but frequency dependent. The raw and tilde groups of a cache
    # differ by exactly the DMFT reference, so it is raw − tilde, read from any cache.
    dmft = nothing
    if !tilde
        c = first(curves).data
        t_ = read_all(c.file; tilde = true)
        dmft = (; c.nu, c.omega, (f => c[f] .- t_[f] for f in FIELDS)...)
    end

    return (; curves, dmft, nk = curves[1].data.nk, U, T, t, nmax, nq, tilde,
              qx, qy, wmax, nls_sel, strats_sel)
end

"""
    plot_data(d; qx = d.qx, qy = d.qy, wmax = d.wmax) -> Figure

Draw, save and display the figure from `load_data`'s result, at momentum
(qx, qy)π and up to frequency `wmax`, without reading any file.
"""
function plot_data(d; qx = d.qx, qy = d.qy, wmax = d.wmax)
    (; curves, dmft, U, T, t, tilde) = d
    ik = k_index(qx, qy, d.nk)
    qk = q_tex(qx, qy)
    Σ  = tilde ? "\\tilde{\\Sigma}" : "\\Sigma"
    χ  = tilde ? "\\tilde{\\chi}"   : "\\chi"

    # Frequencies 0 ≤ x ≤ wmax. The fermionic mesh has no ν = 0, so the Σ panels
    # also keep the first negative ν (`neg`): the curve then reaches the frame
    # edge, and the axis limit at 0 clips the extra segment.
    function window(series, f, xf; neg)
        x    = series[xf]
        negs = filter(<(0), x)
        lo   = neg && !isempty(negs) ? maximum(negs) : 0.0
        m    = (lo .<= x) .& (x .<= wmax)
        return x[m], series[f][m, ik]
    end

    # The y values inside the frame (x ≥ 0), plus the curve's value at the left
    # edge x = 0. The y range is set from these, not from the clipped point.
    function visible(x, y)
        keep = x .>= 0
        vals = collect(y[keep])
        i    = findfirst(keep)
        if i !== nothing && i > 1
            push!(vals, y[i-1] + (y[i] - y[i-1]) * (0 - x[i-1]) / (x[i] - x[i-1]))
        end
        return vals
    end

    fig = with_theme(slide_theme(VLines = (linewidth = 2,))) do
        fig = Figure(size = (1300, 1000))

        # Every curve of field `f` against frequency `xf` (:nu or :omega).
        function panel!(row, col, f, xf; neg = false, kw...)
            shown = [window(c.data, f, xf; neg) for c in curves]
            dmft === nothing || push!(shown, window(dmft, f, xf; neg))
            vis   = [visible(x, y) for (x, y) in shown]
            mag   = magnitude(vis...)
            s     = 10.0^(-mag)
            ax    = scaled_axis(fig, row, col, mag; kw...)
            for (c, (x, y)) in zip(curves, shown)
                scatterlines!(ax, x, y .* s;
                              label = c.label, color = c.color, marker = c.marker, linestyle = c.linestyle)
            end
            # Last, so it stays on top; without markers, to set it apart.
            dmft === nothing || draw_dmft!(ax, shown[end][1], shown[end][2] .* s; markers = false)
            xlims!(ax, 0, isfinite(wmax) ? wmax : nothing)
            ylo, yhi = extrema(s .* reduce(vcat, vis))
            pad      = 0.05 * max(yhi - ylo, eps())
            ylims!(ax, ylo - pad, yhi + pad)
            return ax
        end

        ax = panel!(2, 1, :ReΣ, :nu; neg = true, title = L"\text{Re } %$Σ", xlabel = L"\nu",
                    ylabel = L"%$Σ(i\nu, %$qk)")
        panel!(2, 2, :ImΣ, :nu; neg = true, title = L"\text{Im } %$Σ", xlabel = L"\nu")
        panel!(3, 1, :χD, :omega; title = L"%$(χ)_D", xlabel = L"\omega",
               ylabel = L"%$χ(i\omega, %$qk)")
        panel!(3, 2, :χM, :omega; title = L"%$(χ)_M", xlabel = L"\omega")

        Tt, Ut = round(T / t, digits = 4), round(parse(Float64, U) / t, digits = 4)
        figure_title!(fig, L"$T/t=%$(Tt)$, $U/t=%$(Ut)$, $\text{PHS}$")
        top_legend!(fig, ax)
        fig
    end

    name = figure_name("hubbard_vsfreq_U$(U)", "T$(T)", "nmax$(d.nmax)", "nq$(d.nq)",
                       nls_tag(d.nls_sel), strategies_tag(d.strats_sel), "q$(qx)_$(qy)",
                       tilde ? "tilde" : "raw")
    save_figure(fig, "sigma_chi_vs_freq", name)
    return fig
end

# In the REPL, `plot_data(data; qx = 1.0, qy = 1.0)` redraws at another momentum
# without reading any file, and `load_data((; options()..., U = "2.089"))` loads
# another selection.
data = load_data()
fig  = plot_data(data)
