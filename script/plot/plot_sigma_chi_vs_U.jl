"""
plot_sigma_chi_vs_U.jl

Self-energy and susceptibilities at a fixed momentum q against the interaction
U/t, one panel each:

    Re Σ(q, iπT),   Im Σ(q, iπT),   χ_D(q, iω = 0),   χ_M(q, iω = 0).

t is the nearest-neighbour hopping, T the temperature and χ_D, χ_M the density
and magnetic susceptibilities. Every selected solver run (strategy × iteration
scheme × NL method) is one curve, drawn with the DMFT reference and, at
T = 0.5, the detQMC benchmark. With `tilde` the panels show X̃ = X − X_DMFT,
the difference to DMFT, instead of X.

The U values are those with a run on disk at temperature T. The exact
non-interacting point is added at U = 0: Σ = 0 and χ_D = χ_M = χ₀/2, with χ₀ the
static bare bubble, resolved in q for the solver curves and averaged over q for
DMFT.

q is given in units of π and snapped to the dense k-grid: Γ = (0, 0),
X = (1, 0), M = (1, 1). A run is plotted at U only if its residual norm is at
most `resmax`. Converged runs sit below 1e-8; 1e-6 also admits the pDΓA runs
that stalled near the vertex divergence at U ≳ 2.04.

At T = 0.5 dotted vertical lines mark the U at which the local irreducible
(2PI) vertex of DMFT diverges, where they fall inside the plotted U range.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_sigma_chi_vs_U.jl --qx=1 --qy=1 --no-tilde
"""

using CairoMakie

include(joinpath(@__DIR__, "..", "postprocess", "sigma_chi_sources.jl"))
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot Σ and χ versus U at a fixed momentum." begin
    "temperature of the U scan, as spelled in the file names"
    T          = "0.5"
    "comma-separated NL methods to draw: 1 | 2 | 3"
    nls        = "1,2"
    "comma-separated scPA | fdPA (empty for a DMFT-only figure)"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
    "q_x in units of π"
    qx         = 0.0
    "q_y in units of π"
    qy         = 0.5
    "lower bound of the U axis"
    Umin       = -Inf
    "upper bound of the U axis"
    Umax       = Inf
    "largest residual norm of a plotted run"
    resmax     = 1e-4
    "half-box size for the vertex grids"
    nmax       = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq         = 4, >(0)
    "plot X̃ = X − X_DMFT instead of X"
    tilde      = false
    "draw the DMFT reference (raw mode only, since X̃_DMFT = 0)"
    dmft       = true
end

# -----------------------------------------------------------------------------
# A series is one curve's data: U and the four fields of `FIELDS` at each U.
# -----------------------------------------------------------------------------

empty_series() = (; us = Float64[], (f => Float64[] for f in FIELDS)...)

function push_point!(s, u, x)
    push!(s.us, u)
    for f in FIELDS
        push!(s[f], x[f])
    end
end

"Prepend the exact U = 0 point: Σ = 0 and χ_D = χ_M = `χ0`."
function add_U0!(s, χ0)
    pushfirst!(s.us, 0.0)
    pushfirst!(s.ReΣ, 0.0); pushfirst!(s.ImΣ, 0.0)
    pushfirst!(s.χD, χ0);   pushfirst!(s.χM, χ0)
end

"""
    solver_vs_U(available, strategy, scheme, nl; T, nmax, nq, qx, qy, Umin, Umax, resmax, tilde)

One run at the momentum q, at every U in [Umin, Umax] where it exists.
`available` maps U to the runs on disk, as `scan_available` returns it.
"""
function solver_vs_U(available, strategy, scheme, nl; T, nmax, nq, qx, qy, Umin, Umax, resmax, tilde)
    s = empty_series()
    for U in sort!(collect(keys(available)); by = u -> parse(Float64, u))
        Umin <= parse(Float64, U) <= Umax && (strategy, scheme) in available[U] || continue
        file = run_cache(U, T, nmax, nq, nl, strategy, scheme; resmax)
        file === nothing && continue
        row = read_k_row(file, dmft_temperature(U, T); tilde)
        i   = k_index(qx, qy, row.nk)
        push_point!(s, parse(Float64, U), (; (f => row[f][i] for f in FIELDS)...))
    end
    return s
end

"DMFT reference at every U of `Us`, which is already restricted to the U window."
function dmft_vs_U(Us, T)
    s = empty_series()
    for U in Us
        try
            push_point!(s, parse(Float64, U), dmft_at_nu0(U; T))
        catch err
            @warn "No DMFT reference for U=$U; skipping it." exception = err
        end
    end
    return s
end

"""
    dqmc_vs_U(qx, qy; T, Umin, Umax, tilde) -> Dict(field => (; us, val, err))

detQMC at the momentum q, from every data set in [Umin, Umax]. Empty unless T is
the detQMC temperature. In tilde mode the DMFT reference at the same U is
subtracted.
"""
function dqmc_vs_U(qx, qy; T, Umin, Umax, tilde)
    out = Dict(f => (; us = Float64[], val = Float64[], err = Float64[]) for f in FIELDS)
    parse(Float64, T) == DQMC_T || return out
    dmft_Us = scan_dmft_U(T)
    for run in scan_dqmc()
        Umin <= run.U <= Umax || continue
        sub = (ReΣ = 0.0, ImΣ = 0.0, χD = 0.0, χM = 0.0)
        if tilde
            U = match_U(dmft_Us, run.U)
            U === nothing &&
                (@warn "No DMFT reference at U = $(run.U) to subtract from detQMC; skipping it."; continue)
            sub = dmft_at_nu0(U; T)
        end
        q = read_dqmc(run.dir)
        q === nothing && continue
        i = dqmc_row(q, qx, qy)
        i === nothing && continue
        for f in FIELDS
            push!(out[f].us, run.U); push!(out[f].val, q[f].val[i] - sub[f]); push!(out[f].err, q[f].err[i])
        end
    end
    return out
end

"""
    load_data(o = options()) -> NamedTuple

Every curve of the figure. Missing caches are generated on the way.
"""
function load_data(o = options())
    (; T, nls, strategies, schemes, qx, qy, Umin, Umax, resmax, nmax, nq, tilde, dmft) = o
    T           = string(T)
    nls_sel     = parse_nls(nls)
    strats_sel  = isempty(strategies) ? Symbol[] : parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)
    show_dmft   = dmft && !tilde

    # The U axis: every U with a selected run, plus every DMFT input when DMFT is drawn.
    avail = Dict(nl => scan_available(nmax, nq, nl; T) for nl in nls_sel)
    Us    = windowed_U(avail, nls_sel; Umin, Umax, extra = show_dmft ? scan_dmft_U(T) : String[])
    isempty(Us) && error("No solver or DMFT data for nmax=$nmax nq=$nq NL=$nls at T=$T " *
                         "in U ∈ [$Umin, $Umax] under\n  $(output_dir())")
    println("$(length(Us)) U values at T=$T, nmax=$nmax, nq=$nq; q = $(q_label(qx, qy)); ",
            tilde ? "X̃ = X − X_DMFT" : "raw X", @sprintf("; residual <= %.1e", resmax))

    # Hopping t (the unit of U and T) and the bare bubble χ₀/2 for the U = 0 point.
    mp      = dmft_model_params(Us; T)
    t       = mp === nothing ? 0.25 : abs(mp.t1)
    χ0_q    = mp === nothing ? NaN : bare_chi_q(qx, qy; mp...)
    χ0_loc  = mp === nothing ? NaN : bare_chi_local(; mp...)
    with_U0 = Umin <= 0 <= Umax

    curves = NamedTuple[]
    for strategy in strats_sel, scheme in schemes_sel, nl in nls_sel
        s = solver_vs_U(avail[nl], strategy, scheme, nl; T, nmax, nq, qx, qy, Umin, Umax, resmax, tilde)
        isempty(s.us) && continue
        # X̃ at U = 0 subtracts the DMFT reference there, which is the q-averaged bubble.
        with_U0 && add_U0!(s, tilde ? χ0_q - χ0_loc : χ0_q)
        push!(curves, curve(s, strategy, scheme, nl; schemes = schemes_sel, nls = nls_sel))
    end

    dmft_s = show_dmft ? dmft_vs_U(Us, T) : empty_series()
    with_U0 && !isempty(dmft_s.us) && add_U0!(dmft_s, χ0_loc)
    isempty(curves) && isempty(dmft_s.us) &&
        error("No data at q = $(q_label(qx, qy)) for the requested selection.")

    qmc = dqmc_vs_U(qx, qy; T, Umin, Umax, tilde)

    return (; curves, dmft = isempty(dmft_s.us) ? nothing : dmft_s, qmc, t, T = parse(Float64, T),
              Us, qx, qy, tilde, show_dmft, Umin, Umax, resmax, nmax, nq, nls_sel, strats_sel, schemes_sel)
end

"""
    plot_data(d) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d)
    (; curves, dmft, qmc, t, T, qx, qy, tilde) = d
    Σ  = tilde ? "\\tilde{\\Sigma}" : "\\Sigma"
    χ  = tilde ? "\\tilde{\\chi}"   : "\\chi"
    qk = q_tex(qx, qy)

    # U range of the drawn data: a divergence outside it is not marked.
    all_us = vcat((c.data.us for c in curves)..., dmft === nothing ? Float64[] : dmft.us,
                  (qmc[f].us for f in FIELDS)...)
    Urange = extrema(all_us)

    fig = with_theme(slide_theme()) do
        fig = Figure(size = (1300, 1000))

        # Every curve of field `f` against U/t, scaled by a common power of ten.
        function panel!(row, col, f; kw...)
            mag = magnitude((c.data[f] for c in curves)...,
                            dmft === nothing ? Float64[] : dmft[f], qmc[f].val)
            s   = 10.0^(-mag)
            ax  = scaled_axis(fig, row, col, mag; kw...)
            tightlimits!(ax, Left(), Right())
            divergence_lines!(ax, T, t; Urange, label = "local 2PI vertex divergence")
            for c in curves
                scatterlines!(ax, c.data.us ./ t, c.data[f] .* s;
                              label = c.label, color = c.color, marker = c.marker, linestyle = c.linestyle)
            end
            dmft === nothing || draw_dmft!(ax, dmft.us ./ t, dmft[f] .* s)
            p = qmc[f]
            isempty(p.us) || draw_qmc!(ax, p.us ./ t, p.val .* s, p.err .* s)
            return ax
        end

        ax = panel!(2, 1, :ReΣ; title = L"\text{Re } %$Σ",
                    ylabel = L"%$Σ(i\nu = \pi T, %$qk) - \Sigma_H")
        panel!(2, 2, :ImΣ; title = L"\text{Im } %$Σ")
        panel!(3, 1, :χD; title = L"%$(χ)_D", xlabel = L"U/t",
               ylabel = L"%$χ(i\omega = 0, %$qk)")
        panel!(3, 2, :χM; title = L"%$(χ)_M", xlabel = L"U/t")

        figure_title!(fig, L"$T/t=%$(round(T / t, digits = 4))$, $\text{PHS}$")
        top_legend!(fig, ax)
        fig
    end

    name = figure_name("sigma_chi_vs_U", tilde ? "tilde" : "raw", q_tag(qx, qy),
                       strategies_tag(d.strats_sel; dmft = d.show_dmft), schemes_tag(d.schemes_sel),
                       nls_tag(d.nls_sel), "nmax$(d.nmax)", "nq$(d.nq)",
                       U_range_tag(d.Umin, d.Umax, d.Us), resmax_tag(d.resmax))
    save_figure(fig, "sigma_chi_vs_U", name)
    return fig
end

# In the REPL, `plot_data(data)` redraws without reading any file, and
# `load_data((; options()..., qx = 1.0))` loads another selection.
data = load_data()
fig  = plot_data(data)
