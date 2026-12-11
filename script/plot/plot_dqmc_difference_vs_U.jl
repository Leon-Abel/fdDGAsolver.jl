"""
plot_dqmc_difference_vs_U.jl

How far the solver lies from the detQMC benchmark, against the interaction
U/t. For each quantity

    X = Re Σ(k₀, iπT),  Im Σ(k₀, iπT),  χ_D(k₀, iω = 0),  χ_M(k₀, iω = 0)

the signed difference ΔX = X_solver − X_QMC is drawn at one momentum k₀, so its
sign shows on which side of the benchmark the solver sits. t is the
nearest-neighbour hopping and χ_D, χ_M the density and magnetic
susceptibilities. The DMFT reference, which is momentum independent, is drawn
as a baseline. The difference is the same for X and X̃ = X − X_DMFT, so the raw
caches are read.

k₀ = (kx, ky)π must be a momentum of the detQMC Γ-X-M-Γ path (L = 16 lattice) up
to lattice symmetry. The dense k-grid of the caches (nk = 48) contains every
L = 16 momentum, so the solver is sampled at k₀ without interpolation.

`local_corr` applies the local self-energy correction of Lihm 2025, Eq. (8), to
the solver Σ before k₀ is picked out (see `local_sigma_correction`). χ, DMFT and
detQMC are unchanged.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_dqmc_difference_vs_U.jl --kx=1 --ky=0 --nls=1,2
"""

using CairoMakie

include(joinpath(@__DIR__, "..", "postprocess", "sigma_chi_sources.jl"))
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot the difference between solver and detQMC at a fixed momentum versus U." begin
    "comma-separated NL methods to draw: 1 | 2 | 3"
    nls        = "1,2"
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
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
    "momentum kx in units of π"
    kx         = 0.5
    "momentum ky in units of π"
    ky         = 0.5
    "draw the DMFT baseline"
    dmft       = true
    "apply the local self-energy correction of Lihm 2025, Eq. (8), to the solver Σ"
    local_corr = true
end

# A series is one curve: U and, per field of `FIELDS`, the differences (; val, err).
empty_series() = (; us = Float64[], (f => (val = Float64[], err = Float64[]) for f in FIELDS)...)

"Append the differences of the values `x` (one per field) to detQMC row `i` of `q`."
function push_diff!(s, u, x, q, i)
    push!(s.us, u)
    for f in FIELDS
        push!(s[f].val, x[f] - q[f].val[i]); push!(s[f].err, q[f].err[i])
    end
end

"A momentum component in units of π, in LaTeX: 0.5 → π/2, 1 → π."
function pi_latex(x)
    r    = rationalize(x; tol = 1e-6)
    n, m = numerator(r), denominator(r)
    n == 0 && return "0"
    num  = abs(n) == 1 ? "\\pi" : "$(abs(n))\\pi"
    return (n < 0 ? "-" : "") * (m == 1 ? num : "$num/$m")
end

"""
    load_data(o = options()) -> NamedTuple

For every detQMC data set in the U window: each selected run and the DMFT
reference at k₀, as differences to detQMC. Missing caches are generated on the
way.
"""
function load_data(o = options())
    (; nls, strategies, schemes, Umin, Umax, resmax, nmax, nq, kx, ky, dmft, local_corr) = o
    T           = string(DQMC_T)              # every detQMC set was run at this T
    nls_sel     = parse_nls(nls)
    strats_sel  = parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)

    # detQMC per U, with the row of k₀ in its path.
    qmc = Dict{Float64, Any}()
    for r in scan_dqmc()
        Umin <= r.U <= Umax || continue
        q = read_dqmc(r.dir)
        q === nothing && continue
        i = dqmc_row(q, kx, ky)
        i === nothing && error("k = ($kx, $ky)π is not equivalent to a momentum of the detQMC path; " *
                               "path momenta in units of π: " * join(unique(zip(q.kx, q.ky)), ", "))
        qmc[r.U] = (; q, i)
    end
    isempty(qmc) && error("No complete detQMC data set under $(dqmc_root()) in U ∈ [$Umin, $Umax].")
    Us = sort!(collect(keys(qmc)))
    q1 = qmc[first(Us)]
    k0 = round.((q1.q.kx[q1.i], q1.q.ky[q1.i]); digits = 6)    # k₀ folded onto the path

    dmft_Us = scan_dmft_U(T)
    t       = dmft_hopping(first(dmft_Us), T)                    # unit of U
    println("detQMC at U/t = ", join((@sprintf("%.3f", u / t) for u in Us), ", "),
            @sprintf("; ΔX at k = (%.4g, %.4g)π; residual <= %.1e", k0..., resmax),
            local_corr ? "; Σ with the local correction (Eq. 8)" : "")

    # The DMFT reference per U is needed by the correction and the baseline alike,
    # and each load reads the whole local vertex, so it is loaded once.
    dmft_refs = Dict{String, Any}()
    dmft_ref(U) = get!(() -> dmft_at_nu0(U; T), dmft_refs, U)

    curves = NamedTuple[]
    for strategy in strats_sel, scheme in schemes_sel, nl in nls_sel
        avail = scan_available(nmax, nq, nl; T)
        s     = empty_series()
        for u in Us
            U = match_U(collect(keys(avail)), u)
            (U === nothing || !((strategy, scheme) in avail[U])) && continue
            file = run_cache(U, T, nmax, nq, nl, strategy, scheme; resmax)
            file === nothing && continue
            row = read_k_row(file, dmft_temperature(U, T))
            local_corr && (row = local_sigma_correction(row, dmft_ref(U)))
            i0  = k_index(k0..., row.nk)
            push_diff!(s, u, (; (f => row[f][i0] for f in FIELDS)...), qmc[u].q, qmc[u].i)
        end
        isempty(s.us) || push!(curves, curve(s, strategy, scheme, nl; schemes = schemes_sel, nls = nls_sel))
    end

    dmft_s = empty_series()
    if dmft
        for u in Us
            U = match_U(dmft_Us, u)
            U === nothing && (@warn "No DMFT reference at U = $u; skipping it."; continue)
            push_diff!(dmft_s, u, dmft_ref(U), qmc[u].q, qmc[u].i)
        end
    end
    isempty(curves) && isempty(dmft_s.us) && error("No solver or DMFT data at any detQMC U.")

    # Table of what is plotted.
    for (name, s) in [[(c.label, c.data) for c in curves]; isempty(dmft_s.us) ? [] : [("DMFT", dmft_s)]]
        println(name, ":")
        @printf "  %8s %12s %12s %12s %12s\n" "U/t" "ReΣ" "ImΣ" "χD" "χM"
        for (j, u) in enumerate(s.us)
            @printf "  %8.3f %12.3e %12.3e %12.3e %12.3e\n" u / t s.ReΣ.val[j] s.ImΣ.val[j] s.χD.val[j] s.χM.val[j]
        end
    end

    return (; curves, dmft = isempty(dmft_s.us) ? nothing : dmft_s, t, T = DQMC_T, k0, Us,
              Umin, Umax, resmax, local_corr, nmax, nq, nls_sel, strats_sel, schemes_sel)
end

"""
    plot_data(d) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d)
    (; curves, dmft, t, T, k0, local_corr) = d

    theme = slide_theme(fontsize = 20, Axis = (titlesize = 24, xlabelsize = 22, ylabelsize = 22,
                                               xticklabelsize = 18, yticklabelsize = 18))
    fig = with_theme(theme) do
        fig = Figure(size = (1300, 1080))

        # ΔX of field `f`, typeset as `sym`, against U/t. The power of ten that scales
        # the data is part of the y label.
        function panel!(row, col, f; sym, kw...)
            mag    = magnitude((c.data[f].val for c in curves)..., dmft === nothing ? Float64[] : dmft[f].val)
            s      = 10.0^(-mag)
            factor = mag == 0 ? "" : "\\quad(\\times 10^{$mag})"
            ax     = Axis(fig[row, col]; AXIS..., ylabel = L"\Delta %$(sym) %$(factor)", kw...)
            hlines!(ax, [0.0]; color = :black, linewidth = 1)        # agreement with detQMC
            divergence_lines!(ax, T, t; label = "local 2PI vertex divergence")
            for c in curves
                scatterlines!(ax, c.data.us ./ t, c.data[f].val .* s;
                              label = c.label, color = c.color, marker = c.marker, linestyle = c.linestyle)
            end
            dmft === nothing || draw_dmft!(ax, dmft.us ./ t, dmft[f].val .* s)
            return ax
        end

        # Σ with the local correction of Eq. (8) carries a "corr" superscript.
        Σ  = local_corr ? "\\Sigma^{\\mathrm{corr}}" : "\\Sigma"
        ax = panel!(2, 1, :ReΣ; sym = "\\mathrm{Re}\\,$Σ",
                    title = L"self-energy $\,\mathrm{Re}\,%$Σ(k,\, i\pi T)$")
        panel!(2, 2, :ImΣ; sym = "\\mathrm{Im}\\,$Σ",
               title = L"self-energy $\,\mathrm{Im}\,%$Σ(k,\, i\pi T)$")
        panel!(3, 1, :χD; sym = "\\chi_D", xlabel = L"U/t",
               title = L"charge susceptibility $\,\chi_D(k,\, i\omega = 0)$")
        panel!(3, 2, :χM; sym = "\\chi_M", xlabel = L"U/t",
               title = L"spin susceptibility $\,\chi_M(k,\, i\omega = 0)$")

        # Three title lines: what is shown, where, and the settings shared by every
        # curve (which the legend leaves out).
        shared = String[]
        length(d.schemes_sel) > 1 || push!(shared, SCHEME_NAME[only(d.schemes_sel)])
        length(d.nls_sel)     > 1 || push!(shared, NL_NAME[only(d.nls_sel)])
        push!(shared, "\$n_{\\max} = $(d.nmax)\$", "\$n_q = $(d.nq)\$")
        local_corr && push!(shared, "local \$\\Sigma\$ correction")
        Tt     = round(T / t, digits = 4)
        klabel = "($(pi_latex(k0[1])),\\, $(pi_latex(k0[2])))"
        title  = GridLayout(fig[0, :])
        Label(title[1, 1], "Deviation from detQMC (L = 16)"; fontsize = 28, font = :bold)
        Label(title[2, 1], L"$T/t = %$(Tt)$, half filling. $\quad\Delta X = X - X_{\mathrm{QMC}}$ at $k = %$(klabel)$";
              fontsize = 20)
        settings = join(shared, ", ")
        Label(title[3, 1], L"%$(settings)"; fontsize = 20, color = :gray30)
        rowgap!(title, 4)
        top_legend!(fig, ax)
        fig
    end

    name = figure_name("dqmc_difference_vs_U", "k$(k0[1])-$(k0[2])",
                       strategies_tag(d.strats_sel; dmft = dmft !== nothing), schemes_tag(d.schemes_sel),
                       nls_tag(d.nls_sel), "nmax$(d.nmax)", "nq$(d.nq)", U_range_tag(d.Umin, d.Umax, d.Us),
                       resmax_tag(d.resmax), local_corr ? "localcorr" : "")
    save_figure(fig, "dqmc_difference_vs_U", name)
    return fig
end

# In the REPL, `plot_data(data)` redraws without reading any file, and
# `load_data((; options()..., kx = 1.0, ky = 0.0))` loads another selection.
data = load_data()
fig  = plot_data(data)
