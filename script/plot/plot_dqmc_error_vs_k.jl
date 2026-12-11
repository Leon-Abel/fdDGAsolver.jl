"""
plot_dqmc_error_vs_k.jl

Where along the Brillouin-zone path the solver lies furthest from the detQMC
benchmark. For each quantity

    X = Re Σ(k, iπT),  Im Σ(k, iπT),  χ_D(k, iω = 0),  χ_M(k, iω = 0)

the absolute difference to detQMC at every momentum k of the detQMC Γ-X-M-Γ
path (L = 16 lattice) is averaged over the interactions U of the detQMC data
sets in the U window,

    ⟨|ΔX|⟩_U(k) = (1/N_U) Σ_U |X_solver(k, U) − X_QMC(k, U)|,

with N_U the number of those U at which the run is available. T is the
temperature and χ_D, χ_M the density and magnetic susceptibilities. The DMFT
reference, which is momentum independent, is averaged the same way. The gray
band is the detQMC error bar averaged over U: a deviation inside it is not
resolved by the benchmark.

The average is dominated by the U with the largest deviations, which for χ_M
are the largest U. The dense k-grid of the caches (nk = 48) contains every
L = 16 momentum, so the solver is sampled on the path without interpolation.

`local_corr` applies the local self-energy correction of Lihm 2025, Eq. (8), to
the solver Σ before the path is picked out (see `local_sigma_correction`). χ,
DMFT and detQMC are unchanged.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_dqmc_error_vs_k.jl --nls=1,2
"""

using CairoMakie

include(joinpath(@__DIR__, "..", "postprocess", "sigma_chi_sources.jl"))
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot the absolute difference between solver and detQMC, averaged over U, along Γ-X-M-Γ." begin
    "comma-separated NL methods to draw: 1 | 2 | 3"
    nls        = "1,2"
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
    "lower bound of the U window"
    Umin       = -Inf
    "upper bound of the U window"
    Umax       = Inf
    "largest residual norm of a used run"
    resmax     = 1e-4
    "half-box size for the vertex grids"
    nmax       = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq         = 4, >(0)
    "draw the DMFT reference"
    dmft       = true
    "apply the local self-energy correction of Lihm 2025, Eq. (8), to the solver Σ"
    local_corr = true
end

"Arc length along a path of momenta (kx, ky) in units of π; Γ-X-M-Γ ends at (2 + √2)π."
path_arclength(kx, ky) = [0.0; cumsum(hypot.(diff(π .* kx), diff(π .* ky)))]

# A series is one curve: the U used and, per field of `FIELDS`, one vector of
# |ΔX| along the path per U.
empty_series() = (; us = Float64[], (f => Vector{Float64}[] for f in FIELDS)...)

"Append |X − X_QMC| along the path of `q`, with `x[f]` the values (or a constant) on that path."
function push_absdiff!(s, u, x, q)
    push!(s.us, u)
    for f in FIELDS
        push!(s[f], abs.(x[f] .- q[f].val))
    end
end

"Per field, the mean over U of a series, as one vector along the path."
u_mean(s) = (; us = s.us, (f => sum(s[f]) ./ length(s[f]) for f in FIELDS)...)

"""
    load_data(o = options()) -> NamedTuple

For every selected run and the DMFT reference, ⟨|ΔX|⟩_U along the detQMC path.
Missing caches are generated on the way.
"""
function load_data(o = options())
    (; nls, strategies, schemes, Umin, Umax, resmax, nmax, nq, dmft, local_corr) = o
    T           = string(DQMC_T)              # every detQMC set was run at this T
    nls_sel     = parse_nls(nls)
    strats_sel  = parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)

    # detQMC per U. Every data set must use the same path.
    qmc   = Dict{Float64, Any}()
    kpath = nothing
    for r in scan_dqmc()
        Umin <= r.U <= Umax || continue
        q = read_dqmc(r.dir)
        q === nothing && continue
        if kpath === nothing
            kpath = (kx = q.kx, ky = q.ky)
        elseif length(q.kx) != length(kpath.kx) ||
               !all(isapprox.(q.kx, kpath.kx; atol = 1e-6)) || !all(isapprox.(q.ky, kpath.ky; atol = 1e-6))
            error("The detQMC path at U = $(r.U) differs from that of the other data sets.")
        end
        qmc[r.U] = q
    end
    isempty(qmc) && error("No complete detQMC data set under $(dqmc_root()) in U ∈ [$Umin, $Umax].")
    Us = sort!(collect(keys(qmc)))

    dmft_Us = scan_dmft_U(T)
    t       = dmft_hopping(first(dmft_Us), T)                    # unit of U
    println("detQMC at U/t = ", join((@sprintf("%.3f", u / t) for u in Us), ", "),
            @sprintf("; ⟨|ΔX|⟩_U along Γ-X-M-Γ; residual <= %.1e", resmax),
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
            idx = [k_index(kx, ky, row.nk) for (kx, ky) in zip(kpath.kx, kpath.ky)]
            push_absdiff!(s, u, (; (f => row[f][idx] for f in FIELDS)...), qmc[u])
        end
        isempty(s.us) && continue
        c = curve(u_mean(s), strategy, scheme, nl; schemes = schemes_sel, nls = nls_sel)
        length(s.us) < length(Us) &&
            @warn "$(c.label): averaged over $(length(s.us)) of $(length(Us)) U, so not over the same U as the others."
        push!(curves, c)
    end

    dmft_s = empty_series()
    if dmft
        for u in Us
            U = match_U(dmft_Us, u)
            U === nothing && (@warn "No DMFT reference at U = $u; skipping it."; continue)
            push_absdiff!(dmft_s, u, dmft_ref(U), qmc[u])
        end
    end
    isempty(curves) && isempty(dmft_s.us) && error("No solver or DMFT data at any detQMC U.")
    dmft_m = isempty(dmft_s.us) ? nothing : u_mean(dmft_s)

    # detQMC error bar averaged over all U of the window.
    qerr = (; (f => sum(qmc[u][f].err for u in Us) ./ length(Us) for f in FIELDS)...)

    # Table of what is plotted.
    for (name, m) in [[(c.label, c.data) for c in curves]; dmft_m === nothing ? [] : [("DMFT", dmft_m)]]
        println(name, " (N_U = $(length(m.us))):")
        @printf "  %7s %7s %12s %12s %12s %12s\n" "kx/π" "ky/π" "ReΣ" "ImΣ" "χD" "χM"
        for j in eachindex(kpath.kx)
            @printf "  %7.4f %7.4f %12.3e %12.3e %12.3e %12.3e\n" kpath.kx[j] kpath.ky[j] m.ReΣ[j] m.ImΣ[j] m.χD[j] m.χM[j]
        end
    end

    return (; curves, dmft = dmft_m, qerr, s = path_arclength(kpath.kx, kpath.ky), t, T = DQMC_T, Us,
              Umin, Umax, resmax, local_corr, nmax, nq, nls_sel, strats_sel, schemes_sel)
end

"""
    plot_data(d) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d)
    (; curves, dmft, qerr, s, t, T, Us, local_corr) = d

    theme = slide_theme(fontsize = 20, Axis = (titlesize = 24, xlabelsize = 22, ylabelsize = 22,
                                               xticklabelsize = 18, yticklabelsize = 18))
    fig = with_theme(theme) do
        fig = Figure(size = (1300, 1080))
        path_axis = (xticks = ([0, π, 2π, (2 + √2)π], [L"\Gamma", L"\text{X}", L"\text{M}", L"\Gamma"]),
                     limits = (0, (2 + √2)π, 0, nothing))

        # ⟨|ΔX|⟩_U of field `f`, typeset as `sym`, along the path. The power of ten
        # that scales the data is part of the y label.
        function panel!(row, col, f; sym, kw...)
            mag    = magnitude((c.data[f] for c in curves)..., dmft === nothing ? Float64[] : dmft[f], qerr[f])
            sc     = 10.0^(-mag)
            factor = mag == 0 ? "" : "\\quad(\\times 10^{$mag})"
            ax     = Axis(fig[row, col]; AXIS..., path_axis...,
                          ylabel = L"\langle|\Delta %$(sym)|\rangle_U %$(factor)", kw...)
            vlines!(ax, [π, 2π]; color = :gray70, linewidth = 1)    # X and M
            band!(ax, s, zero(s), qerr[f] .* sc; color = (:gray, 0.25), label = "detQMC error")
            for c in curves
                scatterlines!(ax, s, c.data[f] .* sc;
                              label = c.label, color = c.color, marker = c.marker, linestyle = c.linestyle)
            end
            dmft === nothing || draw_dmft!(ax, s, dmft[f] .* sc)
            return ax
        end

        # Σ with the local correction of Eq. (8) carries a "corr" superscript.
        Σ  = local_corr ? "\\Sigma^{\\mathrm{corr}}" : "\\Sigma"
        ax = panel!(2, 1, :ReΣ; sym = "\\mathrm{Re}\\,$Σ",
                    title = L"self-energy $\,\mathrm{Re}\,%$Σ(k,\, i\pi T)$")
        panel!(2, 2, :ImΣ; sym = "\\mathrm{Im}\\,$Σ",
               title = L"self-energy $\,\mathrm{Im}\,%$Σ(k,\, i\pi T)$")
        panel!(3, 1, :χD; sym = "\\chi_D",
               title = L"charge susceptibility $\,\chi_D(k,\, i\omega = 0)$")
        panel!(3, 2, :χM; sym = "\\chi_M",
               title = L"spin susceptibility $\,\chi_M(k,\, i\omega = 0)$")

        # Three title lines: what is shown, over which U, and the settings shared
        # by every curve (which the legend leaves out).
        shared = String[]
        length(d.schemes_sel) > 1 || push!(shared, SCHEME_NAME[only(d.schemes_sel)])
        length(d.nls_sel)     > 1 || push!(shared, NL_NAME[only(d.nls_sel)])
        push!(shared, "\$n_{\\max} = $(d.nmax)\$", "\$n_q = $(d.nq)\$")
        local_corr && push!(shared, "local \$\\Sigma\$ correction")
        Tt     = round(T / t, digits = 4)
        Ulo    = round(first(Us) / t, digits = 3)
        Uhi    = round(last(Us) / t, digits = 3)
        title  = GridLayout(fig[0, :])
        Label(title[1, 1], "Deviation from detQMC (L = 16) averaged over U"; fontsize = 28, font = :bold)
        Label(title[2, 1], L"$T/t = %$(Tt)$, half filling. $\quad\Delta X = X - X_{\mathrm{QMC}}$, mean over %$(length(Us)) $U/t \in [%$(Ulo), %$(Uhi)]$";
              fontsize = 20)
        settings = join(shared, ", ")
        Label(title[3, 1], L"%$(settings)"; fontsize = 20, color = :gray30)
        rowgap!(title, 4)
        top_legend!(fig, ax)
        fig
    end

    name = figure_name("dqmc_error_vs_k",
                       strategies_tag(d.strats_sel; dmft = dmft !== nothing), schemes_tag(d.schemes_sel),
                       nls_tag(d.nls_sel), "nmax$(d.nmax)", "nq$(d.nq)", U_range_tag(d.Umin, d.Umax, d.Us),
                       resmax_tag(d.resmax), local_corr ? "localcorr" : "")
    save_figure(fig, "dqmc_error_vs_k", name)
    return fig
end

# In the REPL, `plot_data(data)` redraws without reading any file, and
# `load_data((; options()..., Umax = 2.5))` loads another selection.
data = load_data()
fig  = plot_data(data)
