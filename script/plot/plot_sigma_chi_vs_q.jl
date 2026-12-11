"""
plot_sigma_chi_vs_q.jl

Self-energy and susceptibilities along the Γ-X-M-Γ path of the Brillouin zone,
at one interaction U, one panel each:

    Re Σ(k, iπT),   Im Σ(k, iπT),   χ_D(k, iω = 0),   χ_M(k, iω = 0).

T is the temperature and χ_D, χ_M the density and magnetic susceptibilities.
Every selected solver run (strategy × iteration scheme × NL method) is one
curve. The momentum-independent DMFT reference is a horizontal line, and the
detQMC benchmark is overlaid where data/DQMC/ holds a data set at this U and
T = 0.5. With `tilde` the panels show X̃ = X − X_DMFT, the difference to DMFT,
instead of X.

Both iteration schemes converge to the same fixed point, so drawing them
together is a convergence check: a visible gap between an mfRG curve and its
Anderson counterpart is an artefact, not physics.

`local_corr` applies the local self-energy correction of Lihm 2025, Eq. (8),
to every solver Σ: its k-average is replaced by the DMFT Σ (see
`local_sigma_correction`). χ and detQMC are unchanged.

Usage (from the repo root; `--help` lists the options):
  julia --project=script script/plot/plot_sigma_chi_vs_q.jl --U=2.089 --nls=1,2 --tilde
"""

using CairoMakie

include(joinpath(@__DIR__, "..", "postprocess", "sigma_chi_sources.jl"))
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

@options "Plot Σ and χ along Γ-X-M-Γ at fixed frequency, for one interaction strength." begin
    "interaction strength, as spelled in the DMFT file name"
    U          = "2.089"
    "temperature, as spelled in the DMFT file name (empty: the one T with an input at U)"
    T          = "0.5"
    "comma-separated NL methods to draw: 1 | 2 | 3"
    nls        = "1,2,3"
    "comma-separated scPA | fdPA"
    strategies = "fdPA"
    "comma-separated anderson | mfRG"
    schemes    = "mfRG"
    "half-box size for the vertex grids"
    nmax       = 10, >(0)
    "linear k-grid size for the vertex mesh"
    nq         = 4, >(0)
    "plot X̃ = X − X_DMFT instead of X"
    tilde      = true
    "apply the local self-energy correction of Lihm 2025, Eq. (8)"
    local_corr = true
end

"""
    gamma_x_m_path(nk) -> (idx, s)

The Γ-X-M-Γ path on the dense nk × nk k-grid: the linear k indices of its
points (as `k_index` numbers them) and their arc length s, the abscissa.
"""
function gamma_x_m_path(nk)
    h = nk ÷ 2                            # k = π sits at index h + 1
    k_idx(ix, iy) = (iy - 1) * nk + ix
    #    Γ→X: (kx, 0), kx = 0..π     X→M: (π, ky), ky = 0..π     M→Γ: (k, k), length π√2
    idx = [[k_idx(ix, 1)   for ix in 1:h+1];
           [k_idx(h+1, iy) for iy in 2:h+1];
           [k_idx(i, i)    for i  in h:-1:1]]
    s   = [[(ix-1)/h * π              for ix in 1:h+1];
           [π + (iy-1)/h * π          for iy in 2:h+1];
           [2π + (π - (i-1)/h*π) * √2 for i  in h:-1:1]]
    return idx, s
end

"Arc length along a path of momenta (kx, ky), matching `gamma_x_m_path`."
path_arclength(kx, ky) = [0.0; cumsum(hypot.(diff(kx), diff(ky)))]

"""
    load_data(o = options()) -> NamedTuple

Every curve of the figure. Missing caches are generated on the way.
"""
function load_data(o = options())
    (; U, T, nls, strategies, schemes, nmax, nq, tilde, local_corr) = o
    U           = string(U)
    T_str       = isempty(string(T)) ? dmft_T(U) : string(T)
    T           = dmft_temperature(U, T_str)
    t           = dmft_hopping(U, T_str)                 # unit of U and T
    nls_sel     = parse_nls(nls)
    strats_sel  = parse_strategies(strategies)
    schemes_sel = parse_schemes(schemes)

    qmc_dir = parse(Float64, T_str) == DQMC_T ? dqmc_dir(U) : nothing
    # The DMFT reference is drawn in raw mode, and shifts detQMC into the tilde frame.
    dref = !tilde || qmc_dir !== nothing ? dmft_at_nu0(U; T = T_str) : nothing

    # detQMC along the path, in the frame of the panels.
    qmc = Dict{Symbol, Any}()
    q   = qmc_dir === nothing ? nothing : read_dqmc(qmc_dir)
    if q !== nothing
        s = path_arclength(π .* q.kx, π .* q.ky)
        for f in FIELDS
            qmc[f] = (; s, val = q[f].val .- (tilde ? dref[f] : 0.0), err = q[f].err)
        end
    end

    println("Σ and χ along Γ-X-M-Γ at U=$U, T=$T_str: ", tilde ? "X̃ = X − X_DMFT" : "raw X",
            local_corr ? ", Σ with the local correction (Eq. 8)" : "")
    curves = NamedTuple[]
    for strategy in strats_sel, scheme in schemes_sel, nl in nls_sel
        file = run_cache(U, T_str, nmax, nq, nl, strategy, scheme)
        file === nothing && continue
        row = read_k_row(file, T; tilde)
        local_corr && (row = local_sigma_correction(row, tilde ? nothing : dref))
        push!(curves, curve(row, strategy, scheme, nl; schemes = schemes_sel, nls = nls_sel))
    end
    isempty(curves) && error("No data for the requested selection.")

    return (; curves, qmc, dmft = tilde ? nothing : dref, nk = curves[1].data.nk,
              U, T, t, nmax, nq, tilde, local_corr, nls_sel, strats_sel, schemes_sel)
end

"""
    plot_data(d) -> Figure

Draw, save and display the figure from `load_data`'s result, without reading
any file.
"""
function plot_data(d)
    (; curves, qmc, dmft, U, T, t, tilde, local_corr, schemes_sel) = d
    k_path, s_path = gamma_x_m_path(d.nk)

    # Σ with the local correction of Eq. (8) carries a "corr" superscript.
    Σ = (tilde ? "\\tilde{\\Sigma}" : "\\Sigma") * (local_corr ? "^{\\text{corr}}" : "")
    χ = tilde ? "\\tilde{\\chi}" : "\\chi"
    # In tilde mode the exponents are fixed by hand; raw mode takes them from the data.
    mags = tilde ? (ReΣ = -2, ImΣ = -3, χD = -3, χM = -2) : nothing

    fig = with_theme(slide_theme(HLines = (linewidth = 2,))) do
        fig = Figure(size = (1300, 1000))
        path_axis = (xticks = ([0, π, 2π, (2 + √2)π], [L"\Gamma", L"\text{X}", L"\text{M}", L"\Gamma"]),
                     limits = (0, 2pi + pi*sqrt(2), nothing, nothing))

        # Every curve of field `f` along the path, scaled by a common power of ten.
        function panel!(row, col, f; kw...)
            ys  = [c.data[f][k_path] for c in curves]
            mag = mags !== nothing ? mags[f] :
                  magnitude(ys..., haskey(qmc, f) ? qmc[f].val : Float64[],
                            dmft === nothing ? Float64[] : [dmft[f]])
            s   = 10.0^(-mag)
            ax  = scaled_axis(fig, row, col, mag; path_axis..., kw...)
            tightlimits!(ax, Left(), Right())
            dmft === nothing || draw_dmft!(ax, dmft[f] * s)      # first, under the curves
            for (c, y) in zip(curves, ys)
                lines!(ax, s_path, y .* s; label = c.label, color = c.color, linestyle = c.linestyle)
            end
            haskey(qmc, f) && draw_qmc!(ax, qmc[f].s, qmc[f].val .* s, qmc[f].err .* s)
            return ax
        end

        ax = panel!(2, 1, :ReΣ; title = L"\text{Re } %$Σ", ylabel = L"%$Σ(i\nu = \pi T, k)")
        panel!(2, 2, :ImΣ; title = L"\text{Im } %$Σ")
        panel!(3, 1, :χD;  title = L"%$(χ)_D", ylabel = L"%$χ(i\omega = 0, k)")
        panel!(3, 2, :χM;  title = L"%$(χ)_M")

        # The legend names the schemes when there are several; otherwise the title does.
        scheme = length(schemes_sel) > 1 ? "" : ", \\text{$(SCHEME_NAME[only(schemes_sel)])}"
        Tt, Ut = round(T / t, digits = 4), round(parse(Float64, U) / t, digits = 4)
        figure_title!(fig, L"$T/t=%$(Tt)$, $U/t=%$(Ut)$, $\text{PHS}%$(scheme)$")
        top_legend!(fig, ax)
        fig
    end

    name = figure_name("hubbard_U$(U)", "T$(T)", "nmax$(d.nmax)", "nq$(d.nq)", nls_tag(d.nls_sel),
                       strategies_tag(d.strats_sel), schemes_tag(schemes_sel),
                       tilde ? "tilde" : "raw", local_corr ? "localcorr" : "")
    save_figure(fig, "sigma_chi_vs_q", name)
    return fig
end

# In the REPL, `plot_data(data)` redraws without reading any file, and
# `load_data((; options()..., U = "2.089"))` loads another selection.
data = load_data()
fig  = plot_data(data)
