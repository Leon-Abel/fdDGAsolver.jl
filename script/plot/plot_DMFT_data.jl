# =============================================================================
# Interactive viewer for the content of a DMFT input or a solver run: the
# single-particle quantities, the asymptotic classes K1 and K2, the core vertex
# and the full vertex, each in its own GLMakie window. Sliders (and the arrow
# keys) step through the frequency a figure is sliced at.
#
# Include the file in the REPL, load a data set, and call the plot functions:
#
#   dmft = load_dmft_data("dmft_U2.089_T0.5.h5")     # a file in data/
#   pa   = load_solver_data("<run>.h5")             # a file in output/parquet_vertex/
#   plot_single_particle(dmft)
#   plot_channels(dmft)
#   plot_core_vertex(dmft)
#   plot_full_vertex(dmft; subtract_bare = true)
#   plot_core_vertex(difference_data(dmft, pa))     # any plot, for DMFT − PA
#
# The labels follow the vertex a data set holds: f (DMFT reference vertex), F
# (full vertex of a solver run) or ΔF (a difference), with classes k, K or ΔK.
# =============================================================================

using CairoMakie
using GLMakie
GLMakie.activate!()
using LaTeXStrings
using MatsubaraFunctions
using fdDGAsolver
using HDF5

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon
@isdefined(PlotStyle) || include(joinpath(@__DIR__, "..", "common", "PlotStyle.jl"))
using .PlotStyle

# -----------------------------------------------------------------------
# Load DMFT data
# -----------------------------------------------------------------------
function load_dmft_data(filename_dmft_partial::String)
    filename_dmft = joinpath(data_dir(), filename_dmft_partial)
    return (; load_triqs_data(filename_dmft)..., source = "DMFT", vertex = :reference);
end

# -----------------------------------------------------------------------
# Load solver data
# -----------------------------------------------------------------------
# A solver written by generate_vertex.jl holds the same objects as a TRIQS file under
# different names, so it is wrapped into the shape `load_triqs_data` returns rather than
# duplicating the plotting code. Two mappings are not one-to-one:
#
#   G0  the solver's own `G0` is the *reference* propagator, which is identically zero
#       for the parquet approximation. The bath propagator that the DMFT file calls G0
#       is the solver's `Gbare`, so that is what is passed through here.
#   Γ   `S.F` carries the same γa/γp/γt → K1/K2 layout, but its core vertex sits in
#       γ.K3, not in F0 — see the note above `plot_core_vertex`.
#
# μ, t1, t2, t3 are not stored in the solver file (only T and U are recoverable, from
# the Matsubara mesh and from F0). Pass them if the figure titles should show them.
function load_solver_data(filename_solver_partial::String; source = "PA", μ = 0.0, t1 = 1.0, t2 = 0.0, t3 = 0.0)
    filename_solver = joinpath(output_dir(), "parquet_vertex", filename_solver_partial)

    G, Gbare, Σ, Γ = h5open(filename_solver, "r") do f
        load_mesh_function(f, "G"),
        load_mesh_function(f, "Gbare"),
        load_mesh_function(f, "Σ"),
        fdDGAsolver.load_vertex(Vertex, f, "F")
    end

    T = MatsubaraFunctions.temperature(meshes(G, Val(1)))
    U = real(Γ.F0.U)

    return (; G, G0 = Gbare, Σ, Γ, occ = compute_occupation(G), params = (; T, U, μ, t1, t2, t3), source,
              vertex = :full)
end

# -----------------------------------------------------------------------
# Difference of two data sets
# -----------------------------------------------------------------------
# `difference_data(dmft, pa)` returns a third data set holding `dmft - pa` in the same
# shape the two loaders above return, so it goes straight into any of the plot
# functions below:
#
#   dmft = load_dmft_data("...h5")
#   pa   = load_solver_data("...h5")
#   plot_channels(difference_data(dmft, pa))
#
# The two sets generally do not share a frequency box — a TRIQS file and a solver run
# rarely agree on the K1, K2 and K3 sizes — so every quantity is subtracted on the
# largest box the two have in common, class by class. Frequencies are matched by value
# rather than by array position, so it does not matter which set carries the larger box.

# The Matsubara boxes are centred on zero and hence nested: at equal temperature the
# smaller of two meshes is contained in the larger one.
smaller_mesh(m1, m2) = N(m1) <= N(m2) ? m1 : m2

# fa - fb on the largest box the two share. Both are read by frequency value, which
# addresses the same physical frequency in either box.
function mesh_difference(
    fa :: MeshFunction{DD},
    fb :: MeshFunction{DD},
    Q  :: DataType = promote_type(eltype(fa.data), eltype(fb.data)),
    )  where {DD}

    ms   = ntuple(d -> smaller_mesh(meshes(fa)[d], meshes(fb)[d]), DD)
    vals = ntuple(d -> [value(p) for p in ms[d]], DD)
    Δ    = MeshFunction(ms...; data_t = Q)

    for idx in CartesianIndices(Δ.data)
        ω      = ntuple(d -> vals[d][idx[d]], DD)
        Δ[idx] = fa[ω...] - fb[ω...]
    end

    return Δ
end

# Δ of the two core vertices, in the shape `core_vertex` returns (see the note there):
# each core is reconstructed from its own vertex first and the two are subtracted only
# afterwards, on the box they share. Taking the difference this late is what keeps it
# exact — the reconstruction is not a plain array lookup but an evaluation, and it
# reaches outside the K3 box for the crossed spin components.
#
# The result is what `plot_core_vertex` draws for a difference data set; the bare
# interaction is already subtracted off both cores, and cancels between them whenever
# the two sets share it.
function difference_core(Γa, Γb, Q :: DataType = promote_type(eltype(Γa), eltype(Γb)))
    core_a, core_b = core_vertex(Γa), core_vertex(Γb)

    # the cores come back as plain arrays; wrapping them makes them addressable by
    # frequency, as everything else here is
    wrap(core, sym) = MeshFunction((core.mΩ, core.mν, core.mν), getproperty(core, sym))
    Δ(sym)          = mesh_difference(wrap(core_a, sym), wrap(core_b, sym), Q)

    Fp_p, Fp_x, Ft_p, Ft_x = Δ(:Fp_p), Δ(:Fp_x), Δ(:Ft_p), Δ(:Ft_x)
    mΩ, mν = meshes(Fp_p, Val(1)), meshes(Fp_p, Val(2))

    return (; Fp_p = Fp_p.data, Fp_x = Fp_x.data, Ft_p = Ft_p.data, Ft_x = Ft_x.data, mΩ, mν)
end

# Δ of two vertices, stored the way the TRIQS files store a vertex: the whole core goes
# into F0 and the γ.K3 are left at zero. Since core = F0 + Σ_r K3_r,
#
#   ΔF = Δcore + Σ_r (ΔK1_r + ΔK2_r + ΔK2'_r)
#
# still holds, so this evaluates as the difference of the two vertices everywhere inside
# the common box. Its bare interaction is zero, the core having been subtracted off.
#
# Note that reading the core back off this object with `core_vertex` is *not* the same as
# `difference_core` above: the crossed spin components are reconstructed through crossing
# relations that reach beyond the common box. That is why a difference data set carries
# its core along ready-made rather than leaving it to be recovered from F0.
function difference_vertex(Γa, Γb,
                           core :: NamedTuple = difference_core(Γa, Γb),
                           Q    :: DataType   = promote_type(eltype(Γa), eltype(Γb)))

    wrap(sym) = MeshFunction((core.mΩ, core.mν, core.mν), Q.(getproperty(core, sym)))
    F0        = RefVertex(0, wrap(:Fp_p), wrap(:Fp_x), wrap(:Ft_p), wrap(:Ft_x))

    # The channels keep their asymptotics only, K3 being zero on the core box. The
    # hierarchy numK1 ≥ numK2 ≥ numK3 survives taking the smaller box class by class,
    # since it holds for both sets separately.
    function Δchannel(γa, γb)
        K3 = MeshFunction(core.mΩ, core.mν, core.mν; data_t = Q)
        set!(K3, 0)

        # qualified: `Channel` is exported by both fdDGAsolver and Base
        return fdDGAsolver.Channel(mesh_difference(γa.K1, γb.K1, Q),
                                   mesh_difference(γa.K2, γb.K2, Q), K3)
    end

    return Vertex(F0, Δchannel(Γa.γp, Γb.γp), Δchannel(Γa.γt, Γb.γt), Δchannel(Γa.γa, Γb.γa))
end

# `source` overrides the label the figure titles carry; by default the two sources are
# spelled out in the order they are subtracted, e.g. "DMFT - PA".
function difference_data(data_a, data_b; source = nothing)
    # the frequency matching above identifies mesh points by their Matsubara *index*,
    # which only refers to the same frequency if both sets are at the same temperature
    Ta = MatsubaraFunctions.temperature(meshes(data_a.G, Val(1)))
    Tb = MatsubaraFunctions.temperature(meshes(data_b.G, Val(1)))
    @assert Ta ≈ Tb "Data sets are at different temperatures ($Ta vs. $Tb), difference is not defined"

    # U only drops out of the core difference if both sets carry the same interaction
    Ua, Ub = data_a.params.U, data_b.params.U
    Ua == Ub || @warn "Data sets have different U ($Ua vs. $Ub); the bare vertex does not cancel in the difference"

    src_a = get(data_a, :source, "")
    src_b = get(data_b, :source, "")
    src   = something(source, isempty(src_a) || isempty(src_b) ? "difference" : "$src_a - $src_b")

    core = difference_core(data_a.Γ, data_b.Γ)

    # the model parameters are carried over from the first set — they are what the
    # figure titles show, and the two sets are only comparable if they agree on them
    return (; G   = mesh_difference(data_a.G,  data_b.G),
              G0  = mesh_difference(data_a.G0, data_b.G0),
              Σ   = mesh_difference(data_a.Σ,  data_b.Σ),
              Γ   = difference_vertex(data_a.Γ, data_b.Γ, core),
              core,
              occ = data_a.occ - data_b.occ,
              params = data_a.params,
              source = src,
              vertex = :difference)
end

# -----------------------------------------------------------------------
# Figure title
# -----------------------------------------------------------------------
# Names the data source ("DMFT" or "PA") ahead of the model parameters, so the two sets
# of figures can be told apart at a glance. `source` is absent for a NamedTuple taken
# straight from `load_triqs_data` instead of through the loaders above, in which case
# the title is just the parameters.
function title_label(data)
    (; T, U, μ, t1, t2) = data.params
    src = get(data, :source, "")

    # the two branches are spelled out rather than composed: interpolating an L-string
    # into another L-string embeds its `$` delimiters and drops the prefix out of math mode
    return isempty(src) ?
        L"T = %$T,\quad U = %$U,\quad \mu = %$μ,\quad t_1 = %$t1,\quad t_2 = %$t2" :
        L"\mathrm{%$src}:\quad T = %$T,\quad U = %$U,\quad \mu = %$μ,\quad t_1 = %$t1,\quad t_2 = %$t2"
end

# -----------------------------------------------------------------------
# Vertex symbols
# -----------------------------------------------------------------------
# Which vertex a data set holds, and hence the letters of the axis labels:
#
#   :reference   DMFT input. Its vertex is the reference vertex f of the fdPA, with
#                asymptotic classes k_1, k_2.
#   :full        a solver run. Its vertex is the full vertex F, with classes K_1, K_2.
#   :difference  from `difference_data`, labelled ΔF, ΔK.
#
# The core is the vertex minus its K1/K2 classes and minus the bare U. `vertex` is
# absent for a NamedTuple taken straight from `load_triqs_data`, which holds DMFT data.
function vertex_symbols(data)
    kind = get(data, :vertex, :reference)
    kind == :reference  && return (F = "f", K = "k")
    kind == :full       && return (F = "F", K = "K")
    kind == :difference && return (F = raw"\Delta F", K = raw"\Delta K")
    error("Unknown vertex kind $kind, expected :reference, :full or :difference")
end

# -----------------------------------------------------------------------
# Figure helpers
# -----------------------------------------------------------------------

# Heatmap coordinates are cell centres, so the limits are padded by half a cell
# to keep the outermost row and column in view.
cell_limits(v) = (Δ = v[2] - v[1]; (v[1] - Δ/2, v[end] + Δ/2))

# The functions drawn are complex: Re solid, Im dashed.
function re_im_lines!(ax, x, re, im; markersize = 6)
    scatterlines!(ax, x, re; markersize, label = L"\mathrm{Re}")
    scatterlines!(ax, x, im; markersize, linestyle = :dash, label = L"\mathrm{Im}")
end

"""
    frequency_slider!(fig, pos, values, name) -> Slider

Slider over the frequencies `values` at grid position `pos`, starting in the
middle, with the current frequency (`name = …π`) written below it. The left and
right arrow keys step it by one frequency.
"""
function frequency_slider!(fig, pos, values, name)
    layout = GridLayout(pos)
    sl = Slider(layout[1, 1]; range = 1:length(values), startvalue = length(values) ÷ 2 + 1,
                width = Relative(0.9), tellwidth = false)
    Label(layout[2, 1], lift(i -> "$name = $(round(values[i] / π, digits = 3))π", sl.value);
          tellwidth = false)
    # set_close_to! snaps to the nearest element of the range, so the ends clamp.
    on(events(fig).keyboardbutton, priority = 10) do event
        event.action in (Keyboard.press, Keyboard.repeat) || return Consume(false)
        event.key == Keyboard.left  && (set_close_to!(sl, sl.value[] - 1); return Consume(true))
        event.key == Keyboard.right && (set_close_to!(sl, sl.value[] + 1); return Consume(true))
        return Consume(false)
    end
    return sl
end

"""
    vertex_heatmaps!(fig, slice, ν_values, sl; symbol, core) -> Vector{Axis}

The four spin and channel components of one Ω slice of a vertex as heatmaps
(Re) in rows 1 and 2, and below them the cuts ν = ν′ of the two t-channel
components (Re and Im) in row 3. `slice` is an Observable of
`(; Fp_p, Fp_x, Ft_p, Ft_x)`, each stored as [ν, ν′], that follows the slider
`sl`. The panels are labelled with `symbol`, marked as the core if `core`.
Returns the four heatmap axes.
"""
function vertex_heatmaps!(fig, slice, ν_values, sl; symbol, core)
    ν_lims = cell_limits(ν_values)
    sub    = core ? ",\\mathrm{core}" : ""
    ticks  = MultiplesTicks(4, π, "π")
    kw     = (AXIS..., xlabel = L"\nu", ylabel = L"\nu'", xticks = ticks, yticks = ticks,
              limits = (ν_lims..., ν_lims...), aspect = DataAspect())

    # Odd columns hold the axes, even columns their colorbars: one each, since the
    # components differ in magnitude.
    axes = map(((:Fp_p, 1, 1, "p", "="), (:Fp_x, 1, 3, "p", "\\times"),
                (:Ft_p, 2, 1, "t", "="), (:Ft_x, 2, 3, "t", "\\times"))) do (f, row, col, ch, sp)
        ax = Axis(fig[row, col]; kw..., title = L"%$(symbol)_{%$(ch)%$(sub)}^{%$(sp)}")
        hm = heatmap!(ax, ν_values, ν_values, lift(s -> real.(s[f]), slice))   # ν along x, ν′ along y
        Colorbar(fig[row, col + 1], hm; width = 12, ticklabelspace = 70.0)
        ax
    end
    colgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 3, 10)

    # A fixed height keeps the cuts from taking an equal share of the figure from
    # the heatmaps, and a fixed tick label width keeps them from jittering when
    # the slider rescales them.
    kw_cut = (AXIS..., xlabel = L"\nu", xticks = ticks, yticklabelspace = 55.0, height = 170,
              limits = (ν_lims, nothing))
    ylabel = core ? L"%$(symbol)_\mathrm{core}" : L"%$(symbol)"
    cuts = map(((:Ft_p, 1, "="), (:Ft_x, 3, "\\times"))) do (f, col, sp)
        ax = Axis(fig[3, col]; kw_cut..., title = L"%$(symbol)_{t%$(sub)}^{%$(sp)}(\nu, \nu)",
                  ylabel = col == 1 ? ylabel : "")
        d  = lift(s -> [s[f][i, i] for i in eachindex(ν_values)], slice)
        re_im_lines!(ax, ν_values, lift(x -> real.(x), d), lift(x -> imag.(x), d))
        on(_ -> reset_limits!(ax), sl.value)      # keeps the ν window, rescales y
        ax
    end
    linkxaxes!(cuts...)
    axislegend(cuts[1]; position = :rt, framevisible = false)
    return axes
end

# -----------------------------------------------------------------------
# Single-particle quantities
# -----------------------------------------------------------------------

# Σ, G and G0 against ν ≥ 0, up to the `nν`-th positive Matsubara frequency
# (`nν = 0`: the whole stored box, ~100 · 2πT).
function plot_single_particle(data_triqs; nν::Int = 5, data_inspector::Bool = false)
    (; T) = data_triqs.params
    G, G0, Σ = data_triqs.G, data_triqs.G0, data_triqs.Σ

    # G, G0 and Σ are stored as i·f (load_triqs.jl), so Re f = imag and Im f = −real
    # of the stored value.
    phys_re(f) = imag.(f.data)
    phys_im(f) = -real.(f.data)
    @info all(f -> maximum(abs, phys_re(f)) == 0, (G, G0, Σ)) ?
          "G, G0, Σ are purely imaginary." : "G, G0, Σ have a real part."

    ν_values = [plain_value(ν) for ν in G.meshes[1]]   # shared by all three
    ν_lims   = nν > 0 ? (0, 2π * T * nν) : nothing      # half a spacing past the nν-th frequency

    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size = (1200, 420), fontsize = 18)
        Label(fig[0, 1:3], title_label(data_triqs), fontsize = 22, tellwidth = false)

        # A fixed tick label width keeps the panels aligned.
        kw   = (AXIS..., xlabel = L"\nu", xticks = MultiplesTicks(5, π, "π"), yticklabelspace = 55.0,
                limits = (ν_lims, (nothing, 1e-10)))
        axes = [Axis(fig[1, i]; kw..., title) for (i, title) in
                enumerate((L"\Sigma(i\nu)", L"G(i\nu)", L"G_0(i\nu)"))]
        linkxaxes!(axes...)
        for (ax, f) in zip(axes, (Σ, G, G0))
            re_im_lines!(ax, ν_values, phys_re(f), phys_im(f); markersize = 9)
        end
        axislegend(axes[1]; position = :rt, framevisible = false)
        fig
    end
    return show_figure(fig; data_inspector)
end

# -----------------------------------------------------------------------
# Asymptotic classes K1 and K2
# -----------------------------------------------------------------------

# K1(Ω) (row 1) and K2(Ω, ν) at the ν picked by the slider (row 2) of the channels
# a, p, t, for |Ω| ≤ nΩ · 2πT (`nΩ = 0`: the whole stored box, ~100 · 2πT).
function plot_channels(data_triqs; nΩ::Int = 20, data_inspector::Bool = false)
    (; T) = data_triqs.params
    Γ     = data_triqs.Γ
    (; K) = vertex_symbols(data_triqs)
    chans = (Γ.γa, Γ.γp, Γ.γt)                        # columns a, p, t

    @info maximum(abs, imag.(Γ.γa.K1.data)) == 0 ?
          "The channels are purely real." : "The channels have an imaginary part."

    Ω_K1 = [plain_value(Ω) for Ω in Γ.γa.K1.meshes[1]]
    Ω_K2 = [plain_value(Ω) for Ω in Γ.γa.K2.meshes[1]]
    ν_K2 = [plain_value(ν) for ν in Γ.γa.K2.meshes[2]]

    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size = (1200, 700), fontsize = 18)
        Label(fig[0, 1:3], title_label(data_triqs), fontsize = 22, tellwidth = false)

        # x fixed to the window; y automatic, since the channels differ in magnitude
        # and the K2 slices rescale with ν. The fixed tick label width keeps the
        # panels aligned and still when they rescale.
        Ω_lims = nΩ > 0 ? (-2π * T * (nΩ + 0.5), 2π * T * (nΩ + 0.5)) : nothing
        kw     = (AXIS..., xlabel = L"\Omega", xticks = MultiplesTicks(5, π, "π"),
                  yticklabelspace = 55.0, limits = (Ω_lims, nothing))
        ax1 = [Axis(fig[1, j]; kw..., title = L"%$(K)_1^%$(r)", ylabel = j == 1 ? L"%$(K)_1" : "")
               for (j, r) in enumerate(("a", "p", "t"))]
        ax2 = [Axis(fig[2, j]; kw..., title = L"%$(K)_2^%$(r)", ylabel = j == 1 ? L"%$(K)_2" : "")
               for (j, r) in enumerate(("a", "p", "t"))]
        linkxaxes!(ax1...)
        linkxaxes!(ax2...)

        sl = frequency_slider!(fig, fig[3, :], ν_K2, "ν")
        for (ax, γ) in zip(ax1, chans)
            re_im_lines!(ax, Ω_K1, real.(γ.K1.data), imag.(γ.K1.data))
        end
        for (ax, γ) in zip(ax2, chans)
            # K2 is stored as [Ω, ν], so a ν slice is a column.
            re_im_lines!(ax, Ω_K2, lift(iν -> real.(γ.K2.data[:, iν]), sl.value),
                                   lift(iν -> imag.(γ.K2.data[:, iν]), sl.value))
            on(_ -> reset_limits!(ax), sl.value)      # keeps the Ω window, rescales y
        end
        axislegend(ax1[1]; position = :rt, framevisible = false)
        fig
    end
    return show_figure(fig; data_inspector)
end

# -----------------------------------------------------------------------
# Core vertex — fully 2PI + K3 in all channels
# -----------------------------------------------------------------------
# The core is the same object for both data sources, but they park it in opposite
# slots: TRIQS fills F0 (Fp_p, Fp_x, Ft_p, Ft_x) and leaves γ.K3 empty, while a solver
# run has F0 = the bare RefVertex and carries everything in γa.K3 / γp.K3 / γt.K3.
# Zeroing the K1/K2 asymptotics and evaluating what is left therefore reconstructs it
# the same way in both cases, as F0 + Σ_r K3_r.
#
# The bare interaction is subtracted because F0(Ω, ν, ν', Ch, Sp) already carries ±U.
# On DMFT data this reproduces the stored F0 arrays exactly; on a parquet-approximation
# solver, where the 2PI vertex *is* the bare U, what remains is Σ_r K3_r.
#
# Evaluation runs over the K3 grid of whichever of the two actually holds the data —
# 47x32x32 for the TRIQS files, and the solver's own (larger) K3 box for a solver run.
function core_vertex(Γ)
    Γ_core = copy(Γ)
    for γ in (Γ_core.γa, Γ_core.γp, Γ_core.γt)
        set!(γ.K1, 0)
        set!(γ.K2, 0)
    end

    ref = fdDGAsolver.numK3(Γ.F0)[1] >= fdDGAsolver.numK3(Γ.γp)[1] ? Γ.F0.Fp_p : Γ.γp.K3
    mΩ, mν = meshes(ref, Val(1)), meshes(ref, Val(2))
    Ωs, νs = [value(p) for p in mΩ], [value(p) for p in mν]

    ev(Ch, Sp) = [Γ_core(Ω, ν, νp, Ch, Sp) - fdDGAsolver.bare_vertex(Γ.F0, Ch, Sp)
                  for Ω in Ωs, ν in νs, νp in νs]

    return (; Fp_p = ev(pCh, pSp), Fp_x = ev(pCh, xSp),
              Ft_p = ev(tCh, pSp), Ft_x = ev(tCh, xSp), mΩ, mν)
end

# The core vertex at the Ω picked by the slider.
function plot_core_vertex(data_triqs; data_inspector::Bool = false)
    # A data set may carry its core ready-made: `difference_data` does, since the
    # difference of two cores has to be taken before they are packed into a vertex.
    core = haskey(data_triqs, :core) ? data_triqs.core : core_vertex(data_triqs.Γ)
    # Real in one parametrization implies real in all of them.
    @info maximum(abs, imag.(core.Ft_p)) == 0 ?
          "The core vertex is purely real." : "The core vertex has an imaginary part."

    Ω_values = [plain_value(Ω) for Ω in core.mΩ]
    ν_values = [plain_value(ν) for ν in core.mν]

    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size = (1000, 1050), fontsize = 18)
        Label(fig[0, 1:4], title_label(data_triqs), fontsize = 22, tellwidth = false)
        sl    = frequency_slider!(fig, fig[4, :], Ω_values, "Ω")
        slice = lift(iΩ -> (; (f => getproperty(core, f)[iΩ, :, :] for f in (:Fp_p, :Fp_x, :Ft_p, :Ft_x))...),
                     sl.value)
        vertex_heatmaps!(fig, slice, ν_values, sl; symbol = vertex_symbols(data_triqs).F, core = true)
        fig
    end
    return show_figure(fig; data_inspector)
end

# -----------------------------------------------------------------------
# Full vertex — core plus the K1 and K2 asymptotics of all channels
# -----------------------------------------------------------------------
# The full vertex in the parametrization of channel Ch is
#
#   F(Ω, ν, ν') = F0(Ω, ν, ν') + ∑_r [K1_r + K2_r + K2'_r + K3_r],   r ∈ {a, p, t},
#
# each Φ_r = K1_r + K2_r + K2'_r + K3_r being read at the frequencies converted to its own
# parametrization. F0 is the bare interaction (+U for parallel, -U for crossed spins),
# plus the core for the TRIQS files, which park it there (see the note above `core_vertex`).
#
# At fixed Ω the asymptotics of the channel Ch itself are a constant offset (K1) and
# stripes ν = const and ν' = const (K2, K2'); those of the two other channels run along
# the diagonal and the anti-diagonal of the (ν, ν') plane, since their transfer frequency
# is ν' - ν or Ω + ν + ν'. Unlike the core, none of this is confined to the K3 box.

# Returns `F(Ω, ν, ν', sym, Ch, Sp)`, the full vertex at one frequency point. `sym` names
# the matching field of a core (:Fp_p, :Fp_x, :Ft_p, :Ft_x) and is only read for a
# difference data set: its core comes ready-made, and adding it to the asymptotics is
# exact, while reading the crossed components back off its F0 is not (see the note
# above `difference_vertex`). The core is zero outside its box, as the MeshFunction
# lookup returns zero out of bounds.
function full_vertex_evaluator(data)
    Γ = data.Γ

    if haskey(data, :core)
        core = data.core
        wrap(s) = MeshFunction((core.mΩ, core.mν, core.mν), getproperty(core, s))
        cores   = (; Fp_p = wrap(:Fp_p), Fp_x = wrap(:Fp_x), Ft_p = wrap(:Ft_p), Ft_x = wrap(:Ft_x))
        return (Ω, ν, νp, sym, Ch, Sp) -> getproperty(cores, sym)(Ω, ν, νp) + Γ(Ω, ν, νp, Ch, Sp; F0 = false)
    end

    return (Ω, ν, νp, sym, Ch, Sp) -> Γ(Ω, ν, νp, Ch, Sp)
end

# The box on which the core is stored, chosen as in `core_vertex`: the F0 box for TRIQS
# data, the K3 box for a solver run. For a solver run the K3 of the other two channels
# live on their own parametrizations, so in the (ν, ν') plane of Ch the box only bounds
# the K3 of Ch itself.
function core_box(data)
    haskey(data, :core) && return data.core.mΩ, data.core.mν

    Γ   = data.Γ
    ref = fdDGAsolver.numK3(Γ.F0)[1] >= fdDGAsolver.numK3(Γ.γp)[1] ? Γ.F0.Fp_p : Γ.γp.K3
    return meshes(ref, Val(1)), meshes(ref, Val(2))
end

# The full vertex at the Ω picked by the slider, on a box larger than the core so
# the asymptotics around it are visible. By default this is the K2 box of the p
# channel (147x100 for the TRIQS files); `nΩ` and `nν` replace it by a box with that
# many positive bosonic / fermionic Matsubara frequencies. The box grows as nν², so a
# slice is evaluated only when the slider reaches it, and cached.
#
# `subtract_bare = true` removes the bare interaction ±U. The core box is drawn as a
# dashed square while Ω lies inside it.
function plot_full_vertex(data_triqs; nΩ::Union{Nothing, Int} = nothing, nν::Union{Nothing, Int} = nothing,
                          subtract_bare::Bool = false, data_inspector::Bool = false)
    Γ = data_triqs.Γ
    F = full_vertex_evaluator(data_triqs)
    T = MatsubaraFunctions.temperature(meshes(data_triqs.G, Val(1)))

    mΩ = isnothing(nΩ) ? meshes(Γ.γp.K2, Val(1)) : MatsubaraMesh(T, nΩ, Boson)
    mν = isnothing(nν) ? meshes(Γ.γp.K2, Val(2)) : MatsubaraMesh(T, nν, Fermion)
    Ωs = [value(p) for p in mΩ]
    νs = [value(p) for p in mν]
    bare(Ch, Sp) = subtract_bare ? fdDGAsolver.bare_vertex(Γ.F0, Ch, Sp) : 0

    # One Ω slice of the four components, each as (core field, channel, spin).
    cache = Dict{Int, Any}()
    slice(iΩ) = get!(cache, iΩ) do
        ev(sym, Ch, Sp) = [F(Ωs[iΩ], ν, νp, sym, Ch, Sp) - bare(Ch, Sp) for ν in νs, νp in νs]
        (; Fp_p = ev(:Fp_p, pCh, pSp), Fp_x = ev(:Fp_x, pCh, xSp),
           Ft_p = ev(:Ft_p, tCh, pSp), Ft_x = ev(:Ft_x, tCh, xSp))
    end

    Ω_values = [plain_value(Ω) for Ω in mΩ]
    ν_values = [plain_value(ν) for ν in mν]

    # Outline of the core box, at the cell edges.
    mΩ_core, mν_core = core_box(data_triqs)
    Ω_core = maximum(abs(plain_value(Ω)) for Ω in mΩ_core)
    ν_core = maximum(abs(plain_value(ν)) for ν in mν_core) + (ν_values[2] - ν_values[1]) / 2
    box_x  = [-ν_core, ν_core, ν_core, -ν_core, -ν_core]
    box_y  = [-ν_core, -ν_core, ν_core, ν_core, -ν_core]

    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size = (1000, 1050), fontsize = 18)
        Label(fig[0, 1:4], title_label(data_triqs), fontsize = 22, tellwidth = false)
        sl      = frequency_slider!(fig, fig[4, :], Ω_values, "Ω")
        current = lift(slice, sl.value)
        @info maximum(abs, imag.(current[].Ft_p)) == 0 ?
              "The full vertex is purely real at the initial Ω." : "The full vertex has an imaginary part at the initial Ω."

        axes    = vertex_heatmaps!(fig, current, ν_values, sl; symbol = vertex_symbols(data_triqs).F, core = false)
        in_core = lift(iΩ -> abs(Ω_values[iΩ]) <= Ω_core + 1e-10, sl.value)
        for ax in axes
            lines!(ax, box_x, box_y; color = :white, linestyle = :dash, linewidth = 1, visible = in_core)
        end
        fig
    end
    return show_figure(fig; data_inspector)
end

# TRIQS only supplies the vertex in the t-channel parametrization.
# The p-channel parametrization is derived from the t-channel parametrization:
#   ω_t = ω_p - ν - ν'
# Therefore a p-channel grid point can only have data if
#   |ω_p - ν - ν'| ≤ ω_max

# K2 classes have peak at ω = 0.
