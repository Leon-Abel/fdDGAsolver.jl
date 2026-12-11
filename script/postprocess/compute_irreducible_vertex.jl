# =============================================================================
# Density-channel 2PI vertex I_D of the DMFT data.
#
# Inverts the t-channel Bethe-Salpeter equation in the density component
# D = 2·pSp + xSp. At fixed bosonic Ω, as matrices in (ν, ν′):
#
#   F_D = I_D - I_D X F_D,   X = T · diag_ν Πph(Ω, ν)
#   ⇒  I_D = F_D (1 - X F_D)⁻¹
#
# F_D is the full vertex, T the temperature and Πph(Ω, ν) = iG(ν) iG(Ω + ν)
# the stored particle-hole bubble (bubble.jl). The sign is the one of the t
# channel in BSE_templates.jl.
#
# F_D is evaluated on a fermionic box of nν positive frequencies, larger than
# the core box; outside the core it is U + K1 + K2 of all channels. Only the
# inner nν_store frequencies are saved, since the truncated inversion is least
# accurate near the box edge.
#
# Output: output/irreducible_vertex/<filename>, holding I_D and F_D as
# MeshFunctions over (Ω, ν, ν′) (read with load_mesh_function) and params.
#
# Usage: julia --project=script script/postprocess/compute_irreducible_vertex.jl [files...]
#   files are names in data/; without them, the U scan data/dmft_U<U>_T0.5.h5.
# =============================================================================

using fdDGAsolver
using MatsubaraFunctions
using HDF5
using LinearAlgebra

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

nν       = 50                           # fermionic box of the inversion (positive frequencies)
nν_store = 16                           # fermionic box that is saved (the core box)

function compute_irreducible_vertex(filename)
    (; G, Γ, params) = load_triqs_data(joinpath(data_dir(), filename))
    T = temperature(meshes(G, Val(1)))

    mΩ       = meshes(Γ.F0.Ft_p, Val(1))           # bosonic core box
    mν       = MatsubaraMesh(T, nν, Fermion)
    mν_store = MatsubaraMesh(T, nν_store, Fermion)
    inner    = (nν - nν_store) .+ (1:2nν_store)    # positions of mν_store inside mν

    # bubble Πph(Ω, ν) = iG(ν) iG(Ω + ν); bubbles! fills Πpp as well, which is unused
    Πpp = MeshFunction(mΩ, mν; data_t = eltype(G.data))
    Πph = copy(Πpp)
    fdDGAsolver.bubbles!(Πpp, Πph, G)

    F_D = MeshFunction(mΩ, mν_store, mν_store; data_t = eltype(Γ))
    I_D = copy(F_D)

    for (iΩ, Ω) in enumerate(mΩ)
        F = [Γ(value(Ω), value(ν), value(νp), tCh, dSp) for ν in mν, νp in mν]
        X = T * Diagonal(Πph.data[iΩ, :])

        F_D.data[iΩ, :, :] = F[inner, inner]
        I_D.data[iΩ, :, :] = (F / (I - X * F))[inner, inner]
    end

    # at half filling the vertex is real
    println("max |Im I_D| = ", maximum(abs.(imag.(I_D.data))))

    mkpath(joinpath(output_dir(), "irreducible_vertex"))
    h5open(joinpath(output_dir(), "irreducible_vertex", filename), "w") do f
        save!(f, "I_D", I_D)
        save!(f, "F_D", F_D)
        f["nν"] = nν
        for (key, val) in pairs(params)
            f["params/$key"] = val
        end
    end
end

filenames = isempty(ARGS) ? [dmft_basename(U, "0.5") for U in scan_dmft_U("0.5")] : ARGS
for filename in filenames
    println(filename)
    @time compute_irreducible_vertex(filename)
end
