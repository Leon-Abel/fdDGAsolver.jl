# =============================================================================
# Smallest eigenvalues of 1 - X F_D for all DMFT files, at Ω = 0.
#
# The density-channel 2PI vertex is I_D = F_D (1 - X F_D)⁻¹, with F_D the full
# vertex, X = T · diag_ν Πph(Ω, ν), T the temperature and Πph(Ω, ν) =
# iG(ν) iG(Ω + ν) the stored particle-hole bubble (compute_irreducible_vertex.jl).
# I_D diverges where an eigenvalue λ of 1 - X F_D passes through zero; this is
# also where the generalized susceptibility χ_D = (1/T)(1 - X F_D) Πph is
# singular.
#
# At large ν the eigenvalues go to 1, so the critical one is the smallest. At
# half filling X > 0 and 1 - X F_D is similar to the symmetric 1 - √X F_D √X,
# so the λ are real and are sorted by sign: a negative λ means a divergence
# has been passed.
#
# Output: output/irreducible_vertex/eigenvalues_density.h5 with U, U_str (U as
# spelled in the file names), T and λ (nU × nλ, smallest first).
#
# Usage: julia --project=script script/postprocess/compute_vertex_eigenvalues.jl
# =============================================================================

using fdDGAsolver
using MatsubaraFunctions
using HDF5
using LinearAlgebra

@isdefined(ScriptCommon) || include(joinpath(@__DIR__, "..", "common", "ScriptCommon.jl"))
using .ScriptCommon

nν = 50   # fermionic box (positive frequencies)
nλ = 5    # number of smallest eigenvalues kept

T_scan = "0.5"              # temperature of the U scan, as spelled in the file names
Us = scan_dmft_U(T_scan)    # U of all data/dmft_U<U>_T<T_scan>.h5, sorted
Ts = zeros(length(Us))
λ  = zeros(length(Us), nλ)

for (iU, U) in enumerate(Us)
    (; G, Γ) = load_triqs_data(dmft_file(U, T_scan))
    T  = temperature(meshes(G, Val(1)))
    mν = MatsubaraMesh(T, nν, Fermion)
    Ω  = MatsubaraFrequency(T, 0, Boson)

    F = [Γ(Ω, value(ν), value(νp), tCh, dSp) for ν in mν, νp in mν]
    Π = [G(value(ν)) * G(value(Ω + ν)) for ν in mν]

    Ts[iU]   = T
    λ[iU, :] = sort(real.(eigvals(I - T * Diagonal(Π) * F)))[1:nλ]
    println("U = $U   λ = ", round.(λ[iU, :], sigdigits = 4))
end

mkpath(joinpath(output_dir(), "irreducible_vertex"))
h5open(joinpath(output_dir(), "irreducible_vertex", "eigenvalues_density.h5"), "w") do f
    f["U"]     = parse.(Float64, Us)
    f["U_str"] = Us
    f["T"]     = Ts
    f["λ"]     = λ
    f["nν"]    = nν
end
