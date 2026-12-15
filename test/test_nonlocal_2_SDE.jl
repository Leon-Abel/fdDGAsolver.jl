using fdDGAsolver
using MatsubaraFunctions
using StaticArrays
using Test

# Each level of the nested vertex F → F.F0 → … must contribute only its own
# channels to the SDE. A wrapper with zero channels around a vertex with
# non-zero channels therefore has zero SDE kernels, and the SDE of the wrapper
# (which recurses into the vertex) equals the SDE of the vertex itself.
# Regression test for the double counting of F.F0's channels that came from
# writing the kernels as F(…; only Φ_r) - F.F0(…; only Φ_r).
@testset "NL2 SDE: one level, own channels only" begin
    using MPI
    MPI.Init()

    T, U, μ, t1 = 0.5, 2.0, 0.0, 1.0

    nmax = 2
    nG  = 4nmax
    nK1 = 3nmax
    nK2 = (nmax, nmax)
    nK3 = (nmax, nmax)

    k1 = 2pi * SVector(1., 0.)
    k2 = 2pi * SVector(0., 1.)
    mK_G = BrillouinZoneMesh(BrillouinZone(6, k1, k2))
    mK_Γ = BrillouinZoneMesh(BrillouinZone(3, k1, k2))

    S = parquet_solver_hubbard_parquet_approximation_NL2(nG, nK1, nK2, nK3, mK_G, mK_Γ; T, U, μ, t1)
    init_sym_grp!(S)

    # Non-zero channels and propagator (random data: the identity tested here
    # does not depend on the values), and the bubbles built from that G
    unflatten!(S, rand(ComplexF64, length(flatten(S))))
    S.G.data .= rand(ComplexF64, size(S.G.data))
    bubbles!(S)

    inner   = S.F
    wrapper = NL2_Vertex(inner, T, nK1, nK2, nK3, mK_Γ)

    # the wrapper's own kernels vanish
    fdDGAsolver.SDE_channel_L_pp!(S.Lpp, S.Πpp, wrapper, S.SGpp[2]; mode = S.mode)
    fdDGAsolver.SDE_channel_L_ph!(S.Lph, S.Πph, wrapper, S.SGph[2]; mode = S.mode)
    @test maximum(abs, S.Lpp.data) == 0
    @test maximum(abs, S.Lph.data) == 0

    # ... and the inner vertex's do not (the test above is not trivial)
    fdDGAsolver.SDE_channel_L_pp!(S.Lpp, S.Πpp, inner, S.SGpp[2]; mode = S.mode)
    fdDGAsolver.SDE_channel_L_ph!(S.Lph, S.Πph, inner, S.SGph[2]; mode = S.mode)
    @test maximum(abs, S.Lpp.data) > 0
    @test maximum(abs, S.Lph.data) > 0

    # SDE[wrapper](G) = SDE[inner](G)
    Σ_wrapper = fdDGAsolver.SDE!(copy(S.Σ) * 0, S.G, S.Πpp, S.Πph, S.Lpp, S.Lph, wrapper, S.SGΣ, S.SGpp[2], S.SGph[2]; mode = S.mode)
    Σ_inner   = fdDGAsolver.SDE!(copy(S.Σ) * 0, S.G, S.Πpp, S.Πph, S.Lpp, S.Lph, inner,   S.SGΣ, S.SGpp[2], S.SGph[2]; mode = S.mode)
    @test absmax(Σ_wrapper - Σ_inner) < 1e-10
end
