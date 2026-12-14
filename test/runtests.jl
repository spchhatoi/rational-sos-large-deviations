# Fast checks, mostly on the Ornstein–Uhlenbeck process V(x) = x²/2, f(x) = x, ε = k = 1,
# where Λ = εk² = 1, the optimal field is a⋆ = εk, and
#     log z_T(0) = εk²T − εk²(2(1 − e^{−T}) − (1 − e^{−2T})/2)        (Example 6).
using RationalSOSLD, Random, Test

@testset "RationalSOSLD" begin
    @testset "exact univariate certificate" begin
        # Table 1, α = 4, ℓ = 0: the verified bound, rounded up to 5 digits, is 0.84499.
        vp = [2, -16, 0, 16]
        s = solve_univariate(vp, [0, 1]; level=0, k=1, epsilon=1)
        bound = verified_sup(s.b, vp, [0, 1]; level=0, k=1, epsilon=1, guess=s.gamma)
        @test bound !== nothing && ceil(BigInt, bound * 10^5) == 84499
        # The exact field a = 1 gives G a ≡ 1, so its verified sup is the first grid point above 1.
        @test verified_sup([1], [0, 1], [0, 1]; level=0, k=1, epsilon=1, guess=1.0) == 1 + QQ(1, 10^12)
        # A field with the wrong leading behaviour (a = 2x, so V − 2ψ is not confining) is rejected.
        @test verified_sup([0, 2], [0, 1], [0, 1]; level=0, k=1, epsilon=1, guess=1.0) === nothing
    end

    @testset "exact lower bounds" begin
        lower = rayleigh_lower_bound_1d([0, 1], [0, 1]; k=1, epsilon=1, half_width=8, cells=2^10)
        @test lower isa QQ && 0.99 < lower <= 1
        # Two independent OU coordinates with f = x₁: Λ = 1 again.
        grad_v = (poly2([(1, 0)], [1]), poly2([(0, 1)], [1]))
        lower2 = rayleigh_lower_bound_2d(grad_v, poly2([(1, 0)], [1]); k=1, epsilon=1,
                                         half_width=8, cells=48)
        @test lower2 isa QQ && 0.9 < lower2 <= 1
    end

    @testset "exact bivariate certificate" begin
        grad_v = (poly2([(1, 0)], [1]), poly2([(0, 1)], [1]))
        f = poly2([(1, 0)], [1])
        D = poly2([(0, 0)], [1])
        v = RationalSOSLD.verify_bivariate(poly2([(0, 0)], [1]), poly2(NTuple{2,Int}[], Int[]), D,
                                           grad_v, f; k=1, epsilon=1, float_bound=1.0)
        @test v !== nothing && 1 < v.bound <= 1 + 1e-7
        @test RationalSOSLD.verify_bivariate(poly2([(0, 0)], [1]), poly2(NTuple{2,Int}[], Int[]), D,
                                             grad_v, f; k=1, epsilon=1, float_bound=0.9,
                                             shifts=(1, 10)) === nothing
    end

    @testset "references and samplers" begin
        T = 2.0
        exact_log_z = T - (2(1 - exp(-T)) - (1 - exp(-2T)) / 2)
        @test isapprox(fd_scgf_1d(x -> x, x -> 1.0, x -> x; k=1, L=10.0), 1; atol=1e-6)
        @test isapprox(fd_log_z_1d(x -> x^2 / 2, x -> x, x -> 1.0, x -> x, 0.0, T; k=1, L=10.0),
                       exact_log_z; atol=1e-4)
        rng = Xoshiro(1)
        # With a = a⋆ the estimator is e^{T} e^{−X_T}: unbiased, small relative error.
        logz = sample_1d(x -> x, x -> 1.0, x -> x; k=1, epsilon=1, x0=0.0, dt=1e-3,
                         times=[1.0, T], paths=4000, rng=rng)
        @test isapprox(logmeanexp(logz[:, 2]), exact_log_z; atol=0.05)
        logz = cloning_1d(x -> x, x -> x; k=1, epsilon=1, x0=0.0, dt=1e-3, times=[T],
                          clones=4000, rng=rng)
        @test isapprox(logz[1], exact_log_z; atol=0.1)
    end
end
