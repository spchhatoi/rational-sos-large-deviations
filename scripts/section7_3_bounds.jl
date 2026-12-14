# Section 7.3, Table 2 (bounds): two interacting particles,
#     V(x) = Σᵢ ¼(xᵢ² − 1)² + κ/4 (x₁ − x₂)²,  f(x) = (x₁ + x₂)/2,  ε = κ = k = 1/2.
#
#   * hierarchy (30) over gradient fields, deg b ≤ 2ℓ + 2, N = 0, ℓ = 0, …, 5,
#     each bound verified exactly (curl projection + Gram rounding);
#   * exact Rayleigh lower bound Λ̲ (piecewise bilinear, 1024² cells on [−3, 3]²);
#   * finite-difference reference Λ(0.5) and plain Monte Carlo excess Λ(1) − 2Λ(0.5).
#
#     julia --project=. scripts/section7_3_bounds.jl          (about 25 minutes)
#
# Writes results/table2_bounds.csv and the exact verified fields to
# results/fields_7_3.csv (used by section7_3_sampling.jl).

using RationalSOSLD, Printf

const EPS, KAPPA, K = 1 // 2, 1 // 2, 1 // 2
const LEVELS = 0:5

# Exact data for the verification: ∂ᵢV = xᵢ³ − xᵢ + κ/2 (xᵢ − xⱼ), f = (x₁ + x₂)/2.
grad_v_exact = (poly2([(3, 0), (1, 0), (0, 1)], [1, -1 + KAPPA / 2, -KAPPA / 2]),
                poly2([(0, 3), (0, 1), (1, 0)], [1, -1 + KAPPA / 2, -KAPPA / 2]))
f_exact = poly2([(1, 0), (0, 1)], [1 // 2, 1 // 2])

# The same data as functions, for the SDP (polynomial variables) and the reference.
grad_v(x1, x2) = (x1^3 - x1 + 0.25 * (x1 - x2), x2^3 - x2 + 0.25 * (x2 - x1))
laplacian_v(x1, x2) = 3x1^2 + 3x2^2 - 2 + 0.5
f(x1, x2) = (x1 + x2) / 2

round_up(q, digits) = Float64(ceil(BigInt, q * big(10)^digits) // big(10)^digits)
round_up_significant(q, n) = (e = floor(Int, log10(Float64(q))); round_up(q, n - 1 - e))

println("reference values (finite differences) ...")
reference = fd_scgf_2d(grad_v, laplacian_v, f; k=0.5, epsilon=0.5)
plain_excess = fd_scgf_2d(grad_v, laplacian_v, f; k=1.0, epsilon=0.5) - 2reference
@printf("  Λ(0.5) = %.6f,  plain Monte Carlo excess Λ(1) − 2Λ(0.5) = %.4f\n", reference, plain_excess)

println("exact Rayleigh lower bound (1024² cells, about 8 minutes) ...")
lower_seconds = @elapsed lower = rayleigh_lower_bound_2d(grad_v_exact, f_exact; k=K, epsilon=EPS,
                                                         half_width=3, cells=1024)
@printf("  Λ̲ = %.7f  (%.0f s)\n", Float64(lower), lower_seconds)

solve_bivariate(grad_v, f; level=0, k=0.5, epsilon=0.5)      # warm-up (compilation)

mkpath("results")
table = open("results/table2_bounds.csv", "w")
println(table, "level,sdp_value,upper_bound,rate_bound,gram_size,sdp_seconds,verify_seconds,",
               "upper_bound_exact,lambda_lower_exact,lambda_reference,plain_mc_excess")
fields = open("results/fields_7_3.csv", "w")
println(fields, "level,component,i,j,coefficient")
for level in LEVELS
    sol = solve_bivariate(grad_v, f; level=level, k=0.5, epsilon=0.5)
    verify_seconds = @elapsed v = certify_bivariate(sol, grad_v_exact, f_exact;
                                                    level=level, k=K, epsilon=EPS)
    lower < v.bound || error("bracket inverted at level $level")
    rate = 2(v.bound - lower)
    @printf(table, "%d,%.9f,%.5f,%.3g,%d,%.2f,%.2f,%s,%s,%.7f,%.4f\n", level, sol.gamma,
            round_up(v.bound, 5), round_up_significant(rate, 3), v.gram_size, sol.seconds,
            verify_seconds, v.bound, lower, reference, plain_excess)
    flush(table)
    for (component, b) in ((1, v.b1), (2, v.b2)), ((i, j), c) in sort(collect(b))
        println(fields, level, ",", component, ",", i, ",", j, ",", c.num, "/", c.den)
    end
    flush(fields)
    @printf("  ℓ = %d  Λ_ℓ ≤ %.5f  rate bound %.3g  (SDP %.1f s, verification %.1f s)\n",
            level, round_up(v.bound, 5), round_up_significant(rate, 3), sol.seconds, verify_seconds)
end
close(table)
close(fields)
println("wrote results/table2_bounds.csv and results/fields_7_3.csv")
