# Section 7.2, Table 1 and the numbers in the text: asymmetric double well, k = 1.
#
#     julia --project=. scripts/section7_2_bounds.jl          (about 3 minutes)
#
# Writes results/table1.csv and results/section7_2_text.csv.

include("asymmetric_double_well.jl")
using Printf

# Displayed bounds are rounded outward, so that every printed digit is still a bound.
round_up(q, digits) = Float64(ceil(BigInt, q * big(10)^digits) // big(10)^digits)
round_down(q, digits) = Float64(floor(BigInt, q * big(10)^digits) // big(10)^digits)
round_up_significant(q, n) = (e = floor(Int, log10(Float64(q))); round_up(q, n - 1 - e))

# Warm-up solve, so that the reported SDP times do not include compilation.
solve_univariate(vprime_coefficients(4), F; level=LEVEL, k=1, epsilon=1)

mkpath("results")
table = open("results/table1.csv", "w")
println(table, "alpha,barrier_deep,lambda_reference,lambda_lower,lambda_upper_level6,",
               "lambda_upper_level0,rate_bound_level6,lambda_lower_exact,lambda_upper_level6_exact,",
               "lambda_upper_level0_exact")
text = open("results/section7_2_text.csv", "w")
println(text, "alpha,log_contrast_exact,relative_width,sdp_seconds,plain_mc_excess,",
              "reference_rate_level6,rate_ratio_level6,gap_level0,rate_bound_level0,",
              "log_contrast_stage2,gamma_stage2,rate_bound_stage2")

println("Table 1 (k = 1): α, ΔV₋, Λ(1) reference, rigorous bracket, ℓ = 0 bound, rate bound")
for α in ALPHAS
    xminus, x0, xplus = critical_points(α)
    barrier = V(α)(x0) - V(α)(xminus)

    # Rigorous bracket: exact Rayleigh lower bound and verified level-6 upper bound.
    lower = rayleigh_lower_bound_1d(vprime_coefficients(α), F; k=1, epsilon=1,
                                    half_width=3, cells=2^16)
    stage1, b2 = sos_fields(α)
    upper6 = verify_field(α, stage1.b; guess=stage1.gamma)
    level0 = solve_univariate(vprime_coefficients(α), F; level=0, k=1, epsilon=1)
    upper0 = verify_field(α, level0.b; level=0, guess=level0.gamma)
    lower < upper6 || error("bracket inverted at α = $α")

    # Reference values (finite differences, not rigorous).
    reference = fd_scgf_1d(Vp(α), Vpp(α), x -> x; k=1)
    plain_excess = fd_scgf_1d(Vp(α), Vpp(α), x -> x; k=2) - 2reference
    a1, da1 = rational_field(stage1.b, LEVEL)
    reference_rate = fd_second_moment_rate_1d(Vp(α), Vpp(α), x -> x, a1, da1; k=1) - 2reference
    contrast = fd_log_contrast_1d(V(α), Vp(α), Vpp(α), x -> x, xminus, xplus; k=1)

    # Second stage: maximal log-contrast at γ = SDP value + 10⁻², verified exactly.
    gamma2 = verify_field(α, b2; guess=stage1.gamma + 1e-2)
    a2, _ = rational_field(b2, LEVEL)

    rate6 = 2(upper6 - lower)
    @printf(table, "%d,%.1f,%.5f,%.5f,%.5f,%.5f,%.1e,%s,%s,%s\n", α, barrier, reference,
            round_down(lower, 5), round_up(upper6, 5), round_up(upper0, 5),
            round_up_significant(rate6, 2), lower, upper6, upper0)
    @printf(text, "%d,%.2f,%.3e,%.2f,%.4f,%.3e,%.2f,%.3e,%.4f,%.2f,%.12f,%.3e\n", α, contrast,
            Float64((upper6 - lower) / lower), stage1.seconds, plain_excess, reference_rate,
            Float64(rate6) / reference_rate, Float64(upper0 - lower), Float64(2(upper0 - lower)),
            log_contrast(a2, xminus, xplus), Float64(gamma2), Float64(2(gamma2 - lower)))
    @printf("  α = %2d  ΔV₋ = %4.1f  Λ = %.5f  [%.5f, %.5f]  ℓ=0: %.5f  rate bound %.1e\n",
            α, barrier, reference, round_down(lower, 5), round_up(upper6, 5),
            round_up(upper0, 5), round_up_significant(rate6, 2))
end
close(table)
close(text)
println("wrote results/table1.csv and results/section7_2_text.csv")
