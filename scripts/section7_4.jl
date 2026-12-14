# Section 7.4: separable benchmark in twenty dimensions,
#     V(x) = Σᵢ αᵢ(xᵢ² − 1)²,  α₁ = 5,  αᵢ = 1/2 (i ≥ 2),  ε = 1,  f(x) = (1/20) Σᵢ xᵢ.
#
# Separable fields aᵢ(xᵢ) = bᵢ/(1 + xᵢ²)^ℓ, deg bᵢ ≤ 2ℓ + 3: the certificate splits
# into one univariate program per distinct coordinate (α = 5 and α = 1/2) at the
# tilt k/20, and Λ_ℓ(k) = Λ_ℓ^{(5)}(k/20) + 19 Λ_ℓ^{(1/2)}(k/20); the same holds for
# the exact lower bound and the reference.
#
# Part 1: verified bounds and rate bounds for k = 1, 4, 10, 20 and ℓ = 0, …, 4.
# Part 2: samplers at k = 4 from x = (−1, …, −1), K = 10⁴ paths, Δt = 0.002.
#   For separable drift and observable, the Euler scheme in ℝ²⁰ is 20 independent
#   one-dimensional Euler schemes and log ẑ is the sum of their log ẑ, so each
#   20-dimensional path is simulated as 20 independent one-dimensional paths.
#
#     julia --project=. scripts/section7_4.jl          (about 5 minutes)
#
# Writes results/section7_4_bounds.csv and results/section7_4_sampling.csv.

using RationalSOSLD, Random, Printf

const D = 20
const COMPONENTS = ((5, 1), (1 // 2, 19))          # (α, number of coordinates)
const LEVELS = 0:4

vprime(α) = [0, -4α, 0, 4α]
Vf(α) = x -> Float64(α) * (x^2 - 1)^2
Vp(α) = x -> 4Float64(α) * (x^3 - x)
Vpp(α) = x -> 4Float64(α) * (3x^2 - 1)

round_up(q, digits) = Float64(ceil(BigInt, q * big(10)^digits) // big(10)^digits)
round_up_significant(q, n) = (e = floor(Int, log10(Float64(q))); round_up(q, n - 1 - e))

"""Verified level-ℓ field for one coordinate type at tilt k/20: (b, exact bound, SDP seconds)."""
function component_field(α, k, level)
    sol = solve_univariate(vprime(α), [0, 1]; level=level, k=k / D, epsilon=1)
    bound = verified_sup(sol.b, vprime(α), [0, 1]; level=level, k=exact(k) / D, epsilon=1,
                         guess=sol.gamma)
    bound === nothing && error("not verified: α = $α, k = $k, ℓ = $level")
    QQ(sol.b[end]) < 2α || error("not admissible: α = $α, k = $k, ℓ = $level")
    return sol.b, bound, sol.seconds
end

reference_scgf(k) = sum(n * fd_scgf_1d(Vp(α), Vpp(α), x -> x; k=k / D) for (α, n) in COMPONENTS)

# ------------------------------------------------------------ Part 1: bounds
solve_univariate(vprime(5), [0, 1]; level=0, k=0.05, epsilon=1)     # warm-up (compilation)
mkpath("results")
io = open("results/section7_4_bounds.csv", "w")
println(io, "k,level,upper_bound,rate_bound,plain_mc_excess,lambda_reference,lambda_lower,",
            "max_sdp_seconds,upper_bound_exact,lambda_lower_exact")
println("Part 1: rigorous rate bounds 2(Λ_ℓ − Λ̲)")
for k in (1, 4, 10, 20)
    lower = sum(n * rayleigh_lower_bound_1d(vprime(α), [0, 1]; k=exact(k) / D, epsilon=1,
                                            half_width=4, cells=2^15) for (α, n) in COMPONENTS)
    reference = reference_scgf(k)
    plain_excess = reference_scgf(2k) - 2reference
    rates = Float64[]
    for level in LEVELS
        parts = [component_field(α, k, level) for (α, _) in COMPONENTS]
        upper = sum(n * p[2] for ((_, n), p) in zip(COMPONENTS, parts))
        lower < upper || error("bracket inverted at k = $k, ℓ = $level")
        rate = round_up_significant(2(upper - lower), 4)
        push!(rates, rate)
        @printf(io, "%d,%d,%.6f,%.4g,%.4f,%.6f,%.6f,%.3f,%s,%s\n", k, level, round_up(upper, 6), rate,
                plain_excess, reference, Float64(lower), maximum(p[3] for p in parts), upper, lower)
    end
    @printf("  k = %2d  plain MC excess %.3f  rate bounds ℓ = 0..4: %s\n", k, plain_excess,
            join((@sprintf("%.4g", r) for r in rates), ", "))
end
close(io)

# ---------------------------------------------------------- Part 2: sampling
const KTILT, X0, PATHS, DT, T1, T2 = 4, -1.0, 10_000, 0.002, 8.0, 16.0
const TIMES = collect(1.0:16.0)

"""log ẑ (PATHS × length(TIMES)) of the 20-dimensional sampler with separable field `fields[α]`."""
function sample_20d(fields, name)
    logz = zeros(PATHS, length(TIMES))
    coordinate = 0
    for (α, n) in COMPONENTS, _ in 1:n
        coordinate += 1
        logz .+= sample_1d(Vp(α), fields[α], x -> x; k=KTILT / D, epsilon=1, x0=X0, dt=DT,
                           times=TIMES, paths=PATHS, rng=Xoshiro(hash((name, coordinate))))
    end
    return logz
end

# Reference log z_T(x₀) = Σᵢ log z_T^{(i)}(−1), from one-dimensional spectral sums.
log_z_reference = [sum(n * fd_log_z_1d(Vf(α), Vp(α), Vpp(α), x -> x, X0, T; k=KTILT / D)
                       for (α, n) in COMPONENTS) for T in TIMES]

println("Part 2: samplers at k = $KTILT, x = (−1, …, −1), K = $PATHS, Δt = $DT")
io = open("results/section7_4_sampling.csv", "w")
println(io, "sampler,T,relative_std,relative_error_z,rate,rate_lower,rate_upper")
samplers = vcat(["plain Monte Carlo" => Dict(α => (x -> 0.0) for (α, _) in COMPONENTS)],
                ["level $l" => Dict(α => rational_field(component_field(α, KTILT, l)[1], l)[1]
                                    for (α, _) in COMPONENTS) for l in LEVELS])
i1, i2 = findfirst(==(T1), TIMES), findfirst(==(T2), TIMES)
for (name, fields) in samplers
    logz = sample_20d(fields, name)
    rate = second_moment_rate(logz[:, i1], logz[:, i2], T1, T2)
    lo, hi = bootstrap_interval((u, v) -> second_moment_rate(u, v, T1, T2), logz[:, i1], logz[:, i2],
                                Xoshiro(hash(name)))
    for (j, T) in enumerate(TIMES)
        error_z = abs(exp(logmeanexp(logz[:, j]) - log_z_reference[j]) - 1)
        @printf(io, "%s,%g,%.3f,%.4f,%.4f,%.4f,%.4f\n", name, T, relative_std(logz[:, j]), error_z,
                rate, lo, hi)
    end
    flush(io)
    stds = [relative_std(logz[:, j]) for j in eachindex(TIMES)]
    @printf("  %-18s rate %.3f [%.4f, %.4f]  rel. std %.2f (T = 1) … %.1f (T = 16), range [%.2f, %.2f]  error in z₁₆ %.1f%%\n",
            name, rate, lo, hi, stds[1], stds[end], minimum(stds), maximum(stds),
            100 * abs(exp(logmeanexp(logz[:, end]) - log_z_reference[end]) - 1))
end
close(io)
println("wrote results/section7_4_bounds.csv and results/section7_4_sampling.csv")
