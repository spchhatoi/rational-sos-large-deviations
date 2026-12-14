# Section 7.3, Table 2 (empirical rates): samplers with the verified fields of
# section7_3_bounds.jl and plain Monte Carlo, started at x = (0, 0) with
# Δt = 0.005 and K = 2·10⁴ paths. The growth rate of the relative second moment
# is estimated from T₁ = 8 and T₂ = 32 with a 95% bootstrap interval; the
# per-sample relative standard deviation is reported at T = 32.
#
#     julia --project=. scripts/section7_3_sampling.jl          (about 6 minutes)
#
# Reads results/fields_7_3.csv, writes results/table2_sampling.csv.

using RationalSOSLD, Random, Printf

const EPS, K = 0.5, 0.5
const DT, PATHS, T1, T2 = 0.005, 20_000, 8.0, 32.0

grad_v(x1, x2) = (x1^3 - x1 + 0.25 * (x1 - x2), x2^3 - x2 + 0.25 * (x2 - x1))
f(x1, x2) = (x1 + x2) / 2

"""Float64 closure for the field a = (b₁, b₂)/θ^ℓ read from results/fields_7_3.csv."""
function read_field(level)
    terms = (Tuple{Int,Int,Float64}[], Tuple{Int,Int,Float64}[])
    for line in readlines("results/fields_7_3.csv")[2:end]
        l, component, i, j, c = split(line, ",")
        parse(Int, l) == level || continue
        num, den = parse.(BigInt, split(c, "/"))
        push!(terms[parse(Int, component)], (parse(Int, i), parse(Int, j), Float64(num // den)))
    end
    p(t, x, y) = sum(c * x^i * y^j for (i, j, c) in t; init=0.0)
    return (x, y) -> (theta = (1 + x^2 + y^2)^level; (p(terms[1], x, y) / theta, p(terms[2], x, y) / theta))
end

table = open("results/table2_sampling.csv", "w")
println(table, "sampler,rate,rate_lower,rate_upper,relative_std_T32,scgf_estimate")
samplers = vcat(["level $l" => read_field(l) for l in 0:5],
                ["plain Monte Carlo" => ((x, y) -> (0.0, 0.0))])
for (name, a) in samplers
    rng = Xoshiro(hash(name))
    logz = sample_2d(grad_v, a, f; k=K, epsilon=EPS, x0=(0.0, 0.0), dt=DT, times=[T1, T2],
                     paths=PATHS, rng=rng)
    rate = second_moment_rate(logz[:, 1], logz[:, 2], T1, T2)
    lo, hi = bootstrap_interval((u, v) -> second_moment_rate(u, v, T1, T2), logz[:, 1], logz[:, 2], rng)
    @printf(table, "%s,%.4f,%.4f,%.4f,%.3f,%.5f\n", name, rate, lo, hi, relative_std(logz[:, 2]),
            scgf_estimate(logz[:, 1], logz[:, 2], T1, T2))
    flush(table)
    @printf("  %-18s rate %.4f [%.4f, %.4f]   relative std at T = 32: %.2f\n",
            name, rate, lo, hi, relative_std(logz[:, 2]))
end
close(table)
println("wrote results/table2_sampling.csv")
