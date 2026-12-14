# Section 7.2, sampler comparison at equal cost: K = 2000 paths or clones,
# Δt = 10⁻³, T = 32, 10 independent runs per sampler and α, all started at x₋.
#
#   * importance sampling with the stage-1 and the stage-2 field: error in log z₃₂;
#   * plain Monte Carlo (a = 0): error in log z₃₂, for comparison;
#   * cloning: SCGF estimate (log ẑ₃₂ − log ẑ₈)/24.
#
#     julia --project=. scripts/section7_2_sampling.jl          (about 5 minutes)
#
# Writes results/section7_2_sampling.csv (one row per run) and prints a summary.

include("asymmetric_double_well.jl")
using Random, Statistics, Printf

const K, DT, RUNS = 2000, 1e-3, 10
const TIMES = [8.0, 32.0]

rows = open("results/section7_2_sampling.csv", "w")
println(rows, "alpha,sampler,run,log_z32_estimate,log_z32_reference,error,scgf_estimate")
for α in ALPHAS
    xminus, _, _ = critical_points(α)
    stage1, b2 = sos_fields(α)
    fields = ("stage 1" => rational_field(stage1.b, LEVEL)[1],
              "stage 2" => rational_field(b2, LEVEL)[1],
              "plain Monte Carlo" => (x -> 0.0))
    log_z_ref = fd_log_z_1d(V(α), Vp(α), Vpp(α), x -> x, xminus, 32.0; k=1)
    for run in 1:RUNS
        for (name, a) in fields
            rng = Xoshiro(hash((α, name, run)))
            logz = sample_1d(Vp(α), a, x -> x; k=1, epsilon=1, x0=xminus, dt=DT,
                             times=TIMES, paths=K, rng=rng)
            estimate = logmeanexp(logz[:, 2])
            @printf(rows, "%d,%s,%d,%.6f,%.6f,%.6f,%.6f\n", α, name, run, estimate, log_z_ref,
                    abs(estimate - log_z_ref), scgf_estimate(logz[:, 1], logz[:, 2], TIMES...))
        end
        logz = cloning_1d(Vp(α), x -> x; k=1, epsilon=1, x0=xminus, dt=DT, times=TIMES,
                          clones=K, rng=Xoshiro(hash((α, "cloning", run))))
        @printf(rows, "%d,cloning,%d,%.6f,%.6f,%.6f,%.6f\n", α, run, logz[2], log_z_ref,
                abs(logz[2] - log_z_ref), (logz[2] - logz[1]) / (TIMES[2] - TIMES[1]))
    end
    flush(rows)
end
close(rows)

# Summary: median error in log z₃₂ per sampler, and the cloning SCGF estimates.
lines = split.(readlines("results/section7_2_sampling.csv")[2:end], ",")
println("median error in log z₃₂ over $RUNS runs (K = $K, Δt = $DT):")
for α in ALPHAS
    err(name) = median(parse(Float64, l[6]) for l in lines if l[1] == string(α) && l[2] == name)
    scgf = [parse(Float64, l[7]) for l in lines if l[1] == string(α) && l[2] == "cloning"]
    @printf("  α = %2d  stage 2: %.3f  stage 1: %.2f  plain MC: %.2f  | cloning Λ: median %.3f, %d of %d runs below 0\n",
            α, err("stage 2"), err("stage 1"), err("plain Monte Carlo"), median(scgf),
            count(<(0), scgf), RUNS)
end
