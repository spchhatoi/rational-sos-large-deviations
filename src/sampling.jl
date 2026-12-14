# Samplers and growth-rate estimates (Section 7.1, "Samplers and rates").
#
# All samplers use the Euler–Maruyama scheme for the controlled diffusion (32),
#     X_{n+1} = X_n + (−∇V(X_n) + 2a(X_n)) Δt + √(2εΔt) ξ_n,
# and the likelihood ratio of the Euler chain, so that the estimator (34)
#     log ẑ_T = Σ_n [ k f(X_n) Δt − |a(X_n)|² Δt/ε − √(2Δt/ε) a(X_n)·ξ_n ]
# is unbiased for z_T(x) of the discretized process. Plain Monte Carlo is a = 0.

"""
    sample_1d(vp, a, f; k, epsilon, x0, dt, times, paths, rng, record_every=0)

Run `paths` independent paths of the one-dimensional sampler with field `a`.
Returns `logz` with `logz[p, j] = log ẑ` of path `p` at `times[j]`. If
`record_every > 0`, also returns the positions every `record_every` steps
(for Figure 1) as a second output.
"""
function sample_1d(vp, a, f; k, epsilon, x0, dt, times, paths, rng, record_every=0)
    steps = round.(Int, times ./ dt)
    logz = zeros(paths, length(times))
    positions = zeros(paths, record_every > 0 ? steps[end] ÷ record_every : 0)
    for p in 1:paths
        x, s, j = x0, 0.0, 1
        for n in 1:steps[end]
            xi = randn(rng)
            ax = a(x)
            s += k * f(x) * dt - ax^2 * dt / epsilon - sqrt(2dt / epsilon) * ax * xi
            x += (-vp(x) + 2ax) * dt + sqrt(2epsilon * dt) * xi
            if n == steps[j]
                logz[p, j] = s
                j += 1
            end
            record_every > 0 && n % record_every == 0 && (positions[p, n ÷ record_every] = x)
        end
    end
    return record_every > 0 ? (logz, positions) : logz
end

"""
    sample_2d(gradv, a, f; k, epsilon, x0, dt, times, paths, rng)

Two-dimensional version of [`sample_1d`](@ref); `gradv(x1, x2)` and
`a(x1, x2)` return tuples, `x0` is a tuple.
"""
function sample_2d(gradv, a, f; k, epsilon, x0, dt, times, paths, rng)
    steps = round.(Int, times ./ dt)
    logz = zeros(paths, length(times))
    for p in 1:paths
        x1, x2 = x0
        s, j = 0.0, 1
        for n in 1:steps[end]
            xi1, xi2 = randn(rng), randn(rng)
            a1, a2 = a(x1, x2)
            g1, g2 = gradv(x1, x2)
            s += k * f(x1, x2) * dt - (a1^2 + a2^2) * dt / epsilon -
                 sqrt(2dt / epsilon) * (a1 * xi1 + a2 * xi2)
            x1 += (-g1 + 2a1) * dt + sqrt(2epsilon * dt) * xi1
            x2 += (-g2 + 2a2) * dt + sqrt(2epsilon * dt) * xi2
            if n == steps[j]
                logz[p, j] = s
                j += 1
            end
        end
    end
    return logz
end

"""
    cloning_1d(vp, f; k, epsilon, x0, dt, times, clones, rng, record_every=0)

Cloning [18, 32] with a fixed population: at every step each clone gets the
weight exp(k f(X_n) Δt), the log of the mean weight is added to log ẑ, the
population is resampled in proportion to the weights (systematic resampling),
and all clones make one Euler step of the unbiased dynamics (a = 0). Returns
`log ẑ` at `times` (a vector: one estimate per run) and, if
`record_every > 0`, the clone positions every `record_every` steps.
"""
function cloning_1d(vp, f; k, epsilon, x0, dt, times, clones, rng, record_every=0)
    steps = round.(Int, times ./ dt)
    logz = zeros(length(times))
    positions = zeros(clones, record_every > 0 ? steps[end] ÷ record_every : 0)
    x = fill(Float64(x0), clones)
    s, j = 0.0, 1
    for n in 1:steps[end]
        w = exp.(k .* f.(x) .* dt)
        s += log(sum(w) / clones)
        x = x[systematic_resampling(w, rng)]
        x .+= -vp.(x) .* dt .+ sqrt(2epsilon * dt) .* randn(rng, clones)
        if n == steps[j]
            logz[j] = s
            j += 1
        end
        record_every > 0 && n % record_every == 0 && (positions[:, n ÷ record_every] = x)
    end
    return record_every > 0 ? (logz, positions) : logz
end

"""Indices of a systematic resample of `length(w)` items with probabilities ∝ `w`."""
function systematic_resampling(w, rng)
    K = length(w)
    cumulative = cumsum(w) ./ sum(w)
    u = (rand(rng) .+ (0:K-1)) ./ K
    indices = zeros(Int, K)
    i = 1
    for m in 1:K
        while cumulative[i] < u[m] && i < K
            i += 1
        end
        indices[m] = i
    end
    return indices
end

# ------------------------------------------------------------------ estimates

"""log of the sample mean of exp.(v), computed stably."""
logmeanexp(v) = (m = maximum(v); m + log(sum(exp.(v .- m)) / length(v)))

"""log R̂_T: log of the sample second moment over the squared sample mean."""
log_relative_second_moment(logz) = logmeanexp(2 .* logz) - 2logmeanexp(logz)

"""Per-sample relative standard deviation std(ẑ)/mean(ẑ)."""
relative_std(logz) = sqrt(max(exp(log_relative_second_moment(logz)) - 1, 0.0))

"""SCGF estimate (log ẑ_{T2} − log ẑ_{T1})/(T2 − T1) from sample means."""
scgf_estimate(logz1, logz2, T1, T2) = (logmeanexp(logz2) - logmeanexp(logz1)) / (T2 - T1)

"""Growth rate of the relative second moment, (log R̂_{T2} − log R̂_{T1})/(T2 − T1)."""
second_moment_rate(logz1, logz2, T1, T2) =
    (log_relative_second_moment(logz2) - log_relative_second_moment(logz1)) / (T2 - T1)

"""
    bootstrap_interval(statistic, logz1, logz2, rng; resamples=1000)

95% percentile bootstrap interval of `statistic(logz1, logz2)` over the
simulated paths (paths are resampled jointly at both horizons).
"""
function bootstrap_interval(statistic, logz1, logz2, rng; resamples=1000)
    K = length(logz1)
    values = map(1:resamples) do _
        idx = rand(rng, 1:K, K)
        statistic(logz1[idx], logz2[idx])
    end
    return quantile(values, 0.025), quantile(values, 0.975)
end
