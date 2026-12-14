# Data for Figure 1: asymmetric double well, α = 10, k = 1, K = 1000 particles
# started in the deep well x₋, Δt = 10⁻³, T = 32, one run each of plain Monte
# Carlo, cloning and the SOS sampler (stage-2 field of Section 7.2).
#
#     julia --project=. scripts/figure1_data.jl          (about 1 minute)
#     python3 scripts/figure1.py
#
# Writes results/figure1_<sampler>.csv (histogram of particle positions: one row
# per time 0.1, 0.2, …, 32, one column per position bin) and
# results/figure1_curves.csv (potential and the two invariant densities).

include("asymmetric_double_well.jl")
using Random, Printf

const α, PARTICLES, DT, T = 10, 1000, 1e-3, 32.0
const EVERY = 100                                     # record every 0.1 time units
const EDGES = range(-1.6, 1.6; length=121)            # 120 position bins

xminus, _, _ = critical_points(α)
_, b2 = sos_fields(α)
a2, _ = rational_field(b2, LEVEL)

histogram(x) = [count(y -> EDGES[i] <= y < EDGES[i + 1], x) for i in 1:length(EDGES) - 1]
function write_histograms(name, positions)
    open("results/figure1_$name.csv", "w") do io
        for column in eachcol(positions)
            println(io, join(histogram(column), ","))
        end
    end
end

_, positions = sample_1d(Vp(α), x -> 0.0, x -> x; k=1, epsilon=1, x0=xminus, dt=DT, times=[T],
                         paths=PARTICLES, rng=Xoshiro(1), record_every=EVERY)
write_histograms("plain", positions)
_, positions = cloning_1d(Vp(α), x -> x; k=1, epsilon=1, x0=xminus, dt=DT, times=[T],
                          clones=PARTICLES, rng=Xoshiro(2), record_every=EVERY)
write_histograms("cloning", positions)
_, positions = sample_1d(Vp(α), a2, x -> x; k=1, epsilon=1, x0=xminus, dt=DT, times=[T],
                         paths=PARTICLES, rng=Xoshiro(3), record_every=EVERY)
write_histograms("sos", positions)

# Panel (a): potential; panel (e): invariant densities ∝ e^{−V/ε} of (1) and
# ∝ (h⋆)² e^{−V/ε} = ψ₀² of (32) with a = a⋆ (ψ₀ the finite-difference ground state).
x, psi = fd_ground_state_1d(Vp(α), Vpp(α), x -> x; k=1)
original = exp.(-(V(α).(x) .- minimum(V(α).(x))))
original ./= sum(original) * step(range(x[1], x[end]; length=length(x)))
open("results/figure1_curves.csv", "w") do io
    println(io, "x,V,density_original,density_controlled")
    for i in 1:20:length(x)
        abs(x[i]) <= 1.6 && @printf(io, "%.4f,%.6f,%.6e,%.6e\n", x[i], V(α)(x[i]), original[i], psi[i]^2)
    end
end
println("wrote results/figure1_*.csv")
