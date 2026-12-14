# Univariate rational SOS certificates (hierarchy (24) with d = 1).
#
# Field a = b/θ^ℓ, θ = 1 + x², deg b ≤ 2ℓ + 2m − 1. The condition G a ≤ γ,
# multiplied by θ^{2ℓ}, is the Schur complement of the polynomial matrix
#     [ R   −b ]
#     [ −b   ε ]  ⪰ 0,   R = −θ^{2ℓ}(k f − γ) − θ^ℓ b' + 2ℓ x θ^{ℓ−1} b + θ^ℓ V' b/ε,
# which is affine in (γ, b) and imposed as an SOS matrix.

default_optimizer() = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)

polynomial(c, x) = sum(a * x^(j - 1) for (j, a) in enumerate(c))

function _check_optimal(model)
    status = termination_status(model)
    status in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL) ||
        error("SDP solver did not return an optimum (status: $status)")
end

"""
    solve_univariate(vprime, f; level, k, epsilon, degree=2level+deg V')

Level-`ℓ` SDP: maximize λ = −γ subject to G(b/θ^ℓ) ≤ γ. `vprime` and `f` are
coefficient vectors in increasing powers. Returns `(gamma, b, seconds)`: the
solver's γ (not yet verified) and the Float64 numerator coefficients of b.
"""
function solve_univariate(vprime, f; level::Integer, k, epsilon,
                          degree::Integer=2level + length(vprime) - 1)
    s = level
    local model, lambda, c
    seconds = @elapsed begin
        @polyvar x
        theta = 1 + x^2
        model = SOSModel(default_optimizer())
        @variable(model, lambda)
        @variable(model, c[0:degree])
        b = sum(c[j] * x^j for j in 0:degree)
        R = -theta^(2s) * (k * polynomial(Float64.(f), x) + lambda) -
            theta^s * differentiate(b, x) +
            (s == 0 ? 0 : s * theta^(s - 1) * 2x * b) +
            theta^s * polynomial(Float64.(vprime), x) * b / epsilon
        @constraint(model, [R -b; -b Float64(epsilon)] in PSDCone())
        @objective(model, Max, lambda)
        optimize!(model)
        _check_optimal(model)
    end
    return (gamma=-value(lambda), b=[value(c[j]) for j in 0:degree], seconds=seconds)
end

"""
    solve_univariate_contrast(vprime, f; level, k, epsilon, gamma, xminus, xplus)

Second stage (Section 7.2): at fixed γ, maximize the log-contrast
ε⁻¹∫_{x−}^{x+} a dx over level-`ℓ` fields with G a ≤ γ. The integral is linear
in b; its coefficients are computed by composite Simpson quadrature (4000
intervals), which only affects which feasible field is chosen, not its validity.
"""
function solve_univariate_contrast(vprime, f; level::Integer, k, epsilon, gamma,
                                   xminus, xplus, degree::Integer=2level + length(vprime) - 1)
    s = level
    @polyvar x
    theta = 1 + x^2
    model = SOSModel(default_optimizer())
    @variable(model, c[0:degree])
    b = sum(c[j] * x^j for j in 0:degree)
    R = -theta^(2s) * (k * polynomial(Float64.(f), x) - gamma) -
        theta^s * differentiate(b, x) + 2s * x * theta^(s - 1) * b +
        theta^s * polynomial(Float64.(vprime), x) * b / epsilon
    @constraint(model, [R -b; -b epsilon] in PSDCone())
    nodes = range(xminus, xplus; length=4001)
    w = [i in (1, length(nodes)) ? 1 : (iseven(i) ? 4 : 2) for i in eachindex(nodes)] .* (step(nodes) / 3)
    moment(j) = sum(w .* nodes .^ j ./ (1 .+ nodes .^ 2) .^ s)
    @objective(model, Max, sum(c[j] * moment(j) for j in 0:degree))
    optimize!(model)
    _check_optimal(model)
    return [value(c[j]) for j in 0:degree]
end

"""Rational field `a = b/θ^ℓ` and its derivative, as Float64 closures."""
function rational_field(b, level)
    a(x) = evalpoly(x, b) / (1 + x^2)^level
    da(x) = (evalpoly(x, [(j - 1) * b[j] for j in 2:length(b)]) * (1 + x^2) -
             2level * x * evalpoly(x, b)) / (1 + x^2)^(level + 1)
    return a, da
end

"""Log-contrast ε⁻¹∫_{x−}^{x+} a dx of a univariate field (Simpson, 20000 intervals)."""
function log_contrast(a, xminus, xplus; epsilon=1.0)
    nodes = range(xminus, xplus; length=20001)
    w = [i in (1, length(nodes)) ? 1 : (iseven(i) ? 4 : 2) for i in eachindex(nodes)] .* (step(nodes) / 3)
    return sum(w .* a.(nodes)) / epsilon
end
