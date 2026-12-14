# Bivariate hierarchy (30) over gradient fields (Section 7.3).
#
# Field a = b/θ^ℓ on ℝ², θ = 1 + |x|², with deg b ≤ 2ℓ + 2 (one below the cap
# of Proposition 14, so the field is admissible by Lemma 35 and Remark 36),
# multiplier exponent N = 0, curl-free constraint (29)
#     θ (∂₁b₂ − ∂₂b₁) − ℓ (∂₁θ b₂ − ∂₂θ b₁) = 0,
# and the lifted certificate as a 3 × 3 SOS matrix.

bivariate_exponents(level) = [(i, d - i) for d in 0:(2level + 2) for i in 0:d]

"""
    solve_bivariate(grad_v, f; level, k, epsilon, optimizer)

Hierarchy (30) at level `ℓ`. `grad_v = (∂₁V, ∂₂V)` and `f` are functions of
`(x1, x2)` returning DynamicPolynomials. Returns `(gamma, c1, c2, seconds)`;
`b_i = Σ_j c_i[j] x^e_j` with `e = bivariate_exponents(ℓ)`.
"""
function solve_bivariate(grad_v, f; level::Integer, k, epsilon,
                         optimizer=optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false,
                             "tol_gap_abs" => 1e-8, "tol_gap_rel" => 1e-8, "tol_feas" => 1e-8))
    local model, gamma, c1, c2
    seconds = @elapsed begin
        @polyvar x1 x2
        mons = [x1^e[1] * x2^e[2] for e in bivariate_exponents(level)]
        model = SOSModel(optimizer)
        @variable(model, gamma)
        @variable(model, c1[1:length(mons)])
        @variable(model, c2[1:length(mons)])
        b1, b2 = sum(c1 .* mons), sum(c2 .* mons)
        theta = 1 + x1^2 + x2^2
        v1, v2 = grad_v(x1, x2)
        div_b = differentiate(b1, x1) + differentiate(b2, x2)
        R = theta^(2level) * (gamma - k * f(x1, x2)) - theta^level * div_b +
            (level == 0 ? 0 : 2level * theta^(level - 1) * (x1 * b1 + x2 * b2)) +
            theta^level * (v1 * b1 + v2 * b2) / epsilon
        curl = theta * (differentiate(b2, x1) - differentiate(b1, x2)) - 2level * (x1 * b2 - x2 * b1)
        @constraint(model, coefficients(curl) .== 0)
        @constraint(model, [R b1 b2; b1 epsilon 0; b2 0 epsilon] in PSDCone())
        @objective(model, Min, gamma)
        optimize!(model)
        _check_optimal(model)
    end
    return (gamma=value(gamma), c1=value.(c1), c2=value.(c2), seconds=seconds)
end

"""
    certify_bivariate(sol, grad_v_exact, f_exact; level, k, epsilon)

Exact verification of a solution of [`solve_bivariate`](@ref): round `b` to
multiples of 2⁻⁴⁸, project it exactly onto the curl-free subspace (29) and onto
the vanishing of the odd top degree 4ℓ + 5 of `P`, then certify `G a ≤ γ` by
Gram rounding. Returns `(bound, b1, b2, gram_size, curl_residual)` with exact
`b1, b2::Poly2`; `curl_residual` is the largest constraint violation of the
rounded field before projection.
"""
function certify_bivariate(sol, grad_v_exact, f_exact::Poly2; level::Integer, k, epsilon)
    E = bivariate_exponents(level)
    D = poly2_power(poly2([(0, 0), (2, 0), (0, 2)], [1, 1, 1]), level)
    A = bivariate_field_constraints(E, D, grad_v_exact; epsilon=epsilon, curl=true,
                                    max_degree=4level + 4)
    dyadic(x) = QQ(round(BigInt, x * big(2)^48), big(2)^48)
    x = vcat(dyadic.(sol.c1), dyadic.(sol.c2))
    residual = maximum(abs, Float64.(A * x))
    x = project_onto_kernel(A, x)
    all(iszero, A * x) || error("projection failed at level $level")
    n = length(E)
    b1, b2 = poly2(E, x[1:n]), poly2(E, x[(n + 1):end])
    v = verify_bivariate(b1, b2, D, grad_v_exact, f_exact; k=k, epsilon=epsilon,
                         float_bound=sol.gamma)
    v === nothing && error("level $level not verified")
    return (bound=v.bound, b1=b1, b2=b2, gram_size=v.gram_size, curl_residual=residual)
end
