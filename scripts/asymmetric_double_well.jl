# Model of Section 7.2: d = 1, ε = 1, f(x) = x, k = 1,
#     V(x) = α(x² − 1)² + 2x,   V'(x) = 4αx³ − 4αx + 2.
# Shared by section7_2_bounds.jl, section7_2_sampling.jl and figure1_data.jl.

using RationalSOSLD, LinearAlgebra

const ALPHAS = (4, 6, 8, 10, 12)
const LEVEL = 6
const F = [0, 1]                       # f(x) = x

vprime_coefficients(α) = [2, -4α, 0, 4α]
V(α) = x -> α * (x^2 - 1)^2 + 2x
Vp(α) = x -> 4α * (x^3 - x) + 2
Vpp(α) = x -> 4α * (3x^2 - 1)

"""Critical points of V: deep well x₋, barrier x₀, shallow well x₊."""
function critical_points(α)
    roots = eigvals([0 0 -2/(4α); 1 0 1; 0 1 0])        # companion matrix of x³ − x + 1/(2α)
    return sort(real.(filter(z -> abs(imag(z)) < 1e-9, roots)))
end

"""Stage-1 field (level-ℓ SDP) and stage-2 field (maximal log-contrast at γ = SDP value + 10⁻²)."""
function sos_fields(α; level=LEVEL)
    xminus, _, xplus = critical_points(α)
    stage1 = solve_univariate(vprime_coefficients(α), F; level=level, k=1, epsilon=1)
    b2 = solve_univariate_contrast(vprime_coefficients(α), F; level=level, k=1, epsilon=1,
                                   gamma=stage1.gamma + 1e-2, xminus=xminus, xplus=xplus)
    return stage1, b2
end

"""Exact sup G a of a level-ℓ field (rounded up to 10⁻¹²) and its admissibility (Remark 36)."""
function verify_field(α, b; level=LEVEL, guess)
    bound = verified_sup(b, vprime_coefficients(α), F; level=level, k=1, epsilon=1, guess=guess)
    bound === nothing && error("field not verified at α = $α")
    QQ(b[end]) < 2α || error("field not admissible at α = $α (top coefficient ≥ 2α)")
    return bound
end
