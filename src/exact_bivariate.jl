# Exact verification of bivariate rational certificates (Section 7.3).
#
# For a = b/D on ℝ² (D = θ^ℓ > 0) the bound G a ≤ γ is equivalent, after
# multiplying by D² > 0, to P ≥ 0 with
#
#     P = D²(γ − k f) − D div b + ∇D·b + D ∇V·b/ε − |b|²/ε.
#
# The SDP solver only proposes b. Verification (Gram rounding, Peyrl–Parrilo):
#   1. b is rounded to dyadic rationals and projected exactly onto the kernel of
#      the curl-free constraint (29) (so the verified field is exactly a gradient);
#   2. γ is set slightly above the solver value and P is formed exactly;
#   3. a floating-point SDP finds a Gram matrix of P in the half-Newton-polytope
#      basis with maximal smallest eigenvalue;
#   4. it is rounded to dyadic rationals and projected exactly onto the affine
#      space {Q : mᵀQm = P};
#   5. Q ≻ 0 is shown by exact rational LDLᵀ.
# Then P = mᵀQm is a polynomial identity over ℚ, so G a ≤ γ on ℝ² and Λ(k) ≤ γ.

"""Bivariate polynomial with exact coefficients: `(i, j) => c` stands for `c x1^i x2^j`."""
const Poly2 = Dict{NTuple{2,Int},QQ}

function poly2_add!(p::Poly2, e::NTuple{2,Int}, c)
    c = QQ(c)
    iszero(c) && return p
    v = get(p, e, QQ(0)) + c
    iszero(v) ? delete!(p, e) : (p[e] = v)
    return p
end
"""`poly2(exponents, coefficients)`: the polynomial `sum c_j x^e_j`, coefficients taken exactly."""
function poly2(exponents, coefficients)
    p = Poly2()
    for (e, c) in zip(exponents, coefficients)
        poly2_add!(p, (Int(e[1]), Int(e[2])), c isa AbstractFloat ? QQ(c) : exact(c))
    end
    return p
end
poly2_const(c) = poly2([(0, 0)], [c])
poly2_plus(p::Poly2, q::Poly2) = (r = copy(p); for (e, c) in q; poly2_add!(r, e, c); end; r)
poly2_scale(p::Poly2, c) = (c = QQ(c); iszero(c) ? Poly2() : Poly2(e => c * v for (e, v) in p))
poly2_minus(p::Poly2, q::Poly2) = poly2_plus(p, poly2_scale(q, -1))
function poly2_times(p::Poly2, q::Poly2)
    r = Poly2()
    for (e, c) in p, (f, d) in q
        poly2_add!(r, (e[1] + f[1], e[2] + f[2]), c * d)
    end
    return r
end
poly2_power(p::Poly2, n::Integer) = n == 0 ? poly2_const(1) : foldl(poly2_times, fill(p, n))
function poly2_derivative(p::Poly2, i::Integer)
    r = Poly2()
    for (e, c) in p
        e[i] == 0 && continue
        poly2_add!(r, i == 1 ? (e[1] - 1, e[2]) : (e[1], e[2] - 1), c * e[i])
    end
    return r
end
poly2_degree(p::Poly2) = isempty(p) ? -1 : maximum(sum, keys(p))
poly2_eval(p::Poly2, x, y) = sum(c * x^e[1] * y^e[2] for (e, c) in p; init=zero(QQ))

"""Linear-in-b part of `P`: `−D div b + ∇D·b + D ∇V·b/ε`."""
function bivariate_linear_part(b1::Poly2, b2::Poly2, D::Poly2, grad_v, epsilon)
    div_b = poly2_plus(poly2_derivative(b1, 1), poly2_derivative(b2, 2))
    grad_d_b = poly2_plus(poly2_times(poly2_derivative(D, 1), b1),
                          poly2_times(poly2_derivative(D, 2), b2))
    grad_v_b = poly2_plus(poly2_times(grad_v[1], b1), poly2_times(grad_v[2], b2))
    return poly2_plus(poly2_minus(grad_d_b, poly2_times(D, div_b)),
                      poly2_scale(poly2_times(D, grad_v_b), 1 / QQ(epsilon)))
end

"""
    bivariate_sos_residual(gamma, b1, b2, D, grad_v, observable; k, epsilon)

The polynomial `P` above; `P >= 0` on `R^2` iff `G a <= gamma` for `a = (b1, b2)/D`.
"""
function bivariate_sos_residual(gamma, b1::Poly2, b2::Poly2, D::Poly2, grad_v,
                                observable::Poly2; k, epsilon)
    eps_q = exact(epsilon)
    P = poly2_times(poly2_times(D, D),
                    poly2_minus(poly2_const(QQ(gamma)), poly2_scale(observable, exact(k))))
    P = poly2_plus(P, bivariate_linear_part(b1, b2, D, grad_v, eps_q))
    P = poly2_minus(P, poly2_scale(poly2_plus(poly2_times(b1, b1), poly2_times(b2, b2)), 1 / eps_q))
    return P
end

# ------------------------------------------------- exact rational linear algebra

"""Basis of the row space of the rational matrix `A` (reduced row echelon form)."""
function rational_row_basis(A::AbstractMatrix)
    A = Matrix{QQ}(A)
    m, n = size(A)
    r = 0
    for j in 1:n
        r == m && break
        pivot = findfirst(i -> !iszero(A[i, j]), (r + 1):m)
        pivot === nothing && continue
        pivot += r
        r += 1
        A[r, :], A[pivot, :] = A[pivot, :], A[r, :]
        A[r, :] ./= A[r, j]
        for i in 1:m
            i != r && !iszero(A[i, j]) && (A[i, :] .-= A[i, j] .* A[r, :])
        end
    end
    return A[1:r, :]
end

"""Solution of the nonsingular rational system `S y = z` (Gaussian elimination)."""
function rational_solve(S::AbstractMatrix, z::AbstractVector)
    n = length(z)
    A = hcat(Matrix{QQ}(S), Vector{QQ}(z))
    for j in 1:n
        pivot = findfirst(i -> !iszero(A[i, j]), j:n) + j - 1
        A[j, :], A[pivot, :] = A[pivot, :], A[j, :]
        for i in (j + 1):n
            iszero(A[i, j]) || (A[i, :] .-= (A[i, j] / A[j, j]) .* A[j, :])
        end
    end
    y = zeros(QQ, n)
    for j in n:-1:1
        y[j] = (A[j, n + 1] - sum(A[j, l] * y[l] for l in (j + 1):n; init=QQ(0))) / A[j, j]
    end
    return y
end

"""Orthogonal projection of `x` onto the kernel of `A`, in exact arithmetic."""
function project_onto_kernel(A::AbstractMatrix, x::AbstractVector)
    R = rational_row_basis(A)
    x = Vector{QQ}(x)
    size(R, 1) == 0 && return x
    return x - transpose(R) * rational_solve(R * transpose(R), R * x)
end

"""
    bivariate_field_constraints(exponents, D, grad_v; epsilon, curl=true, max_degree=nothing)

Rational matrix `A` of linear constraints on the stacked coefficient vector
`[c1; c2]` of `b1 = sum c1_j x^e_j`, `b2 = sum c2_j x^e_j`:

- `curl`: `a = b/D` is curl-free, `D (d1 b2 - d2 b1) - (d1 D) b2 + (d2 D) b1 = 0`
  (for `D = θ^ℓ` this is the curl-free condition (29) times `θ^(ℓ−1)`);
- `max_degree`: the linear part of `P` has no terms of degree above
  `max_degree` (needed when that degree is odd and cannot be dominated).
"""
function bivariate_field_constraints(exponents, D::Poly2, grad_v; epsilon,
                                     curl::Bool=true, max_degree=nothing)
    n = length(exponents)
    columns = Vector{Dict{Tuple{Int,NTuple{2,Int}},QQ}}()
    for j in 1:2n
        b1 = j <= n ? poly2([exponents[j]], [1]) : Poly2()
        b2 = j > n ? poly2([exponents[j - n]], [1]) : Poly2()
        column = Dict{Tuple{Int,NTuple{2,Int}},QQ}()
        if curl
            c = poly2_minus(poly2_times(D, poly2_minus(poly2_derivative(b2, 1), poly2_derivative(b1, 2))),
                            poly2_minus(poly2_times(poly2_derivative(D, 1), b2),
                                        poly2_times(poly2_derivative(D, 2), b1)))
            for (e, v) in c; column[(1, e)] = v; end
        end
        if max_degree !== nothing
            for (e, v) in bivariate_linear_part(b1, b2, D, grad_v, exact(epsilon))
                sum(e) > max_degree && (column[(2, e)] = v)
            end
        end
        push!(columns, column)
    end
    rows = sort(unique(vcat([collect(keys(c)) for c in columns]...)))
    return [get(columns[j], row, QQ(0)) for row in rows, j in 1:2n]
end

# --------------------------------------------------------------- Newton polytope

_cross(o, a, b) = (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1])
function _convex_hull(points)
    pts = sort(unique(points))
    length(pts) <= 2 && return pts
    lower, upper = NTuple{2,Int}[], NTuple{2,Int}[]
    for p in pts
        while length(lower) >= 2 && _cross(lower[end - 1], lower[end], p) <= 0; pop!(lower); end
        push!(lower, p)
    end
    for p in reverse(pts)
        while length(upper) >= 2 && _cross(upper[end - 1], upper[end], p) <= 0; pop!(upper); end
        push!(upper, p)
    end
    return vcat(lower[1:end - 1], upper[1:end - 1])
end
function _in_doubled_hull(hull, beta)
    q = (2beta[1], 2beta[2])
    length(hull) == 1 && return q == hull[1]
    length(hull) == 2 && return _cross(hull[1], hull[2], q) == 0 &&
        min(hull[1][1], hull[2][1]) <= q[1] <= max(hull[1][1], hull[2][1]) &&
        min(hull[1][2], hull[2][2]) <= q[2] <= max(hull[1][2], hull[2][2])
    return all(_cross(hull[i], hull[mod1(i + 1, length(hull))], q) >= 0 for i in eachindex(hull))
end
"""Monomials `x^beta` with `2 beta` in the Newton polytope of `P`: a sufficient SOS basis."""
function half_newton_basis(P::Poly2)
    hull = _convex_hull(collect(keys(P)))
    half = poly2_degree(P) ÷ 2
    return [(i, d - i) for d in 0:half for i in d:-1:0 if _in_doubled_hull(hull, (i, d - i))]
end

# ------------------------------------------------------------------ Gram rounding

"""
    exact_gram_certificate(P; bits=60, tol=1e-10)

Try to write `P = m' Q m` with `Q` positive definite and rational. Returns
`(certified, Q, basis, margin)`; `margin` is the smallest eigenvalue of the
floating-point Gram matrix relative to the largest coefficient of `P`. When
`certified` is true, the identity holds exactly and `Q` passed exact LDL'.
"""
function exact_gram_certificate(P::Poly2; bits::Integer=60, tol=1e-10)
    isempty(P) && return (true, zeros(QQ, 0, 0), NTuple{2,Int}[], Inf)
    basis = half_newton_basis(P)
    n = length(basis)
    pairs = Dict{NTuple{2,Int},Vector{Tuple{Int,Int}}}()
    for i in 1:n, j in 1:n
        push!(get!(pairs, (basis[i][1] + basis[j][1], basis[i][2] + basis[j][2]),
                   Tuple{Int,Int}[]), (i, j))
    end
    all(haskey(pairs, e) for e in keys(P)) || return (false, nothing, basis, NaN)
    scale = maximum(abs, values(P))
    model = Model(optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false,
        "tol_gap_abs" => tol, "tol_gap_rel" => tol, "tol_feas" => tol, "max_iter" => 500))
    @variable(model, G[1:n, 1:n], PSD)
    @variable(model, t <= 1)
    for (a, list) in pairs
        diagonal = count(((i, j),) -> i == j, list)
        @constraint(model, sum(G[i, j] for (i, j) in list) + diagonal * t ==
                           Float64(get(P, a, QQ(0)) / scale))
    end
    @objective(model, Max, t)
    optimize!(model)
    margin = value(t)
    Gf = value.(G) + margin * I
    denominator = big(2)^bits
    Q = [QQ(round(BigInt, Gf[i, j] * denominator), denominator) * scale for i in 1:n, j in 1:n]
    Q = (Q + transpose(Q)) / 2
    for (a, list) in pairs
        correction = (get(P, a, QQ(0)) - sum(Q[i, j] for (i, j) in list)) / length(list)
        for (i, j) in list
            Q[i, j] += correction
        end
    end
    return (exact_positive_definite(Q), Q, basis, margin)
end

"""Exact check of the identity `m' Q m == P`."""
function gram_identity_holds(Q, basis, P::Poly2)
    R = Poly2()
    for i in eachindex(basis), j in eachindex(basis)
        poly2_add!(R, (basis[i][1] + basis[j][1], basis[i][2] + basis[j][2]), Q[i, j])
    end
    return isempty(poly2_minus(R, P))
end

"""
    verify_bivariate(b1, b2, D, grad_v, f; k, epsilon, float_bound, digits=8, shifts, bits=60)

Exact check of the bivariate certificate `a = (b1, b2)/D` (exact polynomials,
e.g. after [`project_onto_kernel`](@ref)). The bound
`γ = ⌈float_bound⌉_digits + shift·10^-digits` is tried for increasing `shift`;
returns `(bound, gram_size, margin)` for the first `γ` with an exact Gram
certificate of `P`, or `nothing`.
"""
function verify_bivariate(b1::Poly2, b2::Poly2, D::Poly2, grad_v, f::Poly2; k, epsilon,
                          float_bound::Real, digits::Integer=8,
                          shifts=(1, 3, 10, 30, 100, 300, 1000, 10^4, 10^5), bits::Integer=60)
    scale = big(10)^digits
    for shift in shifts
        gamma = QQ(ceil(BigInt, BigFloat(float_bound) * scale) + shift, scale)
        P = bivariate_sos_residual(gamma, b1, b2, D, grad_v, f; k=k, epsilon=epsilon)
        certified, Q, basis, margin = exact_gram_certificate(P; bits=bits)
        certified && gram_identity_holds(Q, basis, P) &&
            return (bound=gamma, gram_size=length(basis), margin=margin)
    end
    return nothing
end
