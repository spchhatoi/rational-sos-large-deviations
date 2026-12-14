# Exact arithmetic for univariate certificates (Sections 7.1, 7.2, 7.4).
#
# A univariate field a = b/θ^ℓ, θ = 1 + x², satisfies G a ≤ γ on ℝ iff the
# polynomial  P_γ = ε θ^{2ℓ} (γ − G a)  is nonnegative on ℝ. For rational
# coefficients this is decided exactly with a Sturm sequence over Rational{BigInt}.
# The solver's Float64 coefficients of b are read as exact rationals (every
# binary floating-point number is one), so nothing is rounded.

const QQ = Rational{BigInt}

"""Exact rational value of a model parameter: floats as typed in decimal, rationals as is."""
exact(x::AbstractFloat) = QQ(rationalize(BigInt, x))
exact(x::Union{Integer,Rational}) = QQ(x)

# Dense coefficient vectors over QQ in increasing powers, never empty.
function ptrim(p::AbstractVector)
    q = QQ.(collect(p))
    while length(q) > 1 && iszero(q[end])
        pop!(q)
    end
    return isempty(q) ? QQ[0] : q
end

pdegree(p) = (q = ptrim(p); length(q) == 1 && iszero(q[1]) ? -1 : length(q) - 1)
plead(p) = ptrim(p)[end]

function padd(p, q)
    out = zeros(QQ, max(length(p), length(q)))
    out[1:length(p)] .+= p
    out[1:length(q)] .+= q
    return ptrim(out)
end

pscale(p, c) = ptrim(QQ(c) .* p)
psub(p, q) = padd(p, pscale(q, -1))

function pmul(p, q)
    out = zeros(QQ, length(p) + length(q) - 1)
    for (i, a) in enumerate(p), (j, b) in enumerate(q)
        out[i + j - 1] += a * b
    end
    return ptrim(out)
end

ppow(p, n::Integer) = n == 0 ? QQ[1] : pmul(p, ppow(p, n - 1))
pderiv(p) = length(p) == 1 ? QQ[0] : ptrim([QQ(j) * p[j + 1] for j in 1:(length(p) - 1)])

function peval(p, x)
    value = zero(QQ)
    for c in reverse(p)
        value = value * x + c
    end
    return value
end

"""Quotient and remainder of `a / b` over the rationals."""
function pdivrem(a, b)
    b = ptrim(b)
    db = pdegree(b)
    db >= 0 || throw(DivideError())
    r = ptrim(a)
    q = zeros(QQ, max(pdegree(r) - db + 1, 1))
    while pdegree(r) >= db
        shift = pdegree(r) - db
        factor = plead(r) / b[end]
        q[shift + 1] += factor
        r = psub(r, pmul(vcat(zeros(QQ, shift), QQ[factor]), b))
    end
    return ptrim(q), r
end

pmonic(p) = (p = ptrim(p); pdegree(p) < 0 ? p : pscale(p, 1 / plead(p)))

"""Number of distinct real roots of `p` (Sturm's theorem)."""
function sturm_real_root_count(p)
    p = ptrim(p)
    pdegree(p) <= 0 && return 0
    sequence = [pmonic(p), pmonic(pderiv(p))]
    while true
        r = pdivrem(sequence[end - 1], sequence[end])[2]
        pdegree(r) < 0 && break
        push!(sequence, pscale(r, -1 / abs(plead(r))))   # positive rescaling keeps signs
    end
    changes(signs) = count(i -> signs[i] != signs[i + 1], 1:(length(signs) - 1))
    at_plus = [sign(plead(s)) for s in sequence]
    at_minus = [sign(plead(s)) * (isodd(pdegree(s)) ? -1 : 1) for s in sequence]
    return changes(at_minus) - changes(at_plus)
end

"""Exact test of `p(x) > 0` for every real `x`."""
function strictly_positive_on_reals(p)
    p = ptrim(p)
    pdegree(p) <= 0 && return p[1] > 0
    return sturm_real_root_count(p) == 0 && peval(p, zero(QQ)) > 0
end

"""
    certificate_polynomials(b, vprime, f; level, k, epsilon)

`(P, W)` with `ε θ^{2ℓ} (γ − G a) = P + γ W` for `a = b/θ^ℓ`, where
`G a = k f + a' + a (a − V')/ε`:

    P = ε[−k θ^{2ℓ} f − θ^ℓ b' + 2ℓ x θ^{ℓ−1} b] + θ^ℓ V' b − b²,   W = ε θ^{2ℓ}.
"""
function certificate_polynomials(b, vprime, f; level::Integer, k, epsilon)
    theta, x = QQ[1, 0, 1], QQ[0, 1]
    k, epsilon = exact(k), exact(epsilon)
    t1, t2 = ppow(theta, level), ppow(theta, 2level)
    denominator_term = level == 0 ? QQ[0] :
        pscale(pmul(pmul(ppow(theta, level - 1), x), b), 2level)
    bracket = padd(padd(pscale(pmul(t2, f), -k), pscale(pmul(t1, pderiv(b)), -1)), denominator_term)
    P = psub(padd(pscale(bracket, epsilon), pmul(pmul(t1, vprime), b)), pmul(b, b))
    return P, pscale(t2, epsilon)
end

"""
    verified_sup(b, vprime, f; level, k, epsilon, guess, digits=12)

Smallest `γ = m/10^digits` with `P + γ W > 0` on ℝ, i.e. an exact upper bound
on `sup G a` for `a = b/θ^ℓ`, searched upward from `guess`. Returns a `QQ`,
or `nothing` if the field is not certifiable (e.g. wrong leading behaviour).
"""
function verified_sup(b, vprime, f; level::Integer, k, epsilon, guess::Real, digits::Integer=12)
    b = ptrim(exact.(b))
    pdegree(b) <= 2level + pdegree(exact.(vprime)) || return nothing
    P, W = certificate_polynomials(b, ptrim(exact.(vprime)), ptrim(exact.(f));
                                   level=level, k=k, epsilon=epsilon)
    scale = big(10)^digits
    feasible(m) = strictly_positive_on_reals(padd(P, pscale(W, QQ(m, scale))))
    low = floor(BigInt, big(guess) * scale) - 1          # just below the float value
    while feasible(low)                                   # float value not tight
        low -= max(1, abs(low) ÷ 1000)
    end
    step = big(1)
    high = low + step
    while !feasible(high)
        step *= 2
        step > 10scale && return nothing
        high = low + step
    end
    while high - low > 1                                  # high feasible, low not
        middle = (low + high) ÷ 2
        feasible(middle) ? (high = middle) : (low = middle)
    end
    return QQ(high, scale)
end

"""Exact positive-definiteness test by rational LDLᵀ without pivoting."""
function exact_positive_definite(M::AbstractMatrix)
    A = QQ.(M)
    n = size(A, 1)
    for j in 1:n
        A[j, j] > 0 || return false
        for i in (j + 1):n
            factor = A[i, j] / A[j, j]
            iszero(factor) && continue
            for l in (j + 1):n
                A[i, l] -= factor * A[j, l]
            end
        end
    end
    return true
end
