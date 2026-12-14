# Finite-difference reference values (Section 7, introduction).
#
# The Schrödinger operator H = −εΔ + W, W = |∇V|²/(4ε) − ΔV/2 − k f, has lowest
# eigenvalue λ₀ = −Λ(k). It is discretized by central differences with Dirichlet
# conditions on [−L, L]^d and one Richardson step (4λ(h/2) − λ(h))/3. These
# values are reliable in low dimension but not rigorous; they enter no bound.

"""Schrödinger potential `W` of the generator with drift `−V'` and weight `w` (1D closures)."""
schrodinger_potential(vp, vpp, w; epsilon=1.0) = x -> vp(x)^2 / (4epsilon) - vpp(x) / 2 - w(x)

_fd_matrix_1d(W, epsilon, x, h) =
    SymTridiagonal(2epsilon / h^2 .+ W.(x), fill(-epsilon / h^2, length(x) - 1))

"""Top eigenvalue of `−H` for `H = −ε d² + W` on [−L, L], with one Richardson step."""
function fd_top_eigenvalue_1d(W; epsilon=1.0, L=4.0, n=4000)
    function top(n)
        g = range(-L, L; length=n + 2)
        return -eigvals(_fd_matrix_1d(W, epsilon, collect(g[2:end-1]), step(g)), 1:1)[1]
    end
    return (4top(2n + 1) - top(n)) / 3
end

"""Reference SCGF Λ(k) in 1D for drift `−V'` and observable `f` (closures)."""
fd_scgf_1d(vp, vpp, f; k, epsilon=1.0, kwargs...) =
    fd_top_eigenvalue_1d(schrodinger_potential(vp, vpp, x -> k * f(x); epsilon=epsilon);
                         epsilon=epsilon, kwargs...)

"""
    fd_second_moment_rate_1d(vp, vpp, f, a, da; k, epsilon)

Growth rate Γ(a) of E[ẑ_T²] for the sampler with field `a`: by Lemma 21,
Γ(a) is the principal eigenvalue of `L^a + 2 G a`, where `L^a` has potential
`V − 2ψ` (ψ' = a). Returned as a finite-difference reference value.
"""
function fd_second_moment_rate_1d(vp, vpp, f, a, da; k, epsilon=1.0, kwargs...)
    G(x) = k * f(x) + da(x) + a(x) * (a(x) - vp(x)) / epsilon
    W = schrodinger_potential(x -> vp(x) - 2a(x), x -> vpp(x) - 2da(x), x -> 2G(x); epsilon=epsilon)
    return fd_top_eigenvalue_1d(W; epsilon=epsilon, kwargs...)
end

"""
    fd_ground_state_1d(v, vp, vpp, f; k, epsilon, L=4, n=16001)

Grid `x` and the positive principal eigenfunction `ψ₀` of `H` (unit L² norm),
so that `h⋆ ∝ ψ₀ e^{V/(2ε)}` and the controlled invariant density is `ψ₀²`.
"""
function fd_ground_state_1d(vp, vpp, f; k, epsilon=1.0, L=4.0, n=16001)
    W = schrodinger_potential(vp, vpp, x -> k * f(x); epsilon=epsilon)
    g = range(-L, L; length=n + 2)
    x, h = collect(g[2:end-1]), step(g)
    psi = abs.(eigen(_fd_matrix_1d(W, epsilon, x, h), 1:1).vectors[:, 1]) ./ sqrt(h)
    return x, psi
end

_interpolate(x, y, t) = (i = clamp(searchsortedlast(x, t), 1, length(x) - 1);
                         s = (t - x[i]) / (x[i+1] - x[i]); (1 - s) * y[i] + s * y[i+1])

"""Reference log-contrast log h⋆(x₊) − log h⋆(x₋) of the principal eigenfunction."""
function fd_log_contrast_1d(v, vp, vpp, f, xminus, xplus; k, epsilon=1.0, kwargs...)
    x, psi = fd_ground_state_1d(vp, vpp, f; k=k, epsilon=epsilon, kwargs...)
    logh(t) = log(_interpolate(x, psi, t)) + v(t) / (2epsilon)
    return logh(xplus) - logh(xminus)
end

"""
    fd_log_z_1d(v, vp, vpp, f, x0, T; k, epsilon, L=4, n=8000, modes=200)

Reference value of log z_T(x₀) = log E_{x₀}[exp(k ∫₀ᵀ f(X_t) dt)] from the
spectral expansion of the discretized operator,
    z_T = e^{V(x₀)/(2ε)} Σ_j e^{−λ_j T} ψ_j(x₀) ⟨ψ_j, e^{−V/(2ε)}⟩,
truncated to the lowest `modes` eigenpairs.
"""
function fd_log_z_1d(v, vp, vpp, f, x0, T; k, epsilon=1.0, L=4.0, n=8000, modes=200)
    W = schrodinger_potential(vp, vpp, x -> k * f(x); epsilon=epsilon)
    g = range(-L, L; length=n + 2)
    x, h = collect(g[2:end-1]), step(g)
    F = eigen(_fd_matrix_1d(W, epsilon, x, h), 1:modes)
    lambda, U = F.values, F.vectors
    weights = U' * exp.(-v.(x) ./ (2epsilon))
    i = clamp(searchsortedlast(x, x0), 1, length(x) - 1)
    s = (x0 - x[i]) / h
    terms = [exp(-(lambda[j] - lambda[1]) * T) * ((1 - s) * U[i, j] + s * U[i + 1, j]) * weights[j]
             for j in 1:modes]
    return -lambda[1] * T + log(sum(terms)) + v(x0) / (2epsilon)
end

"""
    fd_scgf_2d(grad_v, laplacian_v, f; k, epsilon, L=4, n=200)

Reference SCGF in 2D: 5-point discretization of `H` on [−L, L]² with `n`
interior points per direction, lowest eigenvalue by shifted inverse iteration,
one Richardson step with `2n + 1` points.
"""
function fd_scgf_2d(grad_v, laplacian_v, f; k, epsilon=1.0, L=4.0, n=200)
    function top(n)
        g = range(-L, L; length=n + 2)
        x, h = collect(g[2:end-1]), step(g)
        W = [begin
                 (v1, v2) = grad_v(x[i], x[j])
                 (v1^2 + v2^2) / (4epsilon) - laplacian_v(x[i], x[j]) / 2 - k * f(x[i], x[j])
             end for i in 1:n, j in 1:n]
        T = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1)) ./ h^2
        Id = sparse(1.0I, n, n)
        H = epsilon .* (kron(T, Id) + kron(Id, T)) + spdiagm(0 => vec(W))
        v = ones(n * n) ./ n
        for (shift, iterations) in ((-minimum(W) + 1.0, 40), (nothing, 200))
            shift === nothing && (shift = -dot(v, H * v) + 0.05)
            F = lu(H + shift * I)
            for _ in 1:iterations
                w = F \ v
                w ./= norm(w)
                done = norm(w - v) < 1e-13
                v = w
                done && break
            end
        end
        return -dot(v, H * v)
    end
    return (4top(2n + 1) - top(n)) / 3
end
