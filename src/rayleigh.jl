# Exact Rayleigh lower bounds (Section 7.1, "Lower bounds").
#
# After the ground-state transform ψ = φ e^{−V/(2ε)}, the Rayleigh principle (15)
# gives, for every ψ ∈ H¹ with compact support,
#     Λ(k) ≥ −(ε ∫|∇ψ|² + ∫ W ψ²) / ∫ ψ²,   W = |∇V|²/(4ε) − ΔV/2 − k f.
# ψ is continuous and piecewise (bi)linear with rational nodal values and W is a
# polynomial, so all integrals are exact rationals: the returned Rational{BigInt}
# is a rigorous lower bound, with no quadrature, rounding or tail estimate.

"""
    rayleigh_lower_bound_1d(vprime, f; k, epsilon, half_width=3, cells=2^16,
                            nodal_values=nothing)

Exact lower bound on the SCGF of the one-dimensional reversible diffusion
`dX = -V'(X) dt + sqrt(2 epsilon) dW` with observable `f`, from the Rayleigh
principle. After the ground-state transform `psi = phi exp(-V/(2 epsilon))`,

    Lambda(k) >= -(epsilon int psi'^2 + int W psi^2) / int psi^2,
    W = V'^2/(4 epsilon) - V''/2 - k f,

for every `psi` in `H^1` with compact support. Here `psi` is continuous and
piecewise linear on the uniform grid of `[-half_width, half_width]` with
`cells` cells and `psi(+-half_width) = 0`. Since `W` is a polynomial, all
three integrals are exact rationals, so the returned `Rational{BigInt}` is a
rigorous lower bound: no quadrature, rounding, or tail estimate is involved.

The interior nodal values only affect the quality of the bound. By default
they are the finite-difference ground state, scaled to integers; any nonzero
vector of `cells - 1` values may be passed as `nodal_values`.
"""
function rayleigh_lower_bound_1d(vprime, f; k, epsilon, half_width=3, cells::Integer=2^16,
                                 nodal_values=nothing)
    eps_q, k_q, L = exact(epsilon), exact(k), exact(half_width)
    up = ptrim(exact.(vprime))
    g = ptrim(exact.(f))
    W = psub(psub(pscale(pmul(up, up), 1 / (4eps_q)), pscale(pderiv(up), QQ(1, 2))),
             pscale(g, k_q))
    h = 2L / cells
    nodes = [-L + i * h for i in 0:cells]
    if nodal_values === nothing
        hf = Float64(h)
        x = Float64.(nodes[2:end-1])
        H = SymTridiagonal(2Float64(eps_q) / hf^2 .+ Float64.(peval.(Ref(W), QQ.(x))),
                           fill(-Float64(eps_q) / hf^2, cells - 2))
        v = eigen(H, 1:1).vectors[:, 1]
        v ./= v[argmax(abs.(v))]
        nodal_values = round.(BigInt, 1e15 .* v)
    end
    length(nodal_values) == cells - 1 || throw(ArgumentError("need cells - 1 nodal values"))
    psi = vcat(QQ(0), QQ.(nodal_values), QQ(0))
    any(!iszero, psi) || throw(ArgumentError("nodal values must not all vanish"))
    # On a cell, x = x0 + h t; W(x0 + h t) = sum_j c_j t^j with c_j = h^j W^(j)(x0)/j!.
    # int_0^1 t^j (1-t)^a t^b dt = (j+b)! a! / (j+a+b+1)!
    deg = pdegree(W)
    derivatives = [W]
    for _ in 1:deg
        push!(derivatives, pderiv(derivatives[end]))
    end
    beta(j, a, b) = QQ(factorial(big(j + b)) * factorial(big(a)), factorial(big(j + a + b + 1)))
    B20 = [beta(j, 2, 0) for j in 0:deg]
    B11 = [beta(j, 1, 1) for j in 0:deg]
    B02 = [beta(j, 0, 2) for j in 0:deg]
    hpow = [h^j / factorial(big(j)) for j in 0:deg]
    kinetic, potential, mass = QQ(0), QQ(0), QQ(0)
    for i in 1:cells
        p, q = psi[i], psi[i + 1]
        c = [peval(derivatives[j + 1], nodes[i]) * hpow[j + 1] for j in 0:deg]
        kinetic += (q - p)^2 / h
        potential += h * (p^2 * sum(c .* B20) + 2p * q * sum(c .* B11) + q^2 * sum(c .* B02))
        mass += h * (p^2 + p * q + q^2) / 3
    end
    return -(eps_q * kinetic + potential) / mass
end

"""
    rayleigh_lower_bound_2d(grad_v, f; k, epsilon, half_width=3, cells=2^10,
                            nodal_values=nothing)

Exact lower bound on the SCGF of the reversible diffusion on `R^2` with
polynomial potential `V` (given by `grad_v = (d1 V, d2 V)` as `Poly2`) and
polynomial observable `f`, from the Rayleigh principle:

    Lambda(k) >= -(epsilon int |grad psi|^2 + int W psi^2) / int psi^2,
    W = |grad V|^2/(4 epsilon) - Delta V / 2 - k f,

for every `psi` in `H^1_0((-L, L)^2)`. Here `psi` is continuous and bilinear on
each cell of the uniform `cells x cells` grid and vanishes on the boundary.
`W` is a polynomial, so all integrals are exact rationals and the returned
`Rational{BigInt}` is a rigorous bound.

The interior nodal values only affect the quality of the bound. By default they
are the 5-point finite-difference ground state, scaled to integers.
"""
function rayleigh_lower_bound_2d(grad_v, f::Poly2; k, epsilon, half_width=3,
                                 cells::Integer=2^10, nodal_values=nothing)
    eps_q, k_q, L = exact(epsilon), exact(k), exact(half_width)
    laplacian = poly2_plus(poly2_derivative(grad_v[1], 1), poly2_derivative(grad_v[2], 2))
    W = poly2_minus(poly2_minus(
            poly2_scale(poly2_plus(poly2_times(grad_v[1], grad_v[1]),
                                   poly2_times(grad_v[2], grad_v[2])), 1 / (4eps_q)),
            poly2_scale(laplacian, QQ(1, 2))), poly2_scale(f, k_q))
    n = Int(cells)
    h = 2L / n
    node(i) = -L + i * h
    if nodal_values === nothing
        m = n - 1
        hf, ef = Float64(h), Float64(eps_q)
        Wf = [Float64(poly2_eval(W, node(i), node(j))) for i in 1:m, j in 1:m]
        T = spdiagm(-1 => fill(-1.0, m - 1), 0 => fill(2.0, m), 1 => fill(-1.0, m - 1)) ./ hf^2
        Id = sparse(1.0I, m, m)
        H = ef .* (kron(T, Id) + kron(Id, T)) + spdiagm(0 => vec(Wf))
        # Inverse iteration for the lowest eigenvector: first with a safe shift
        # (H + shift I is positive definite), then shifted to just below the
        # Rayleigh quotient of the first stage for fast convergence.
        v = ones(m * m) ./ m
        for (shift, iterations) in ((-minimum(Wf) + 1.0, 40), (nothing, 100))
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
        v ./= v[argmax(abs.(v))]
        nodal_values = zeros(BigInt, n + 1, n + 1)
        nodal_values[2:n, 2:n] = round.(BigInt, 1e15 .* reshape(v, m, m))
    end
    size(nodal_values) == (n + 1, n + 1) || throw(ArgumentError("need (cells+1)^2 nodal values"))
    psi = QQ.(nodal_values)
    psi[1, :] .= 0; psi[end, :] .= 0; psi[:, 1] .= 0; psi[:, end] .= 0
    any(!iszero, psi) || throw(ArgumentError("nodal values must not all vanish"))
    # W(x0 + h s, y0 + h t) = sum c_ij s^i t^j with c_ij = h^(i+j) d1^i d2^j W(x0, y0) / (i! j!)
    deg = poly2_degree(W)
    taylor = Dict{NTuple{2,Int},Poly2}()
    for i in 0:deg, j in 0:(deg - i)
        p = W
        for _ in 1:i; p = poly2_derivative(p, 1); end
        for _ in 1:j; p = poly2_derivative(p, 2); end
        isempty(p) || (taylor[(i, j)] = poly2_scale(p, h^(i + j) / (factorial(big(i)) * factorial(big(j)))))
    end
    # int_0^1 t^j {(1-t)^2, t(1-t), t^2} dt
    beta(j, a, b) = QQ(factorial(big(j + b)) * factorial(big(a)), factorial(big(j + a + b + 1)))
    moments = [[beta(j, 2, 0), beta(j, 1, 1), beta(j, 0, 2)] for j in 0:deg]
    # corners (00, 10, 01, 11); products of 1D shape functions: 1 = (1-s)^2, 2 = s(1-s), 3 = s^2
    xtype = [1 2 1 2; 2 3 2 3; 1 2 1 2; 2 3 2 3]
    ytype = [1 1 2 2; 1 1 2 2; 2 2 3 3; 2 2 3 3]
    stiffness = QQ[4 -1 -1 -2; -1 4 -2 -1; -1 -2 4 -1; -2 -1 -1 4] / 6   # int |grad phi|^2, any h
    mass_matrix = QQ[4 2 2 1; 2 4 1 2; 2 1 4 2; 1 2 2 4] / 36             # int phi phi / h^2
    kinetic, potential, mass = QQ(0), QQ(0), QQ(0)
    T = zeros(QQ, 3, 3)
    for I in 1:n, J in 1:n
        p = (psi[I, J], psi[I + 1, J], psi[I, J + 1], psi[I + 1, J + 1])
        all(iszero, p) && continue
        x0, y0 = node(I - 1), node(J - 1)
        fill!(T, QQ(0))
        for ((i, j), d) in taylor
            c = poly2_eval(d, x0, y0)
            iszero(c) && continue
            for X in 1:3, Y in 1:3
                T[X, Y] += c * moments[i + 1][X] * moments[j + 1][Y]
            end
        end
        for a in 1:4, b in 1:4
            pp = p[a] * p[b]
            iszero(pp) && continue
            kinetic += stiffness[a, b] * pp
            mass += mass_matrix[a, b] * pp
            potential += T[xtype[a, b], ytype[a, b]] * pp
        end
    end
    return -(eps_q * kinetic + h^2 * potential) / (h^2 * mass)
end
