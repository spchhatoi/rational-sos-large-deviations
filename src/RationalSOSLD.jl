"""
Code for "A rational sum-of-squares hierarchy for large deviations and
importance sampling" (S. P. Chhatoi, G. Steidl), Section 7.

- `exact_univariate.jl`  exact rational polynomials, Sturm test, verified sup G a (d = 1)
- `univariate_sos.jl`    level-ℓ SDP and second-stage SDP (d = 1)
- `exact_bivariate.jl`   exact bivariate polynomials, curl projection, Gram rounding
- `bivariate_sos.jl`     hierarchy (30) and its exact verification (d = 2)
- `rayleigh.jl`          exact Rayleigh lower bounds (d = 1, 2)
- `reference.jl`         finite-difference reference values (not rigorous)
- `sampling.jl`          importance sampler, cloning, growth-rate estimates
"""
module RationalSOSLD

using LinearAlgebra, SparseArrays, Random, Statistics
using JuMP, SumOfSquares, DynamicPolynomials
import Clarabel

include("exact_univariate.jl")
include("univariate_sos.jl")
include("exact_bivariate.jl")
include("bivariate_sos.jl")
include("rayleigh.jl")
include("reference.jl")
include("sampling.jl")

export QQ, exact, verified_sup, exact_positive_definite,
       solve_univariate, solve_univariate_contrast, rational_field, log_contrast,
       Poly2, poly2, poly2_eval, bivariate_exponents, solve_bivariate, certify_bivariate,
       rayleigh_lower_bound_1d, rayleigh_lower_bound_2d,
       fd_scgf_1d, fd_second_moment_rate_1d, fd_ground_state_1d, fd_log_contrast_1d,
       fd_log_z_1d, fd_scgf_2d,
       sample_1d, sample_2d, cloning_1d, logmeanexp, relative_std, scgf_estimate,
       second_moment_rate, bootstrap_interval

end
