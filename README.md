# Rational SOS certificates for large deviations and importance sampling

Code for the numerical experiments (Section 7) of

> S. P. Chhatoi, G. Steidl. *A rational sum-of-squares hierarchy for large
> deviations and importance sampling.*

For a reversible diffusion dX = −∇V(X) dt + √(2ε) dW and a polynomial observable
f, the code computes

- **upper bounds** on the scaled cumulant generating function Λ(k) from rational
  sum-of-squares certificates, each **verified in exact rational arithmetic**;
- **lower bounds** on Λ(k) from the Rayleigh principle, **evaluated exactly**;
- the **importance samplers** defined by the certificate fields, together with
  plain Monte Carlo and cloning, and the growth rates of their relative second
  moments.

## Installation

Requires Julia 1.12 (tested with 1.12.6). For Figure 1 also Python 3 with
NumPy and Matplotlib.

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'          # about 1 minute
```

`Manifest.toml` pins the package versions used for the paper; with other
versions of the SDP solver the solver may return slightly different fields, so
that the last printed digit of a bound can change (the bounds stay valid).

## Reproducing the paper

Run from the repository root. Each script writes CSV files to `results/`.

| Paper | Script | Output | Time |
|---|---|---|---|
| Table 1 and the bounds in the text of §7.2 | `scripts/section7_2_bounds.jl` | `table1.csv`, `section7_2_text.csv` | 3 min |
| §7.2, sampler comparison at equal cost | `scripts/section7_2_sampling.jl` | `section7_2_sampling.csv` | 5 min |
| Figure 1 | `scripts/figure1_data.jl`, then `python3 scripts/figure1.py` | `figures/figure1.pdf` | 1 min |
| Table 2, bounds (and Λ̲, reference values) | `scripts/section7_3_bounds.jl` | `table2_bounds.csv`, `fields_7_3.csv` | 25 min |
| Table 2, empirical rates | `scripts/section7_3_sampling.jl` (after the previous one) | `table2_sampling.csv` | 6 min |
| §7.4 | `scripts/section7_4.jl` | `section7_4_bounds.csv`, `section7_4_sampling.csv` | 5 min |

Times are for one core of a laptop (Intel Core Ultra 7 255U).

### What is exact and what is statistical

- **Bounds are deterministic.** Every upper bound is the exact supremum of
  G a for the field returned by the SDP solver (rounded up to the printed
  digit), and every lower bound is an exact rational number. With the pinned
  versions, the scripts reproduce Tables 1 and 2 and the bounds in the text of
  §7.2 and §7.4 to all printed digits.
- **Simulations are statistical.** The samplers are implemented as described
  in Section 7.1 with fixed random seeds. Empirical rates, errors and counts
  agree with the paper up to sampling variation, not digit for digit; see
  [Notes on the simulations](#notes-on-the-simulations).
- Two deterministic numbers in the text of §7.2 that are not bounds come out
  differently: at α = 12 the second-stage field recovers a log-contrast of 8.62
  (text: 8.7), and each univariate SDP takes 0.03–0.07 s after compilation
  (text: about 0.3 s).

## Code

`src/` (module `RationalSOSLD`):

| File | Contents |
|---|---|
| `exact_univariate.jl` | exact polynomials over ℚ, Sturm test, `verified_sup` (exact sup G a of a univariate field) |
| `univariate_sos.jl` | level-ℓ SDP `solve_univariate` and second-stage SDP `solve_univariate_contrast` |
| `exact_bivariate.jl` | exact bivariate polynomials, curl projection, Gram rounding with exact LDLᵀ |
| `bivariate_sos.jl` | hierarchy (30) `solve_bivariate` and its exact verification `certify_bivariate` |
| `rayleigh.jl` | exact Rayleigh lower bounds `rayleigh_lower_bound_1d`, `rayleigh_lower_bound_2d` |
| `reference.jl` | finite-difference reference values (not rigorous; used only for comparison) |
| `sampling.jl` | Euler–Maruyama importance sampler, cloning, growth-rate estimates, bootstrap |

### How a bound is verified

- *Univariate (§7.2, §7.4).* The solver's Float64 coefficients of b are read
  as exact rationals. For a = b/θ^ℓ, G a ≤ γ on ℝ is the nonnegativity of one
  polynomial with rational coefficients, decided by a Sturm sequence. The
  reported bound is the smallest multiple of 10⁻¹² that passes.
- *Bivariate (§7.3).* The coefficients of b are rounded to multiples of 2⁻⁴⁸
  and projected exactly onto the curl-free subspace (29), so the verified field
  is exactly a gradient field. With γ slightly above the solver value, a Gram
  matrix of the certificate polynomial is computed in floating point, rounded
  to rationals, projected exactly onto the affine space of Gram matrices of that
  polynomial, and shown positive definite by exact LDLᵀ.
- *Lower bounds.* A continuous, piecewise (bi)linear test function with
  rational nodal values is inserted into the Rayleigh quotient; since the
  potential of the Schrödinger operator is a polynomial, all integrals are
  exact rationals.

## Notes on the simulations

The samplers follow Section 7.1: Euler–Maruyama with the likelihood ratio of
the Euler chain, plain Monte Carlo as a = 0, comparison at equal cost (paths or
clones × time steps), growth rates from two horizons, 95% percentile bootstrap
intervals (1000 resamples over paths). Details the paper does not fix are
chosen as follows:

- cloning resamples the whole population at every time step (systematic
  resampling) with the weights exp(k f(X) Δt);
- the cloning SCGF estimates of §7.2 use the horizons T₁ = 8 and T₂ = 32;
- panel (d) of Figure 1 uses the second-stage field of §7.2;
- the reference value of log z_T(x) is the spectral sum of the
  finite-difference operator (continuous time), so the reported errors include
  the time-discretization bias of the Euler scheme;
- in §7.4, each 20-dimensional path is simulated as 20 independent
  one-dimensional paths, which for separable drift and observable is the same
  Euler scheme.

Results of the scripts compared with the values printed in the paper:

| Quantity | Paper | This code |
|---|---|---|
| §7.2, stage-2 sampler, median error in log z₃₂ | 0.03–0.12 | 0.04–0.11 |
| §7.2, stage-1 sampler at α = 12, error in log z₃₂ | 9.5 | median 24 (3.3 to 50 over the 10 runs) |
| §7.2, cloning, α ≤ 8 | correct | correct |
| §7.2, cloning at α = 12 | 7 of 10 runs at Λ ≈ −1.00 | 6 of 10 runs below 0, three of them at −1.00 |
| Table 2, empirical rates, ℓ = 0, …, 5 | 0.115, 0.117, 0.043, 0.016, 0.0046, 0.0017 | 0.115, 0.117, 0.044, 0.017, 0.0047, 0.0017 |
| Table 2, plain Monte Carlo | 0.181 [0.153, 0.195] | 0.230 [0.153, 0.246] (reference 0.180) |
| §7.3, relative std at T = 32, plain MC / ℓ = 5 | 18.2 / 0.66 | 33 / 0.65 |
| §7.4, plain MC relative std, T = 1 → 16 | 0.47 → 59.6 | 0.45 → 40 |
| §7.4, plain MC error in z₁₆ | 87% | 91% |
| §7.4, level-4 relative std / error in z₁₆ | 1.2–1.7 / below 1% | 1.2–1.8 / 2.6% |
| §7.4, empirical rates, ℓ = 0, …, 4 | 0.26, 0.12, 0.11, 0.061, 0.014 | 0.31, 0.13, 0.13, 0.059, 0.005 |

Estimates for plain Monte Carlo and for the weak fields are dominated by rare
paths with large weights, so they vary strongly between runs and seeds; the
estimates for the strong fields (Table 2, ℓ ≥ 2) are stable.

## Solver

All SDPs are solved with Clarabel through JuMP.jl and SumOfSquares.jl. The
paper solves the bivariate programs of §7.3 with MOSEK; Clarabel, which is
open source, gives the same verified bounds in Table 2 to all printed digits.
