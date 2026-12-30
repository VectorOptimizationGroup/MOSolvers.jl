# Algorithms

| Method | Derivatives | Step control | Specific options |
| --- | --- | --- | --- |
| [CondG](@ref) | Analytical Jacobian | `linesearch` keyword | Common solver options |
| [ProxGrad](@ref) | Analytical Jacobian | `linesearch` keyword | `mu` |
| [PDFPM](@ref) | Analytical Jacobian or central differences | Internal regularization loop | `sigma`, `epsilon`, `alpha`, `max_subproblem_iter`, `lambda_factor`, `lambda_min` |
| [SteepestDescent](@ref) | Analytical Jacobian | `linesearch` keyword (`BackTracking` or `Wolfe`) | `stationarity_norm`, `initial_step`, `bb_min`, `bb_max`, `memory` |
| [ConjugateGradient](@ref) | Analytical Jacobian | `linesearch` keyword (`Wolfe`) | `stationarity_norm`, `beta`, `beta_factor`, `tau`, `sufficient_descent`, `sufficient_descent_factor`, `hz_mu`, `hz_eta`, `search_condition`, `first_step`, `initial_step_min`, `initial_step_max` |

CondG, ProxGrad, and PDFPM take a floating-point initial vector, an optional
convex term `h`, and optional vector bounds. See [Problem formulation](@ref).
SteepestDescent and ConjugateGradient solve the smooth unconstrained problem:
they take a floating-point initial vector, no term `h`, and no bounds.
Each method returns the same result type; its model measure is method-specific.
