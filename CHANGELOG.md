# Changelog

## Unreleased

### Breaking

- `CondG`, `ProxGrad` and `PDFPM` no longer take the matrices `A` and the radius `delta` as
  positional arguments. The convex term `h` of `F = f + h` is the keyword `h`: `nothing` (default,
  `h = 0`, no matrices needed) or an `AbstractConvexTerm`, such as `RobustTerm(A, delta)` for the
  former robust term. `x0` is now the argument after the functions, as in `SteepestDescent`, and
  `m = length(evalf(x0))`; that evaluation is the first one of the run, so `n_f_evals`, the
  iterates and the statuses are unchanged (bit for bit with `h = RobustTerm(A, delta)`; with
  `delta = 0`, also with `h = nothing`). The former positional methods are removed.

  | Before | After |
  | --- | --- |
  | `CondG(evalf, evalJf, A, delta, x0, options; lb, ub, linesearch, callback)` | `CondG(evalf, evalJf, x0, options; h=RobustTerm(A, delta), lb, ub, linesearch, callback)` |
  | `ProxGrad(evalf, evalJf, A, delta, x0, options; lb, ub, linesearch, callback)` | `ProxGrad(evalf, evalJf, x0, options; h=RobustTerm(A, delta), lb, ub, linesearch, callback)` |
  | `PDFPM(evalf, A, delta, x0, options; evalJf, lb, ub, callback)` | `PDFPM(evalf, x0, options; evalJf, h=RobustTerm(A, delta), lb, ub, callback)` |
  | `CondG(evalf, evalJf, A, 0.0, x0, options; ...)` (h = 0) | `CondG(evalf, evalJf, x0, options; ...)` |
  | `CondG_options(max_cond_A=κ)` (also `ProxGrad_options`, `PDFPM_options`) | `RobustTerm(A, delta; max_cond_A=κ)` |

- `max_cond_A` moved from `CondG_options`, `ProxGrad_options` and `PDFPM_options` to
  `RobustTerm`, which validates (by the singular values) and factorizes the matrices when it is
  built; passing `max_cond_A` to an options constructor is now a `MethodError`, and the header
  printed with `verbose > 0` no longer shows it.
- Removed `SubProblemParams`, `robust_subproblem_params`, `evalh!`, `clear_evalh_cache!` and
  `set_evalh_highs_limits!`. `RobustTerm(A, delta)` replaces `robust_subproblem_params` (the box is
  no longer part of it) and `term_value!(h, term, x)` replaces `evalh!(h, x, params)`. The
  linear-programming evaluation of `max{xᵀz : Aⱼz ≤ bⱼ}` for general polyhedra, its HiGHS model
  cache and limits are gone: the solvers never used them (they use the closed form), and such a
  term can now be written as an `AbstractConvexTerm`. The internal subproblems take
  `(x, Jf, h, term, lb, ub)` instead of `(x, Jf, h, params)`.
- Messages of a failed evaluation of `h` start with `"Evaluation of h failed: "` instead of
  `"evalh! failed: "`.
- `PDFPM`: the default decrease of the acceptance test (Step 4) is now
  `(α/2)σ‖p-x‖²`. Runs that relied on the former default change;
  `decrease_rule=:epsilon_trace` restores the former rule, `αε²/(27σ(1+T)²)`, bit by bit.

### Added

- Convex-term protocol: `AbstractConvexTerm` with `ncomponents(term)`, `term_value!(hx, term, x)`
  and `term_epigraph!(model, term, j, u)` (an epigraph formulation added to the JuMP model of the
  subproblems; polyhedral for CondG). `RobustTerm(A, delta; max_cond_A=1e8)` is the built-in term.
- `PDFPM_options(decrease_rule=:proximal_step | :epsilon_trace)`.
- `PDFPM_options(curvature=:bfgs | :zero)`: `:zero` keeps `Bⱼ = 0` in every iteration,
  without the BFGS update, so `T = 0` and the proximal-step threshold is `ε/3`.
  `:bfgs` (default) is the former behavior.
- `SteepestDescent(...; linesearch=Wolfe(condition=:strong | :standard))`: the multiobjective
  Wolfe search of MultiObjectiveLineSearches (`main`, `9a2bc95` or later), reexported as `Wolfe`.
  The search receives the slopes `JF·d` and the initial step (1 or Barzilai–Borwein), evaluates
  `F` and `JF` together at each trial, and the accepted step reuses the values and the Jacobian
  of its last trial, so `n_Jf_evals` counts one Jacobian per trial plus the initial one. A search
  warning accepts the step (with a `@warn` when `verbose > 0`), except a warning whose trial
  point equals `x` (including a null step), which stops the run with `:line_search_failure` and
  the message of a `BackTracking` trial point indistinguishable from `x`, followed by the reason
  of the warning. A search that ends with `:failure` and the reason `:indistinguishable_point`
  (MultiObjectiveLineSearches `feat/indistinguishable-point`, `1420c01` or later) stops the run
  with the status and the message of `BackTracking`. `Wolfe` requires `memory = 0` and a
  `[minstep, maxstep]` that contains 1 and, with `initial_step = :bb`, `[bb_min, bb_max]`.
  `CondG` and `ProxGrad` reject `Wolfe` with an `ArgumentError`; the `BackTracking` default of
  every solver is unchanged.
- `ConjugateGradient_options(first_step=:inverse_norm | :at_least_one)`: first trial step of the
  first iteration, before the bound `maxstep` of the line search. `:inverse_norm` (default) gives
  `1/‖v(x₀)‖`, the rule of Lucambio Pérez and Prudente (2018); `:at_least_one` gives
  `max(1/‖v(x₀)‖, 1)`, the former rule.
- `ConjugateGradient_options(beta=:CD | :mDY)`: two more rules of the parameter β of Lucambio
  Pérez and Prudente (2018), with the strong Wolfe line search. `:CD` is the conjugate descent
  parameter, `β = η·f(xₖ, v(xₖ))/f(xₖ₋₁, dₖ₋₁)`, with `η = beta_factor` in `[0, 1]` (default
  `0.99(1 - σ)`, `σ` the `c_2` of the line search). `:mDY` is the modified Dai–Yuan parameter,
  `β = -f(xₖ, v(xₖ))/(f(xₖ, dₖ₋₁) - τ·f(xₖ₋₁, dₖ₋₁))`, with the new option `tau` (`τ ≥ 1`,
  default `1.02`); `beta_factor` must be `nothing` with `:mDY`, and `tau` with the other rules.
  Runs with `beta = :DY` are unchanged.
- `ConjugateGradient_options(beta=:PRPplus | :HSplus)`: the Polak–Ribière–Polyak and
  Hestenes–Stiefel parameters of Lucambio Pérez and Prudente (2018), truncated at zero:
  `β = max(β^PRP, 0)` with `β^PRP = (-f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ)))/(-f(xₖ₋₁, v(xₖ₋₁)))`, and
  `β = max(β^HS, 0)` with `β^HS = (-f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ)))/(f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁))`.
  These two rules follow the scheme of Algorithm 1 of Gonçalves and Prudente (2020). The line
  search is `Wolfe(condition=:tolerance)` of MultiObjectiveLineSearches (`main`, `59e007a` or
  later), and the new constant `CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH` is its default. A
  direction is accepted when `f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ))`, with the new option
  `sufficient_descent` (`c` in `(0, 1]`; default `0.1` with `:PRPplus`, `:HSplus` and `:FR`, and
  `0.4` with `:HZ`, `:HZplus` and `search_condition = :standard`). The new option
  `sufficient_descent_factor` (`ρ` in `(0, 1]`, default `1`) relaxes the test to `ρc` in place of
  `c`. Otherwise the line search from `xₖ₋₁` is
  repeated with the upper tolerance `ε = min(-0.75(1 - c)·f(xₖ, v(xₖ))/βₖ, f(xₖ, dₖ₋₁)/2)`, or,
  when `ε < eps(T)/2`, the direction restarts at `xₖ`. `beta_factor` and `tau` must be `nothing`
  with these rules, and `sufficient_descent` and `sufficient_descent_factor` with the others. The
  default of the keyword
  `linesearch` of `ConjugateGradient` is now `nothing`, the default line search of the rule.
  Runs with `beta = :DY`, `:CD` and `:mDY` are unchanged.
- `ConjugateGradient_options(beta=:FR)`: the Fletcher–Reeves parameter of Lucambio Pérez and
  Prudente (2018), `β = δ·f(xₖ, v(xₖ))/f(xₖ₋₁, v(xₖ₋₁))`, with `δ = beta_factor` in `(0, 1]`
  (default `0.98`; `δ = 1` is the parameter without the factor). This rule uses the line search,
  the sufficient descent test (`sufficient_descent`, `sufficient_descent_factor`) and the repeated
  line search of `:PRPplus` and `:HSplus`; `tau` must be `nothing`. Runs with the other rules are
  unchanged.
- `ConjugateGradient_options(beta=:HZ | :HZplus)`: the Hager–Zhang parameter of Gonçalves and
  Prudente (2020), `β^HZ = (τ₁ - μ·f(xₖ, dₖ₋₁)·(τ₁ + τ₃)/Δ)/Δ`, with
  `τ₁ = -f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ))`, `τ₃ = f(xₖ, v(xₖ₋₁)) - f(xₖ₋₁, v(xₖ₋₁))`,
  `Δ = f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)` and the new option `hz_mu` (`μ > 1/4`, default `1`). `:HZ` uses
  `β = max(β^HZ, -1/(‖dₖ₋₁‖·min(η̄, ‖v(xₖ₋₁)‖)))`, with the new option `hz_eta` (`η̄ > 0`, default
  `0.01`), and `:HZplus` uses `β = max(β^HZ, 0)`. These rules use the line search, the sufficient
  descent test (`sufficient_descent`, `sufficient_descent_factor`) and the repeated line search of
  `:PRPplus`, `:HSplus` and `:FR`. With `:HZ`, a negative `β` whose direction fails the test is
  replaced by `β = (1 - c)·f(xₖ, v(xₖ))/f(xₖ, -dₖ₋₁)`, without repeating the line search.
  `beta_factor` and `tau` must be `nothing` with these rules, `hz_eta` with `:HZplus`, and `hz_mu`
  and `hz_eta` with the others. Runs with the other rules are unchanged.
- `ConjugateGradient_options(search_condition=:strong | :standard)`, with `:PRPplus`, `:HSplus` and
  `:FR` only: curvature condition of the first line search of each iteration. `:strong` asks for
  the strong Wolfe conditions, with `sufficient_descent = 0.1` by default, as in the experiments of
  Lucambio Pérez and Prudente (2018). `:standard` asks for the standard Wolfe conditions, with
  `sufficient_descent = 0.4` by default, as in the scheme of Gonçalves and Prudente (2020). The
  sufficient descent test and the repeated line search are the same. `nothing` (default) means
  `:strong` (see Changed).
- Result field `n_repeated_searches` (`ConjugateGradient` with `:PRPplus`, `:HSplus`, `:FR`, `:HZ` or
  `:HZplus`): line searches repeated after a failed sufficient descent test; 0 otherwise.
- Result field `n_scaled_directions` (`SteepestDescent` and `ConjugateGradient`): iterations whose
  direction was that of the scaled objectives (see Changed); 0 for the other solvers.

### Changed

- `ConjugateGradient` with `beta = :PRPplus`, `:HSplus` and `:FR`: the first line search of each
  iteration now asks by default for the strong Wolfe conditions, and the default of
  `sufficient_descent` is `0.1` instead of `0.4`, as in the experiments of Lucambio Pérez and
  Prudente (2018). Runs with these rules change. `search_condition = :standard` restores the former
  scheme, with the former default `0.4`, and the other rules are not affected (for the weights of
  the steepest descent direction, which every rule uses, see Fixed).
- `SteepestDescent` and `ConjugateGradient` with `m ≥ 7` objectives: the weights of the steepest
  descent direction come from Wolfe's minimum-norm-point algorithm (Wolfe, 1976), written in Julia
  in the element type of `x0`, instead of a quadratic program solved by HiGHS. Results with
  `m ≥ 7` may change at the rounding level; for `m ≤ 6`, see Fixed. If the
  algorithm finds no solution within its limit of major cycles, the solver stops with
  `:subproblem_failure`. The internal `simplex_qp` now takes only `m ≤ 6` (`ArgumentError`
  otherwise); the internal `steepest_descent_weights(JF)` chooses between the two.
- HiGHS is limited to the time left of `max_time`: in the measure of `stationarity_norm = :max`
  (also limited to 10 000 iterations) and in the CondG subproblem (at most 5 s, the former
  limit). With no time left, each keeps its own limits, so the initial test still runs with
  `max_time = 0`.
- `ConjugateGradient`: the first trial step of the first iteration is `1/‖v(x₀)‖` instead of
  `max(1/‖v(x₀)‖, 1)`. Runs with `‖v(x₀)‖ > 1` change; `first_step=:at_least_one` restores the
  former rule.
- `ConjugateGradient_options`: the default `max_iter` is 10000 instead of 5000.
- `SteepestDescent` and `ConjugateGradient`: when `v(x)` fails the descent test, which happens in
  floating point when some gradient is many orders of magnitude larger than `‖v(x)‖`, the
  iteration uses the steepest descent direction of the objectives scaled by
  `1/max(1, ‖∇fᵢ(x)‖∞)` and stops with `:numerical_failure` only if that one fails too. Such
  runs formerly stopped with `:numerical_failure`.

### Fixed

- `SteepestDescent` and `ConjugateGradient` with `m ≤ 6` objectives: rounding could give wrong
  weights of the steepest descent direction, for gradients of very different norms or two faces of
  the simplex with nearly equal values. The weights are now accepted when every slope satisfies
  `∇fᵢᵀv ≤ -‖v‖²` up to `max(1e-6, √eps)·‖v‖²` and a rounding term; otherwise Wolfe's
  minimum-norm-point algorithm is run, and of the two sets of weights the one that gives the
  shorter `JFᵀγ` is kept. The test rejects some correct weights near a Pareto critical point,
  where rounding hides the slopes. As for `m ≥ 7`, the solver stops with `:subproblem_failure`
  if that algorithm finds no solution within its limit of major cycles. For `m = 2`, the second
  weight is no longer computed as one minus the first, so results may change at the rounding
  level; for `3 ≤ m ≤ 6`, accepted weights are unchanged bit for bit. Gradients whose squares
  overflow no longer give `NaN` weights or an `ArgumentError`.
- An exception thrown inside HiGHS (CondG subproblem, `stationarity_norm = :max`) or Ipopt
  (ProxGrad and PDFPM subproblems) stops the solver with `:subproblem_failure` and a message
  with `"HiGHS: exception "` or `"Ipopt: exception "`, the type of the exception and the first
  line of its message, instead of propagating it. An `InterruptException` still propagates.
  ProxGrad and PDFPM are otherwise unchanged.
- CondG and ProxGrad use the current API of MultiObjectiveLineSearches (`main`, `d191add` or
  later). Installs resolve its `main` branch, whose API changed under the same version 0.1.0,
  so the former calls failed with a `MethodError` on the first line search.
- `PDFPM` without `evalJf`: the finite-difference step is
  `min(max(lambda_factor·ε/(σ√n), lambda_min), ε/(σ√n))`, so `lambda_min` never lifts it above
  the bound `ε/(σ√n)` of Step 1. The central difference costs `2n` evaluations of `f` (it no
  longer evaluates `f(x)`), and a perturbation that rounds to `x` stops the method with
  `:numerical_failure` instead of producing a zero derivative.
- `ConjugateGradient`: the first trial step of the first iteration is limited to the interval
  `[minstep, maxstep]` of the line search. With `first_step = :inverse_norm`, a first direction
  with `1/‖d₀‖ < minstep` (`‖d₀‖ > 1e15` with the default line searches) formerly raised an
  `ArgumentError`.
