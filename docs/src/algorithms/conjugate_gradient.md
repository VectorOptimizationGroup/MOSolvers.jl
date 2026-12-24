# ConjugateGradient

`ConjugateGradient` implements the nonlinear conjugate gradient method for
vector optimization of Lucambio Pérez and Prudente
[LucambioPerez2018Nonlinear](@cite), with the parameter ``\beta`` of Dai and
Yuan [Dai1999Nonlinear](@cite) by default and the strong Wolfe line search. It minimizes
``F(x)=(f_1(x),\ldots,f_m(x))`` over ``\mathbb{R}^n``, without constraints and
without the term `h`.

```julia
result = ConjugateGradient(evalf, evalJf, x0, ConjugateGradient_options();
                           callback=callback, linesearch=search)
```

`evalf(x)` returns the vector of the ``m`` objectives and `evalJf(x)` returns
the ``m\times n`` Jacobian, whose row ``i`` is ``\nabla f_i(x)^\top``.

## [Direction subproblem](@id cg-direction-subproblem)

Let

```math
f(x,d)=\max_{i=1,\ldots,m}\nabla f_i(x)^\top d .
```

A direction ``d`` is a descent direction at ``x`` when ``f(x,d)<0``. The
steepest descent direction ``v(x)`` is the solution of

```math
\min_{v\in\mathbb{R}^n}\ f(x,v)+\tfrac12\lVert v\rVert^2 ,
```

and ``\theta(x)`` is the optimal value of this problem. The solver solves the
dual,

```math
\gamma\in\operatorname*{arg\,min}_{\gamma\in\Delta_m}\ \tfrac12\lVert J_F(x)^\top\gamma\rVert^2 ,
\qquad v(x)=-J_F(x)^\top\gamma ,
\qquad \theta(x)=-\tfrac12\lVert v(x)\rVert^2 ,
```

where ``\Delta_m`` is the unit simplex. A point ``x`` is Pareto critical
exactly when ``v(x)=0``. The computation of ``\gamma`` is described in
[Direction subproblems](@ref).

## [Iteration](@id cg-iteration)

The method generates ``x^{k+1}=x^k+\alpha_k d^k`` with

```math
d^0=v(x^0),\qquad d^k=v(x^k)+\beta_k d^{k-1}\quad(k\ge 1),
```

and ``\beta_k=\eta\,\beta_k^{DY}``, where

```math
\beta_k^{DY}=\frac{-f(x^k,v(x^k))}{f(x^k,d^{k-1})-f(x^{k-1},d^{k-1})}
```

is the vector extension of the Dai and Yuan parameter
[LucambioPerez2018Nonlinear](@cite).

The factor ``\eta\in[0,1]`` is the option `beta_factor`. The default is
``\eta=0.99\,(1-\sigma)/(1+\sigma)``, where ``\sigma`` is the parameter `c_2`
of the line search. With ``\sigma=0.1`` this gives ``\eta=0.81``. This is the
value used in the experiments of [LucambioPerez2018Nonlinear](@cite), and it
satisfies the condition ``0\le\eta<(1-\sigma)/(1+\sigma)`` of the convergence
result of that article for the strong Wolfe line search. The value ``\eta=1``
gives the Dai and Yuan parameter without the factor, whose convergence with
the strong Wolfe line search is treated in
[LucambioPerez2026FletcherReeves](@cite). The value ``\eta=0`` gives the
steepest descent method with the Wolfe line search.

The option `beta` selects two other parameters of
[LucambioPerez2018Nonlinear](@cite).

With `beta = :CD`, the method uses ``\beta_k=\eta\,\beta_k^{CD}``, where

```math
\beta_k^{CD}=\frac{f(x^k,v(x^k))}{f(x^{k-1},d^{k-1})}
```

is the vector extension of the conjugate descent parameter. The factor
``\eta\in[0,1]`` is again the option `beta_factor`, and its default is
``\eta=0.99\,(1-\sigma)``, the value used in the experiments of that article,
which satisfies the condition ``0\le\eta<1-\sigma`` of its convergence result
for the strong Wolfe line search.

With `beta = :mDY`, the method uses ``\beta_k=\beta_k^{mDY}``, where

```math
\beta_k^{mDY}=\frac{-f(x^k,v(x^k))}{f(x^k,d^{k-1})-\tau\,f(x^{k-1},d^{k-1})}
```

is the modified Dai and Yuan parameter. The parameter ``\tau\ge 1`` is the
option `tau`, and its default is ``\tau=1.02``, the value used in the
experiments of that article, whose convergence result for the strong Wolfe
line search requires ``\tau>1``. The value ``\tau=1`` gives the Dai and Yuan
parameter without the factor. This rule has no factor, and `beta_factor` must
be `nothing`.

## Wolfe line search

The step ``\alpha_k`` satisfies the strong Wolfe conditions for vector
optimization [LucambioPerez2018Nonlinear](@cite),

```math
\begin{aligned}
f_i(x^k+\alpha d^k)&\le f_i(x^k)+c_1\,\alpha\,f(x^k,d^k),\qquad i=1,\ldots,m,\\
\lvert f(x^k+\alpha d^k,d^k)\rvert&\le c_2\,\lvert f(x^k,d^k)\rvert ,
\end{aligned}
```

with ``0<c_1<c_2<1``. The line search is `Wolfe` from
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl),
which follows the algorithm of [LucambioPerez2019Wolfe](@cite). The default,
[`MOSolvers.CONJUGATE_GRADIENT_LINESEARCH`](@ref), has ``c_1=10^{-4}``,
``c_2=0.1`` and steps in ``[10^{-15},10^{10}]``.

The `linesearch` keyword accepts another `Wolfe` with `condition = :strong`.
The `minstep` of the line search cannot be larger than `initial_step_min` nor
than ``1``. `BackTracking` and `Wolfe(condition = :standard)` are rejected
with an `ArgumentError`. Each trial step evaluates ``F`` and the Jacobian
together, and the accepted step reuses these evaluations.

The first trial step of each line search is

```math
\alpha^0_0=\frac{1}{\lVert d^0\rVert},
\qquad
\alpha^0_k=\alpha_{k-1}\,\frac{f(x^{k-1},d^{k-1})}{f(x^k,d^k)}\quad(k\ge 1),
```

with ``\alpha^0_k`` truncated to ``[`` `initial_step_min`,
`initial_step_max` ``]`` for ``k\ge 1``. The rule for ``k=0`` is the one of
[LucambioPerez2018Nonlinear](@cite). It is the default of the option
`first_step`, `:inverse_norm`. With `first_step = :at_least_one`, the first
trial step of the first iteration is ``\max(1/\lVert d^0\rVert,\,1)``. No
trial step exceeds the `maxstep` of the line search. The rule for ``k\ge 1``
is the one of Shanno and Phua [Shanno1980Remark](@cite), used in
[LucambioPerez2018Nonlinear](@cite).

## Restarts

The direction returns to ``d^k=v(x^k)`` in the cases below.

- The line search of the previous iteration ended with a warning. The step of
  that line search is accepted, unless the point obtained is ``x`` itself. In
  this last case the method stops with `:line_search_failure`.
- The denominator of ``\beta_k^{DY}`` or of ``\beta_k^{mDY}`` is not
  positive, or ``\beta_k`` is not finite or is negative.
- The conjugate direction is not a descent direction, that is,
  ``f(x^k,d^k)\ge 0`` or some directional derivative is not finite.

The field `n_restarts` of the result counts these iterations.

## [Stopping criterion](@id cg-stopping)

The method stops with `status = :optimality_tolerance` when
`abs_theta < opt_tol`, with strict inequality, or when ``v(x)=0``. The test
is also made at the initial point. With `stationarity_norm = :euclidean`,
`abs_theta` is ``\lvert\theta(x)\rvert=\tfrac12\lVert v(x)\rVert^2``. The
default of `opt_tol` is ``5\sqrt{\varepsilon}``, where ``\varepsilon`` is the
machine epsilon of the type of `x0`, about ``7.45\times10^{-8}`` in
`Float64`. It is the tolerance of the test
``\theta(x^k)\ge-5\sqrt{\varepsilon}`` of
[LucambioPerez2018Nonlinear](@cite). The default of `max_iter`, 10000, is
also the iteration limit of the experiments of that article.

With `stationarity_norm = :max`, `abs_theta` is
``\min_{\gamma\in\Delta_m}\lVert J_F(x)^\top\gamma\rVert_\infty``, computed
by a linear program. The direction is the same in both cases.

## [Options](@id cg-options)

[`ConjugateGradient_options`](@ref) accepts the options below.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_iter` | `10000` | Maximum number of iterations |
| `opt_tol` | `nothing` | Tolerance of the test `abs_theta < opt_tol`; `nothing` means ``5\sqrt{\varepsilon}`` |
| `max_time` | `3600.0` | Time limit, in seconds |
| `stationarity_norm` | `:euclidean` | Stationarity measure, `:euclidean` or `:max` |
| `beta` | `:DY` | Rule of the parameter ``\beta``: `:DY`, `:CD` or `:mDY` |
| `beta_factor` | `nothing` | Factor ``\eta\in[0,1]`` of `:DY` and `:CD`; `nothing` means ``0.99\,(1-\sigma)/(1+\sigma)`` with `:DY` and ``0.99\,(1-\sigma)`` with `:CD` |
| `tau` | `nothing` | Parameter ``\tau\ge 1`` of `:mDY`; `nothing` means ``1.02`` |
| `first_step` | `:inverse_norm` | First trial step of the first iteration, `:inverse_norm` (``1/\lVert v(x^0)\rVert``) or `:at_least_one` (``\max(1/\lVert v(x^0)\rVert,\,1)``) |
| `initial_step_min`, `initial_step_max` | `1e-2`, `1e2` | Truncation of the first trial step after the first iteration |
| `verbose` | `1` | `0` suppresses the output |
| `print_interval` | `1` | Iterations between two lines of the output |
| `store_level` | `:none` | Traces kept in the result |

## [Example](@id cg-example)

```jldoctest cg
julia> using MOSolvers

julia> f(x) = [x[1]^2 + x[2]^2, (x[1] - 2)^2 + x[2]^2];

julia> Jf(x) = [2x[1] 2x[2]; 2(x[1] - 2) 2x[2]];

julia> r = ConjugateGradient(f, Jf, [3.0, 1.0], ConjugateGradient_options(verbose=0));

julia> (converged(r), r.status, r.abs_theta < 5sqrt(eps()))
(true, :optimality_tolerance, true)

julia> r.n_scaled_directions
0

julia> dy = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta_factor=1.0));

julia> converged(dy)
true
```

## [Result](@id cg-result)

The result is a [`MOSolvers.OptimResult`](@ref). The fields specific to this
method are the following.

| Field | Meaning |
| --- | --- |
| `abs_theta` | Stationarity measure at `x`, according to `stationarity_norm` |
| `n_f_evals`, `n_Jf_evals` | Evaluations of ``F`` and of the Jacobian, one per trial step plus the initial one |
| `n_restarts` | Iterations after the first in which the direction returned to ``v(x)`` |
| `n_scaled_directions` | Iterations that used the direction of the scaled objectives |

Besides `:optimality_tolerance`, the values of `status` are `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (an evaluation failed during
the line search), `:subproblem_failure` (the subproblem returned no
direction), `:line_search_failure` (the line search failed, or ended with a
warning at ``x`` itself) and `:numerical_failure` (nonfinite values, or no
descent direction available). See [Results and stopping](@ref).

!!! note "Differences from the article"
    The implementation differs from the statement and from the experiments of
    [LucambioPerez2018Nonlinear](@cite) in the points below.

    - **Truncation of the initial step.** After the first iteration, the
      first trial step is truncated to ``[10^{-2},10^{2}]`` (options
      `initial_step_min` and `initial_step_max`). The article uses the same
      rule without truncation.
    - **Restarts.** The direction returns to ``v(x)`` in the cases of the
      section [Restarts](@ref), among them after a warning of the line
      search. The article analyzes the method without restarts.
    - **Descent safeguard.** In exact arithmetic, ``v(x)`` is a descent
      direction for every objective. In floating point, the test
      ``f(x,v(x))<0`` can fail when some gradient is many orders of
      magnitude larger than ``\lVert v(x)\rVert``. In that case the iteration
      uses the steepest descent direction of the objectives scaled by
      ``1/\max(1,\lVert\nabla f_i(x)\rVert_\infty)``, which is a descent
      direction for every objective. This replacement is not part of the
      convergence theory of the cited articles. It counts as a restart after
      the first iteration, and the field `n_scaled_directions` counts all the
      iterations in which it occurs. The measure `abs_theta` and the stopping
      test still use ``v(x)``. The method stops with `:numerical_failure`
      only if this direction also fails the test.
    - **Subproblem.** The direction ``v(x)`` is obtained from the dual over
      the simplex, and not from the primal problem of the statement. Both
      forms have the same solution, and ``\theta(x)`` is computed as
      ``-\tfrac12\lVert v(x)\rVert^2``.
    - **Evaluation counts.** `n_f_evals` and `n_Jf_evals` count evaluations
      of the whole vector ``F`` and of the whole Jacobian. In the tables of
      the article, each objective and each gradient counts as one evaluation.
