# SteepestDescent

`SteepestDescent` implements the multiobjective steepest descent method of
Fliege and Svaiter [Fliege2000Steepest](@cite). It minimizes
``F(x)=(f_1(x),\ldots,f_m(x))`` over ``\mathbb{R}^n``, without constraints and
without the term `h`. Two options go beyond the original method. The initial
step of each line search can be the one of Barzilai and Borwein
[Barzilai1988TwoPoint](@cite), and the line search can be the max-type
nonmonotone one of Mita, Fukuda and Yamashita [Mita2019Nonmonotone](@cite).

```julia
result = SteepestDescent(evalf, evalJf, x0, SteepestDescent_options();
                         callback=callback, linesearch=search)
```

`evalf(x)` returns the vector of the ``m`` objectives and `evalJf(x)` returns
the ``m\times n`` Jacobian, whose row ``i`` is ``\nabla f_i(x)^\top``.

## [Direction subproblem](@id sd-direction-subproblem)

The steepest descent direction ``v(x)`` is the solution of

```math
\min_{v\in\mathbb{R}^n}\ \max_{i=1,\ldots,m}\nabla f_i(x)^\top v+\tfrac12\lVert v\rVert^2 ,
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

## [Iteration](@id sd-iteration)

At ``x^k``, with ``d^k=v(x^k)``, the method takes
``x^{k+1}=x^k+\alpha_k d^k``. The step ``\alpha_k`` comes from the line
search, whose first trial step is ``1`` or the Barzilai–Borwein step (option
`initial_step`).

With `initial_step=:bb`, from the second iteration on the first trial step is

```math
\alpha^{BB}_k=\frac{\langle s,s\rangle}{\langle s,y\rangle},
\qquad s=x^k-x^{k-1},
\qquad y=\bigl(J_F(x^k)-J_F(x^{k-1})\bigr)^\top\gamma^k ,
```

truncated to ``[`` `bb_min`, `bb_max` ``]``, where ``\gamma^k`` are the
weights of the current direction. The trial step is ``1`` in the first
iteration and when ``\langle s,y\rangle\le 0``.

## [Line search](@id sd-line-search)

The default is `BackTracking` from
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl)
with ``c_1=10^{-4}``, halving of the step (`tau_1 = tau_2 = 0.5`) and steps
in ``[10^{-20},10^{10}]``. A step ``\alpha`` is accepted when

```math
f_i(x^k+\alpha d^k)\le R_i^k+c_1\,\alpha\,\nabla f_i(x^k)^\top d^k ,
\qquad i=1,\ldots,m .
```

With `memory = 0`, ``R^k=F(x^k)`` and the condition is the Armijo condition
of [Fliege2000Steepest](@cite). With `memory = M > 0`, ``R_i^k`` is the
largest value of ``f_i`` over the last ``\min(k,M)+1`` iterates, as in the
max-type line search of [Mita2019Nonmonotone](@cite).

The `linesearch` keyword also accepts `Wolfe`, with the standard or the
strong conditions, with `memory = 0`. In that case each trial step evaluates
``F`` and the Jacobian together, and the accepted step reuses these
evaluations. The interval ``[`` `minstep`, `maxstep` ``]`` of the line search
must contain ``1`` and, with `initial_step=:bb`, also
``[`` `bb_min`, `bb_max` ``]``. See [Line search](@ref backtracking).

## [Stopping criterion](@id sd-stopping)

The method stops with `status = :optimality_tolerance` when
`abs_theta < opt_tol`, with strict inequality, or when the direction is zero.
The test is also made at the initial point. The measure `abs_theta` depends
on `stationarity_norm`.

- `:euclidean` gives ``\lvert\theta(x)\rvert=\tfrac12\lVert v(x)\rVert^2``.
- `:max` gives ``\min_{\gamma\in\Delta_m}\lVert J_F(x)^\top\gamma\rVert_\infty``,
  computed by a linear program.

Both measures vanish exactly at the Pareto critical points, and the direction
is the same in both cases.

## [Options](@id sd-options)

[`SteepestDescent_options`](@ref) accepts the options below.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_iter` | `1000` | Maximum number of iterations |
| `opt_tol` | `1e-4` | Tolerance of the test `abs_theta < opt_tol` |
| `max_time` | `3600.0` | Time limit, in seconds |
| `stationarity_norm` | `:euclidean` | Stationarity measure, `:euclidean` or `:max` |
| `initial_step` | `:unit` | First trial step, `:unit` (equal to 1) or `:bb` |
| `bb_min`, `bb_max` | `1e-10`, `1e10` | Truncation of the Barzilai–Borwein step |
| `memory` | `0` | Memory ``M`` of the nonmonotone line search; `0` is the monotone line search |
| `verbose` | `1` | `0` suppresses the output |
| `print_interval` | `1` | Iterations between two lines of the output |
| `store_level` | `:none` | Traces kept in the result |

## [Example](@id sd-example)

```jldoctest steepest
julia> using MOSolvers

julia> f(x) = [x[1]^2 + x[2]^2, (x[1] - 2)^2 + x[2]^2];

julia> Jf(x) = [2x[1] 2x[2]; 2(x[1] - 2) 2x[2]];

julia> r = SteepestDescent(f, Jf, [3.0, 1.0], SteepestDescent_options(verbose=0));

julia> (converged(r), r.status, r.abs_theta < 1e-4)
(true, :optimality_tolerance, true)

julia> bb = SteepestDescent(f, Jf, [3.0, 1.0],
           SteepestDescent_options(verbose=0, initial_step=:bb, memory=4));

julia> w = SteepestDescent(f, Jf, [3.0, 1.0], SteepestDescent_options(verbose=0);
           linesearch=Wolfe(condition=:strong));

julia> (converged(bb), converged(w))
(true, true)
```

## [Result](@id sd-result)

The result is a [`MOSolvers.OptimResult`](@ref). The fields specific to this
method are the following.

| Field | Meaning |
| --- | --- |
| `abs_theta` | Stationarity measure at `x`, according to `stationarity_norm` |
| `n_f_evals` | Evaluations of ``F``, including the initial one and the trial steps of the line search |
| `n_Jf_evals` | Jacobians evaluated. With `BackTracking`, one per iteration plus the initial one. With `Wolfe`, one per trial step plus the initial one |
| `n_scaled_directions` | Iterations that used the direction of the scaled objectives |

Besides `:optimality_tolerance`, the values of `status` are `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (an evaluation failed during
the line search), `:subproblem_failure` (the subproblem returned no
direction), `:line_search_failure` (the line search failed, or ended with a
warning at ``x`` itself) and `:numerical_failure` (nonfinite values, or no
descent direction available). See [Results and stopping](@ref).

!!! note "Differences from the statement of the method"
    The implementation differs from [Fliege2000Steepest](@cite) in the points
    below.

    - **Subproblem.** The direction is obtained from the dual over the
      simplex, and not from the primal problem of the statement. Both forms
      have the same solution ``v(x)``.
    - **Descent safeguard.** In exact arithmetic, ``v(x)`` is a descent
      direction for every objective. In floating point, the test
      ``\nabla f_i(x)^\top v(x)<0`` can fail when some gradient is many
      orders of magnitude larger than ``\lVert v(x)\rVert``. In that case
      the iteration uses the steepest descent direction of the objectives
      scaled by ``1/\max(1,\lVert\nabla f_i(x)\rVert_\infty)``, which is a
      descent direction for every objective. This replacement is not part of
      the convergence theory of the article. The field `n_scaled_directions`
      counts the iterations in which it occurs. The measure `abs_theta` and
      the stopping test still use ``v(x)``. The method stops with
      `:numerical_failure` only if this direction also fails the test.
    - **Warning of the Wolfe line search.** When the `Wolfe` line search ends
      with a warning, the step is accepted, unless the point obtained is
      ``x`` itself. In this last case the method stops with
      `:line_search_failure`.
    - **Additional options.** The Barzilai–Borwein initial step, the
      nonmonotone memory and the Wolfe line search are not part of the
      original method. With the default options, the line search is the
      Armijo one with halving of the step starting from ``1``.
